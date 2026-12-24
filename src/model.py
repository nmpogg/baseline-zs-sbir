import copy

import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F

import src.clip as clip
from src.eval import compute_retrieval_metrics, compute_retrieval_metrics_batched, get_metric_config
from src.losses import cls_loss, nt_xent_loss

# def freeze_all_but_ln(module):
#     """Freeze an encoder, then enable only its LayerNorm parameters."""
#     module.requires_grad_(False)
#     for child in module.modules():
#         if isinstance(child, torch.nn.LayerNorm):
#             child.requires_grad_(True)

def freeze_all_but_ln(module):
    module.requires_grad_(True)

    for child in module.modules():
        if not isinstance(child, torch.nn.LayerNorm):
            if hasattr(child, "weight") and child.weight is not None:
                child.weight.requires_grad_(False)

            if hasattr(child, "bias") and child.bias is not None:
                child.bias.requires_grad_(False)

def print_trainable_parameters(model):
    """Print every parameter that will be updated by the optimizer."""
    trainable = []
    frozen = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable.append((name, tuple(param.shape), param.numel()))
        else:
            frozen += param.numel()

    print('\nTrainable parameters:')
    for name, shape, count in trainable:
        print(f'  {name:60s} shape={str(shape):18s} numel={count:,}')
    trainable_count = sum(count for _, _, count in trainable)
    total_count = trainable_count + frozen
    print(f'Trainable: {trainable_count:,} / {total_count:,} '
          f'({100.0 * trainable_count / total_count:.2f}%)\n')

def cosine_distance(x, y):
    return 1 - F.cosine_similarity(x, y)


class BaselineModel(pl.LightningModule):
    def __init__(self, opts, seen_class_names: list):
        super().__init__()
        self.opts = opts

        self.clip, _ = clip.load(opts.clip_model, device='cpu')
        self.clip.requires_grad_(False)
        self.sketch_visual = copy.deepcopy(self.clip.visual)

        freeze_all_but_ln(self.clip.visual)
        freeze_all_but_ln(self.sketch_visual)

        width = self.clip.visual.positional_embedding.shape[-1]
        self.sk_prompt = nn.Parameter(torch.randn(opts.n_prompts, width))
        self.img_prompt = nn.Parameter(torch.randn(opts.n_prompts, width))

        # The frozen text encoder provides one classifier weight per seen class.
        tokens = clip.tokenize([f"a photo of a {name.replace('_', ' ')}." for name in seen_class_names])
        with torch.no_grad():
            weights = self.clip.encode_text(tokens).float()
        self.register_buffer('class_weights', F.normalize(weights, dim=-1), persistent=False)
        self.triplet_loss = nn.TripletMarginWithDistanceLoss(
            distance_function=cosine_distance, margin=opts.triplet_margin
        )

        self.best_map = -1.0
        self._val_sk_feats = []
        self._val_ph_feats = []
        self._val_sk_labels = []
        self._val_ph_labels = []

    def forward(self, images: torch.Tensor, modality: str) -> torch.Tensor:
        if modality == 'sketch':
            encoder, prompt = self.sketch_visual, self.sk_prompt
        else:
            encoder, prompt = self.clip.visual, self.img_prompt
        tokens = prompt.expand(images.size(0), -1, -1)
        return encoder(images.to(self.clip.dtype), prompt=tokens).float()

    def training_step(self, batch, batch_idx):
        sketch, positive_photo, negative_photo, labels = batch
        sk = self(sketch, 'sketch')
        ph = self(positive_photo, 'image')
        neg = self(negative_photo, 'image')

        loss = self.opts.triplet_weight * self.triplet_loss(sk, ph, neg)
        loss += self.opts.cls_weight * cls_loss(
            sk, ph, labels, self.class_weights, self.clip.logit_scale.exp()
        )
        if self.opts.nt_xent_weight:
            loss += self.opts.nt_xent_weight * nt_xent_loss(sk, ph)

        self.log('train_loss', loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        imgs, cat_idx = batch

        if dataloader_idx == 0:
            feats = self.forward(imgs, modality='sketch')
            self._val_sk_feats.append(feats.cpu())
            self._val_sk_labels.append(cat_idx.cpu())
        else:
            feats = self.forward(imgs, modality='image')
            self._val_ph_feats.append(feats.cpu())
            self._val_ph_labels.append(cat_idx.cpu())

    def on_validation_epoch_end(self):
        if not self._val_sk_feats:
            return

        sk_feats  = torch.cat(self._val_sk_feats)
        ph_feats  = torch.cat(self._val_ph_feats)
        sk_labels = torch.cat(self._val_sk_labels)
        ph_labels = torch.cat(self._val_ph_labels)

        if getattr(self.opts, "cross_dataset", False):
            metric_cfg = {"map_k": None, "prec_k": 100}
        else:
            metric_cfg = get_metric_config(self.opts.dataset)

        # ZS/GZS-SBIR
        metric_fn = compute_retrieval_metrics_batched if self.opts.fast_eval else compute_retrieval_metrics
        metric_kwargs = {'batch_size': self.opts.test_batch_size} if self.opts.fast_eval else {}
        metrics = metric_fn(
            sk_feats  = sk_feats,
            ph_feats  = ph_feats,
            sk_labels = sk_labels,
            ph_labels = ph_labels,
            **metric_cfg,
            **metric_kwargs,
        )
        map_k = metric_cfg['map_k']
        prec_k = metric_cfg['prec_k']
        map_score = metrics['mAP']
        prec_score = metrics['precision']

        if not self.trainer.sanity_checking and map_score > self.best_map:
            self.best_map = map_score

        train_loss = self.trainer.callback_metrics.get('train_loss', torch.tensor(0.0)).item()

        self.log('mAP', map_score, prog_bar=False, on_epoch=True)
        self.log(f'precision', prec_score, prog_bar=False, on_epoch=True)
        print(f"\nmAP@{map_k if map_k is not None else 'all'}: {map_score:.3f}, P@{prec_k}: {prec_score:.3f}, Best mAP: {self.best_map:.3f}")
        print(f"Train loss (epoch avg): {train_loss:.6f}")

        self._val_sk_feats.clear()
        self._val_ph_feats.clear()
        self._val_sk_labels.clear()
        self._val_ph_labels.clear()

    def configure_optimizers(self):
        prompt_params = [self.sk_prompt, self.img_prompt]
        ln_params = [
            param
            for encoder in (self.clip.visual, self.sketch_visual)
            for param in encoder.parameters()
            if param.requires_grad
        ]
        return torch.optim.Adam([
            {'params': prompt_params, 'lr': self.opts.lr_prompt},
            {'params': ln_params, 'lr': self.opts.lr_ln},
        ])
