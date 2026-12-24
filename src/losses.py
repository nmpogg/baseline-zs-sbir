import torch
from torch.nn import functional as F


def cls_loss(sk_feat, ph_feat, labels, text_features, logit_scale):
    sk_feat = F.normalize(sk_feat, dim=-1)
    ph_feat = F.normalize(ph_feat, dim=-1)

    sk_logits = logit_scale * (sk_feat @ text_features.T)
    ph_logits = logit_scale * (ph_feat @ text_features.T)

    sk_loss = F.cross_entropy(sk_logits, labels)
    ph_loss = F.cross_entropy(ph_logits, labels)

    return sk_loss + ph_loss


def nt_xent_loss(sk_feat, ph_feat: torch.Tensor, temperature = 0.07):
    """
    NT-Xent for SimCLR
    features_view1, features_view2: (B, D)
    """
    sk_feat = F.normalize(sk_feat)
    ph_feat = F.normalize(ph_feat)
     
    B, D = sk_feat.shape
    device = ph_feat.device

    z = torch.cat([sk_feat, ph_feat], dim=0)

    logits = z @ z.t() # (2B, 2B)
    mask = torch.eye(2 * B, dtype=torch.bool, device=device)
    logits = logits.masked_fill(mask, float('-inf'))

    logits = logits / temperature

    labels = torch.cat([
        torch.arange(B, 2*B, device=device),
        torch.arange(0, B, device=device)
    ], dim=0).long()

    loss = F.cross_entropy(logits, labels)
    return loss
