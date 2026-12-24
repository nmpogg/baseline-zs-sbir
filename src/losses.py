import torch
from torch.nn import functional as F


def cls_loss(sk_feat, ph_feat, labels, class_weights, logit_scale):
    """Sum sketch and photo cross-entropies using frozen CLIP class weights."""
    sk_logits = logit_scale * F.linear(F.normalize(sk_feat, dim=-1), class_weights)
    sk_loss = F.cross_entropy(sk_logits, labels)

    ph_logits = logit_scale * F.linear(F.normalize(ph_feat, dim=-1), class_weights)
    ph_loss = F.cross_entropy(ph_logits, labels)

    return sk_loss + ph_loss


def nt_xent(sk_feat, ph_feat, temperature=0.07):
    """Each sketch and its paired photo are positives in both directions."""
    sk = F.normalize(sk_feat, dim=-1)
    ph = F.normalize(ph_feat, dim=-1)
    targets = torch.arange(sk.size(0), device=sk.device)

    # Sketch queries: paired photo is positive, exclude the sketch itself.
    sk_to_ph = sk @ ph.T
    sk_to_sk = sk @ sk.T
    sk_to_sk.fill_diagonal_(float('-inf'))
    sk_logits = torch.cat([sk_to_ph, sk_to_sk], dim=1) / temperature
    sk_loss = F.cross_entropy(sk_logits, targets)

    # Photo queries: paired sketch is positive, exclude the photo itself.
    ph_to_sk = sk_to_ph.T
    ph_to_ph = ph @ ph.T
    ph_to_ph.fill_diagonal_(float('-inf'))
    ph_logits = torch.cat([ph_to_sk, ph_to_ph], dim=1) / temperature
    ph_loss = F.cross_entropy(ph_logits, targets)

    return (sk_loss + ph_loss) / 2

def nt_xent_loss(features_view1: torch.Tensor, features_view2: torch.Tensor):
    """
    NT-Xent for SimCLR
    features_view1, features_view2: (B, D)
    """
    features_view1 = F.normalize(features_view1)
    features_view2 = F.normalize(features_view2)
    
    temperature = 0.07
    B, D = features_view1.shape
    device = features_view1.device

    z = torch.cat([features_view1, features_view2], dim=0)

    logits = z @ z.t()                              # (2B, 2B)
    mask = torch.eye(2 * B, dtype=torch.bool, device=device)
    logits = logits.masked_fill(mask, float('-inf'))

    logits = logits / temperature

    labels = torch.cat([
        torch.arange(B, 2*B, device=device),
        torch.arange(0, B, device=device)
    ], dim=0).long()

    loss = F.cross_entropy(logits, labels)
    return loss
