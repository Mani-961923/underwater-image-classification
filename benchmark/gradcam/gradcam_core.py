# gradcam_core.py - D34-B Grad-CAM helpers (Selvaraju et al. 2017) shared by the GPU (CNN) and CPU (DINOv3 probe) runs.
# CAMs are computed on the native feature grid (7x7 for ResNet-50 / ConvNeXt-S, 14x14 for DINOv3 ViT-B/16) for the TRUE
# class, so all compared maps explain the same class. Similarity is measured on the native grid (no interpolation):
#   spearman - rank correlation of the two maps; iou20 - IoU of their top-20% cells.
# Uncertainty: mean over clean test images with a group (cluster) bootstrap, as in the main analysis.
import math
import numpy as np, torch, torch.nn.functional as F


def cam_cnn(model, layer, x, target):
    """Batched Grad-CAM for a CNN. layer = module whose output (B, C, H, W) is explained. Returns cams (B, H, W), logits."""
    store = {}
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        logits = model(x)
    finally:
        h.remove()
    a = store["a"]
    score = logits.float().gather(1, target[:, None]).sum()      # samples are independent in eval mode -> per-sample grads
    g, = torch.autograd.grad(score, a)
    w = g.float().mean((2, 3), keepdim=True)
    cam = F.relu((w * a.float()).sum(1))
    return cam.detach(), logits.detach().float()


class ProbeHead(torch.nn.Module):
    """The fitted DINOv3 linear probe as a torch module: StandardScaler + multinomial logistic regression on
    concat(CLS, mean patch) of forward_features (same read-out as lp_dinov3.py)."""
    def __init__(self, backbone, mu, sd, coef, intercept):
        super().__init__()
        self.backbone, self.npt = backbone, getattr(backbone, "num_prefix_tokens", 1)
        for n, v in (("mu", mu), ("sd", sd), ("W", coef), ("b", intercept)):
            self.register_buffer(n, torch.as_tensor(np.asarray(v), dtype=torch.float32))

    def forward(self, x):
        t = self.backbone.forward_features(x).float()
        f = torch.cat([t[:, 0], t[:, self.npt:].mean(1)], 1)
        return ((f - self.mu) / self.sd) @ self.W.T + self.b


def cam_vit_probe(probe, x, target):
    """Grad-CAM on the patch tokens of the last transformer block (prefix tokens excluded). Returns (B, h, w), logits."""
    store, bb = {}, probe.backbone
    h = bb.blocks[-1].register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        logits = probe(x)
    finally:
        h.remove()
    a = store["a"]
    g, = torch.autograd.grad(logits.gather(1, target[:, None]).sum(), a)
    a, g = a[:, probe.npt:].float(), g[:, probe.npt:].float()            # (B, P, D)
    side = int(round(math.sqrt(a.shape[1]))); assert side * side == a.shape[1], "non-square patch grid"
    w = g.mean(1, keepdim=True)                                          # (B, 1, D)
    cam = F.relu((w * a).sum(2)).reshape(-1, side, side)
    return cam.detach(), logits.detach()


def _rank(v):
    """Average ranks (ties get their mean rank), as in scipy.stats.rankdata."""
    order = np.argsort(v, kind="mergesort"); r = np.empty(len(v)); sv = v[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(c1, c2):
    a, b = np.asarray(c1, float).ravel(), np.asarray(c2, float).ravel()
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan                                                    # an all-zero (or constant) map has no ranking
    ra, rb = _rank(a), _rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def iou_top(c1, c2, q=0.2):
    a, b = np.asarray(c1, float).ravel(), np.asarray(c2, float).ravel()
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    k = max(1, int(math.ceil(q * a.size)))
    sa, sb = set(np.argsort(-a, kind="mergesort")[:k]), set(np.argsort(-b, kind="mergesort")[:k])
    return len(sa & sb) / len(sa | sb)


def group_boot_mean(x, g, B=10000, seed=0):
    """Mean of x (NaNs dropped) with a percentile CI from resampling groups with replacement."""
    x, g = np.asarray(x, float), np.asarray(g)
    ok = ~np.isnan(x); x, g = x[ok], g[ok]
    gid, inv = np.unique(g, return_inverse=True)
    s, n = np.bincount(inv, weights=x, minlength=len(gid)), np.bincount(inv, minlength=len(gid)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gid), size=(B, len(gid)))
    means = s[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(x)), "n_groups": int(len(gid)),
            "n_nan": int((~ok).sum())}


def summarise(df, B=10000):
    """df: rows (comparison, spearman, iou20, group) -> table with group-bootstrap CIs per comparison and metric."""
    import pandas as pd
    rows = []
    for (fam, comp), d in df.groupby(["family", "comparison"], sort=False):
        for met in ("spearman", "iou20"):
            r = group_boot_mean(d[met].values, d["group"].values, B=B)
            rows.append({"family": fam, "comparison": comp, "metric": met, **r})
    return pd.DataFrame(rows)
