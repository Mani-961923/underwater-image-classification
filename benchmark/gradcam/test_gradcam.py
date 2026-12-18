# test_gradcam.py - unit tests for gradcam_core (D34-B). Run: python test_gradcam.py
import numpy as np, torch, torch.nn as nn, timm
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torchvision import models
import gradcam_core as G

rng = np.random.default_rng(1)
# 1. Spearman equals scipy, incl. ties; constant map -> NaN
for _ in range(50):
    a, b = rng.integers(0, 5, 49).astype(float), rng.random(49)
    assert abs(G.spearman(a, b) - spearmanr(a, b)[0]) < 1e-12
assert np.isnan(G.spearman(np.zeros(49), rng.random(49)))
# 2. IoU of top 20 %: identical -> 1, disjoint -> 0, k = ceil(0.2 n)
x = np.arange(49.0); assert G.iou_top(x, x) == 1.0 and G.iou_top(x, -x) == 0.0
# 3. group bootstrap: CI contains mean; one group per point -> close to iid bootstrap width
v = rng.normal(0.5, 0.1, 400); r = G.group_boot_mean(v, np.arange(400), B=4000)
se = v.std() / 20; assert r["lo"] < r["mean"] < r["hi"] and abs((r["hi"] - r["lo"]) / (2 * 1.96 * se) - 1) < 0.1
r2 = G.group_boot_mean(np.r_[v, np.nan], np.r_[np.arange(400), 0], B=500); assert r2["n_nan"] == 1 and r2["n"] == 400
# clustered data -> wider CI than iid
vc = np.repeat(rng.normal(0.5, 0.1, 40), 10); assert (G.group_boot_mean(vc, np.repeat(np.arange(40), 10), B=4000)["hi"]
                                                       - G.group_boot_mean(vc, np.repeat(np.arange(40), 10), B=4000)["lo"]) > \
    (G.group_boot_mean(vc, np.arange(400), B=4000)["hi"] - G.group_boot_mean(vc, np.arange(400), B=4000)["lo"]) * 2
# 4. batched CNN Grad-CAM equals per-image Grad-CAM, and equals the textbook formula via hooks
torch.manual_seed(0)
m = models.resnet18(weights=None); m.fc = nn.Linear(512, 5); m.eval()
xb = torch.randn(3, 3, 64, 64, requires_grad=True); y = torch.tensor([0, 3, 4])
cb, _ = G.cam_cnn(m, m.layer4, xb, y)
for i in range(3):
    ci, _ = G.cam_cnn(m, m.layer4, xb[i:i + 1].detach().clone().requires_grad_(True), y[i:i + 1])
    assert torch.allclose(cb[i], ci[0], atol=1e-5)
feats = {}
def _hk(mod, i, o):
    feats["a"] = o; o.retain_grad()
h = m.layer4.register_forward_hook(_hk)
out = m(xb[:1].detach()); h.remove(); out[0, 0].backward()
A, g = feats["a"][0], feats["a"].grad[0]
ref = torch.relu((g.mean((1, 2))[:, None, None] * A).sum(0))
assert torch.allclose(cb[0], ref.detach(), atol=1e-5)
# 5. ProbeHead logits == sklearn decision_function on the same features; ViT CAM grid 14x14, prefix tokens excluded
bb = timm.create_model("vit_base_patch16_dinov3", pretrained=False, num_classes=0).eval()
for q in bb.parameters(): q.requires_grad = False
X = torch.randn(12, 3, 224, 224)
with torch.no_grad():
    t = bb.forward_features(X); f = torch.cat([t[:, 0], t[:, bb.num_prefix_tokens:].mean(1)], 1).numpy()
yy = np.arange(12) % 3; sc = StandardScaler().fit(f); clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(f), yy)
ph = G.ProbeHead(bb, sc.mean_, sc.scale_, clf.coef_, clf.intercept_)
with torch.no_grad():
    assert np.allclose(ph(X[:4]).numpy(), clf.decision_function(sc.transform(f[:4])), atol=1e-3)
c, lg = G.cam_vit_probe(ph, X[:2].clone().requires_grad_(True), torch.tensor([0, 1]))
assert c.shape == (2, 14, 14) and (c >= 0).all()
# run_cam_probe.cams_multi uses the same formula inline: check equivalence on one head
import importlib.util, types
store = {}; xx = X[:2].clone().requires_grad_(True)
hk = bb.blocks[-1].register_forward_hook(lambda mm, i, o: store.__setitem__("a", o)); tt = bb.forward_features(xx).float(); hk.remove()
ff = torch.cat([tt[:, 0], tt[:, 5:].mean(1)], 1); lgt = ((ff - ph.mu) / ph.sd) @ ph.W.T + ph.b
gg, = torch.autograd.grad(lgt.gather(1, torch.tensor([[0], [1]])).sum(), store["a"])
c2 = torch.relu((gg[:, 5:].mean(1, keepdim=True) * store["a"][:, 5:].detach()).sum(2)).reshape(-1, 14, 14)
assert torch.allclose(c, c2, atol=1e-5)
print("test_gradcam: all checks passed")
