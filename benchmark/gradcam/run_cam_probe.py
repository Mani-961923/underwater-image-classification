# run_cam_probe.py - D34-B Grad-CAM for the DINOv3 linear probe (frozen ViT-B/16 + standardised logistic regression),
# raw vs each enhanced version. The probe of every version is refitted exactly as in lp_dinov3.py (same read-out,
# StandardScaler, C grid, C chosen on validation macro-F1, ties -> smaller C); no TTA is needed here.
# The backbone is frozen and shared, so one forward pass per image serves several heads:
#   raw image      -> heads raw (R_r), raw mirrored (R_rf, test-retest reference), random head (Z_r, randomisation check)
#   enhanced image -> heads raw (R_e, input effect) and enhanced (E_e, matched effect)
# Grad-CAM uses the patch tokens of the last block (prefix tokens excluded), true class, 14x14 grid.
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms as T
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

p = argparse.ArgumentParser()
p.add_argument("--variants", nargs="+", default=["clahe", "mlle", "semiuir", "ssuie", "cclnet"])
p.add_argument("--out", default="/kaggle/working/gradcam"); p.add_argument("--bs", type=int, default=32)
p.add_argument("--B", type=int, default=10000)
p.add_argument("--fig_ids", nargs="*", default=["07511", "07631", "08009", "07877"])
p.add_argument("--limit", type=int, default=0)                                   # local tests only
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gradcam_core as G

IN = os.environ.get("TRAIN_INPUT_ROOT", "/kaggle/input"); PRE_TMP = os.environ.get("TRAIN_TMP_ROOT", "/kaggle/tmp")
PRETRAINED = os.environ.get("TRAIN_NO_PRETRAINED") is None
src = open(os.path.join(HERE, "train.py")).read()
ns = {"__name__": "train_helpers"}
exec(compile(src[:src.index("found = glob.glob(")].replace(
    "args = p.parse_args()", f"args = p.parse_args(['--model', 'resnet18', '--out', {os.path.join(PRE_TMP, 'cam_dummy')!r}])"),
    "train.py", "exec"), ns)
enhanced_root, ENHANCED = ns["enhanced_root"], ns["ENHANCED"]
import timm, timm.data
torch.set_num_threads(max(1, os.cpu_count() or 1))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bb = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=PRETRAINED, num_classes=0).to(dev).eval()
for q in bb.parameters():
    q.requires_grad = False
cfg = timm.data.resolve_model_data_config(bb)
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
npt = getattr(bb, "num_prefix_tokens", 1)

found = glob.glob(f"{IN}/**/aqua20_data.csv", recursive=True); assert found, "aqua20_data.csv not found"
base = os.path.dirname(found[0]); df = pd.read_csv(found[0])
NUM = int(df["label"].max()) + 1
df["id"] = df["path_orig"].map(lambda s: os.path.splitext(os.path.basename(s))[0])
df["clean"] = ~df["test_leak"].astype(str).str.lower().isin(["true", "1"])
def path(v):
    return (enhanced_root(v, "aqua20") + "/" + df["path_orig"]) if v in ENHANCED else (base + "/" + df[f"path_{v}"])
sub = {s: np.where(df["subset"].values == s)[0] for s in ("train", "val", "test")}
if a.limit:
    figi = np.where(df["id"].isin(a.fig_ids).values & (df["subset"].values == "test"))[0]
    sub = {"train": sub["train"][:a.limit], "val": sub["val"][:a.limit // 2],
           "test": np.unique(np.concatenate([figi, sub["test"][:a.limit // 2]]))}

@torch.no_grad()
def feats(paths):
    out = []
    for i in range(0, len(paths), a.bs):
        x = torch.stack([tf(Image.open(q).convert("RGB")) for q in paths[i:i + a.bs]]).to(dev)
        t = bb.forward_features(x).float()
        out.append(torch.cat([t[:, 0], t[:, npt:].mean(1)], 1).cpu())
    return torch.cat(out).numpy()

CS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0]
def fit(v):
    P = path(v).values; ytr, yva = df["label"].values[sub["train"]], df["label"].values[sub["val"]]
    Xtr, Xva = feats(P[sub["train"]]), feats(P[sub["val"]])
    sc = StandardScaler().fit(Xtr); Xs = sc.transform(Xtr); sweep = []
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=1000).fit(Xs, ytr)
        sweep.append((f1_score(yva, clf.predict(sc.transform(Xva)), average="macro", zero_division=0), C, clf))
    f1v, C, clf = max(sweep, key=lambda r: (r[0], -r[1]))
    coef, icpt = clf.coef_, clf.intercept_
    if coef.shape[0] != NUM:                    # classes absent from a (smoke) training subset: expand to all NUM rows
        full = np.full((NUM, coef.shape[1]), 0.0); fb = np.full(NUM, -1e4)
        full[clf.classes_], fb[clf.classes_] = coef, icpt; coef, icpt = full, fb
    return G.ProbeHead(bb, sc.mean_, sc.scale_, coef, icpt).to(dev), {"C": C, "val_mF1": float(f1v)}

def cams_multi(paths, y, heads, flip=False):
    """One backbone pass with gradients to the last block; one Grad-CAM per head. Returns {head: (cams, preds)}."""
    res = {k: ([], []) for k in heads}
    for i in range(0, len(paths), a.bs):
        x = torch.stack([tf(Image.open(q).convert("RGB")) for q in paths[i:i + a.bs]]).to(dev)
        x = (torch.flip(x, dims=[3]) if flip else x).requires_grad_(True)
        yy = torch.as_tensor(y[i:i + a.bs], device=dev); store = {}
        h = bb.blocks[-1].register_forward_hook(lambda m, inp, o: store.__setitem__("a", o))
        try:
            t = bb.forward_features(x).float()
        finally:
            h.remove()
        f = torch.cat([t[:, 0], t[:, npt:].mean(1)], 1); A = store["a"]
        for n, (k, hd) in enumerate(heads.items()):
            lg = ((f - hd.mu) / hd.sd) @ hd.W.T + hd.b
            g, = torch.autograd.grad(lg.gather(1, yy[:, None]).sum(), A, retain_graph=n < len(heads) - 1)
            Ap, gp = A[:, npt:].detach().float(), g[:, npt:].float()
            side = int(round(Ap.shape[1] ** 0.5))
            c = torch.relu((gp.mean(1, keepdim=True) * Ap).sum(2)).reshape(-1, side, side)
            if flip:
                c = torch.flip(c, dims=[2])
            res[k][0].append(c.cpu().numpy()); res[k][1].append(lg.detach().argmax(1).cpu().numpy())
    return {k: (np.concatenate(c), np.concatenate(pr)) for k, (c, pr) in res.items()}

t0 = time.time()
raw_head, info = fit("orig"); fits = {"orig": info}
print(f"probe orig fitted: {info} ({time.time()-t0:.0f}s)", flush=True)
torch.manual_seed(0)
rnd_head = G.ProbeHead(bb, raw_head.mu.cpu().numpy(), raw_head.sd.cpu().numpy(),
                       torch.randn_like(raw_head.W).cpu().numpy() * float(raw_head.W.std()), np.zeros(NUM)).to(dev)
ti = sub["test"]; te = df.iloc[ti].reset_index(drop=True); y = te["label"].values; cl = te["clean"].values
P_raw = path("orig").values[ti]
r0 = cams_multi(P_raw, y, {"R_r": raw_head, "Z_r": rnd_head})
r1 = cams_multi(P_raw, y, {"R_rf": raw_head}, flip=True)
R_r = r0["R_r"][0]
rows = []
def add(comp, other, ver):
    for j in range(len(te)):
        rows.append({"family": "dinov3lp", "version": ver, "comparison": comp, "id": te["id"][j], "group": te["group"][j],
                     "label": int(y[j]), "clean": bool(cl[j]),
                     "spearman": G.spearman(R_r[j], other[j]), "iou20": G.iou_top(R_r[j], other[j])})
add("flip_ref", r1["R_rf"][0], "orig"); add("randomised", r0["Z_r"][0], "orig")
fig = te["id"].isin(a.fig_ids).values
figs = {"ids": np.asarray(te["id"].values[fig], dtype="U32"), "labels": y[fig], "R_r": R_r[fig], "pred_R_r": r0["R_r"][1][fig]}
accs = {"orig": float(f1_score(y[cl], r0["R_r"][1][cl], labels=np.unique(y[cl]), average="macro"))}
for v in a.variants:
    t1 = time.time()
    head, info = fit(v); fits[v] = info
    rv = cams_multi(path(v).values[ti], y, {"R_e": raw_head, "E_e": head})
    add("input", rv["R_e"][0], v); add("matched", rv["E_e"][0], v)
    accs[v] = float(f1_score(y[cl], rv["E_e"][1][cl], labels=np.unique(y[cl]), average="macro"))
    figs[f"R_e_{v}"], figs[f"E_e_{v}"] = rv["R_e"][0][fig], rv["E_e"][0][fig]
    figs[f"pred_E_e_{v}"] = rv["E_e"][1][fig]
    print(f"probe {v}: {info} clean mF1 {accs[v]:.4f} ({time.time()-t1:.0f}s)", flush=True)

per = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True)
per.to_csv(f"{a.out}/cam_dinov3lp_perimage.csv", index=False)
per["family"] = per["family"] + ":" + per["version"]
summ = G.summarise(per[per["clean"]], B=a.B)
summ.to_csv(f"{a.out}/cam_dinov3lp_summary.csv", index=False)
json.dump({"fits": fits, "clean_mF1_d30": accs, "n_test": int(len(te)), "n_clean": int(cl.sum()), "grid": list(R_r.shape[1:])},
          open(f"{a.out}/cam_dinov3lp_acc.json", "w"), indent=2)
np.savez_compressed(f"{a.out}/cam_dinov3lp_fig.npz", **figs)
print(summ.round(3).to_string())
print(f"CAM_DONE dinov3lp | {time.time()-t0:.0f}s", flush=True)
