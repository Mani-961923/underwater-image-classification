# demo_prep.py - one-time CPU preparation for the benchmark demo (Gradio app).
# Refits the DINOv3 linear probe for every image version exactly as the D34 CPU run did (same backbone, read-out,
# StandardScaler, logistic regression, and the C that run selected on validation macro-F1), so no validation sweep
# is needed. Sanity check: clean-test macro-F1 of each refit must equal the D34 value (printed side by side).
# Saves, for the app:
#   probes.npz   mu/sd/W/b for each version          probes.json  C, clean-test acc/mF1, D34 reference, changes vs raw
#   gallery/<version>/<id>.jpg  the 256-px images  gallery.json  true class + top-3 of the matched probe per version
#   gallery_cams.npz  14x14 Grad-CAM (predicted class) per version and image
import argparse, glob, json, os, shutil, sys, time
import numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms as T
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

p = argparse.ArgumentParser()
p.add_argument("--out", default="/kaggle/working/demo"); p.add_argument("--bs", type=int, default=32)
p.add_argument("--per_class", type=int, default=2)
p.add_argument("--fig_ids", nargs="*", default=["07511", "07631", "08009", "07877"])
p.add_argument("--limit", type=int, default=0)                                     # local tests only
a = p.parse_args()
VERSIONS = ["orig", "clahe", "mlle", "semiuir", "ssuie", "cclnet"]
LABEL = {"orig": "Raw", "clahe": "CLAHE", "mlle": "MLLE", "semiuir": "Semi-UIR", "ssuie": "SS-UIE", "cclnet": "CCL-Net"}
C_D34 = {"orig": 0.03, "clahe": 1.0, "mlle": 1.0, "semiuir": 0.03, "ssuie": 0.03, "cclnet": 0.1}
MF1_D34 = {"orig": 0.8921724067131536, "clahe": 0.8779398632823779, "mlle": 0.8762870915982294,
           "semiuir": 0.876018822173849, "ssuie": 0.8800751209232992, "cclnet": 0.8875335188775739}

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gradcam_core as G
IN = os.environ.get("TRAIN_INPUT_ROOT", "/kaggle/input"); PRE_TMP = os.environ.get("TRAIN_TMP_ROOT", "/kaggle/tmp")
PRETRAINED = os.environ.get("TRAIN_NO_PRETRAINED") is None
src = open(os.path.join(HERE, "train.py")).read()
ns = {"__name__": "train_helpers"}
exec(compile(src[:src.index("found = glob.glob(")].replace(
    "args = p.parse_args()", f"args = p.parse_args(['--model', 'resnet18', '--out', {os.path.join(PRE_TMP, 'demo_dummy')!r}])"),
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
NAMES = df.drop_duplicates("label").sort_values("label")["class"].tolist()
df["id"] = df["path_orig"].map(lambda s: os.path.splitext(os.path.basename(s))[0])
df["clean"] = ~df["test_leak"].astype(str).str.lower().isin(["true", "1"])
def path(v):
    return (enhanced_root(v, "aqua20") + "/" + df["path_orig"]) if v in ENHANCED else (base + "/" + df[f"path_{v}"])
tr = np.where(df["subset"].values == "train")[0]
cte = np.where((df["subset"].values == "test") & df["clean"].values)[0]
if a.limit:
    tr, cte = tr[:a.limit], cte[:a.limit]

# gallery: the four Fig. 3 / Fig. 10 images first, then per_class random clean-test images per class (seed 0)
rng = np.random.default_rng(0); gal = [i for f in a.fig_ids for i in cte if df.at[i, "id"] == f]
for k in range(NUM):
    pool = [i for i in cte if df.at[i, "label"] == k and i not in gal]
    gal += [int(i) for i in rng.choice(pool, min(a.per_class, len(pool)), replace=False)] if pool else []
gal = [int(i) for i in gal]
print(f"train {len(tr)}, clean test {len(cte)}, gallery {len(gal)} images", flush=True)

@torch.no_grad()
def feats(paths):
    out = []
    for i in range(0, len(paths), a.bs):
        x = torch.stack([tf(Image.open(q).convert("RGB")) for q in paths[i:i + a.bs]]).to(dev)
        t = bb.forward_features(x).float()
        out.append(torch.cat([t[:, 0], t[:, npt:].mean(1)], 1).cpu())
    return torch.cat(out).numpy()

os.makedirs(f"{a.out}/gallery", exist_ok=True)
probes, info, test_pred = {}, {}, {}
y = df["label"].values; t0 = time.time()
for v in VERSIONS:
    t1 = time.time(); P = path(v).values
    assert all(os.path.exists(q) for q in P[np.r_[tr, cte]]), f"{v}: images missing"
    Xtr, Xte = feats(P[tr]), feats(P[cte])
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C_D34[v], max_iter=1000).fit(sc.transform(Xtr), y[tr])
    W, b = clf.coef_, clf.intercept_
    if W.shape[0] != NUM:                          # local smoke subsets only: classes missing from training
        Wf = np.zeros((NUM, W.shape[1])); bf = np.full(NUM, -1e4); Wf[clf.classes_], bf[clf.classes_] = W, b; W, b = Wf, bf
    pred = (sc.transform(Xte) @ W.T + b).argmax(1); test_pred[v] = pred
    mf1 = f1_score(y[cte], pred, average="macro", zero_division=0); acc = float((pred == y[cte]).mean())
    probes.update({f"{v}_mu": sc.mean_.astype(np.float32), f"{v}_sd": sc.scale_.astype(np.float32),
                   f"{v}_W": W.astype(np.float32), f"{v}_b": b.astype(np.float32)})
    info[v] = {"label": LABEL[v], "C": C_D34[v], "clean_acc": acc, "clean_mF1": float(mf1), "clean_mF1_d34": MF1_D34[v],
               "n_clean": int(len(cte)), "sec": round(time.time() - t1)}
    print(f"probe {v:8s} C={C_D34[v]:<5} clean acc {acc:.4f} mF1 {mf1:.4f} (D34 {MF1_D34[v]:.4f}) [{time.time()-t1:.0f}s]", flush=True)
yc = y[cte]; ok0 = test_pred["orig"] == yc
for v in VERSIONS[1:]:
    ok = test_pred[v] == yc
    info[v].update({"fixed_vs_raw": int((~ok0 & ok).sum()), "broken_vs_raw": int((ok0 & ~ok).sum()),
                    "changed_vs_raw": int((test_pred[v] != test_pred["orig"]).sum())})
np.savez_compressed(f"{a.out}/probes.npz", **probes)

# gallery: copy each version's 256-px image, matched-probe top-3, Grad-CAM for the predicted class (14x14)
heads = {v: G.ProbeHead(bb, probes[f"{v}_mu"], probes[f"{v}_sd"], probes[f"{v}_W"], probes[f"{v}_b"]).to(dev) for v in VERSIONS}
cams, items = {}, []
for i in gal:
    it = {"id": df.at[i, "id"], "true": NAMES[y[i]], "versions": {}}
    for v in VERSIONS:
        src_p = path(v).values[i]; dst = f"{a.out}/gallery/{v}/{it['id']}.jpg"
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(src_p, dst)
        x = tf(Image.open(src_p).convert("RGB")).unsqueeze(0).to(dev)
        with torch.no_grad():
            pr = torch.softmax(heads[v](x).float(), 1)[0].cpu().numpy()
        top = int(pr.argmax())
        c, _ = G.cam_vit_probe(heads[v], x.clone().requires_grad_(True), torch.tensor([top], device=dev))
        cams[f"{v}_{it['id']}"] = c[0].detach().cpu().numpy().astype(np.float16)
        it["versions"][v] = {"top3": [[NAMES[k], round(float(pr[k]), 4)] for k in np.argsort(-pr)[:3]],
                             "correct": bool(top == y[i])}
    items.append(it)
np.savez_compressed(f"{a.out}/gallery_cams.npz", **cams)
json.dump({"versions": VERSIONS, "labels": LABEL, "names": NAMES, "items": items}, open(f"{a.out}/gallery.json", "w"), indent=1)
json.dump({"backbone": "vit_base_patch16_dinov3.lvd1689m", "readout": "concat(CLS, mean patch), 224 px, standardised",
           "versions": info, "wall_min": round((time.time() - t0) / 60, 1)}, open(f"{a.out}/probes.json", "w"), indent=1)
dev_ok = all(abs(info[v]["clean_mF1"] - MF1_D34[v]) < 0.002 for v in VERSIONS)
print(f"gallery: {len(items)} images x {len(VERSIONS)} versions")
print(f"REFIT_MATCHES_D34={dev_ok}  (expected True on the full data)")
print(f"DEMO_PREP_DONE | wall {(time.time()-t0)/60:.1f} min", flush=True)
