# run_cam_cnn.py - D34-B Grad-CAM for one fine-tuned CNN family (ResNet-50 or ConvNeXt-S), raw vs one enhancer.
# Needs the two seed-42 checkpoints trained by train.py WITHOUT --drop_ckpt (raw and enhanced version).
# Per test image (clean test used for the summaries) it computes Grad-CAMs for the TRUE class:
#   R_r  raw model, raw image            R_rf raw model, mirrored raw image (map mirrored back) = test-retest reference
#   R_e  raw model, enhanced image       E_e  enhanced-trained model, enhanced image
#   Z_r  raw model with the head + explained stage re-initialised, raw image (model-randomisation check, Adebayo 2018)
# Comparisons (all against R_r): flip_ref (R_rf), input (R_e), matched (E_e), randomised (Z_r).
import argparse, copy, glob, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import transforms as T, models

p = argparse.ArgumentParser()
p.add_argument("--family", required=True, choices=["resnet50", "convnext"])
p.add_argument("--enh", default="ssuie"); p.add_argument("--seed", type=int, default=42)
p.add_argument("--runs", default="/kaggle/working/runs"); p.add_argument("--out", default="/kaggle/working/gradcam")
p.add_argument("--bs", type=int, default=32); p.add_argument("--B", type=int, default=10000)
p.add_argument("--fig_ids", nargs="*", default=["07511", "07631", "08009", "07877"])   # the Fig. 3 images
p.add_argument("--limit", type=int, default=0)                                            # local tests only
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gradcam_core as G

IN = os.environ.get("TRAIN_INPUT_ROOT", "/kaggle/input"); PRE_TMP = os.environ.get("TRAIN_TMP_ROOT", "/kaggle/tmp")
src = open(os.path.join(HERE, "train.py")).read()                 # reuse train.py's data helpers (enhanced_root) only
ns = {"__name__": "train_helpers"}
exec(compile(src[:src.index("found = glob.glob(")].replace(
    "args = p.parse_args()", f"args = p.parse_args(['--model', 'resnet18', '--out', {os.path.join(PRE_TMP, 'cam_dummy')!r}])"),
    "train.py", "exec"), ns)
enhanced_root = ns["enhanced_root"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

found = glob.glob(f"{IN}/**/aqua20_data.csv", recursive=True); assert found, "aqua20_data.csv not found"
base = os.path.dirname(found[0]); df = pd.read_csv(found[0])
NUM = int(df["label"].max()) + 1
te = df[df["subset"] == "test"].reset_index(drop=True)
te["clean"] = ~te["test_leak"].astype(str).str.lower().isin(["true", "1"])
te["p_raw"] = base + "/" + te["path_orig"]
te["p_enh"] = enhanced_root(a.enh, "aqua20") + "/" + te["path_orig"]
assert te["p_raw"].map(os.path.exists).all() and te["p_enh"].map(os.path.exists).all(), "test images missing"
te["id"] = te["path_orig"].map(lambda s: os.path.splitext(os.path.basename(s))[0])
if a.limit:
    keep = te["id"].isin(a.fig_ids)
    te = pd.concat([te[keep], te[~keep].head(a.limit)]).reset_index(drop=True)

def build(family):
    if family == "resnet50":
        m = models.resnet50(weights=None); m.fc = nn.Linear(m.fc.in_features, NUM)
        return m, (lambda mm: mm.layer4), ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), [lambda mm: mm.fc, lambda mm: mm.layer4]
    import timm, timm.data
    m = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=False, num_classes=NUM, drop_path_rate=0.1)
    cfg = timm.data.resolve_model_data_config(m)
    return m, (lambda mm: mm.stages[-1]), (tuple(cfg["mean"]), tuple(cfg["std"])), [lambda mm: mm.head, lambda mm: mm.stages[-1]]

def load(variant):
    run = f"{a.family}_{variant}_improved_ce_none_s{a.seed}"
    ck = sorted(glob.glob(f"{a.runs}/{run}/best.pt")); assert ck, f"checkpoint {run}/best.pt not found"
    m, layer, norm, rand = build(a.family)
    m.load_state_dict(torch.load(ck[0], map_location="cpu", weights_only=True))
    ref = json.load(open(f"{a.runs}/{run}/metrics.json"))["test_clean"]["macro_f1"] if os.path.exists(f"{a.runs}/{run}/metrics.json") else None
    return m.to(dev).eval(), layer, norm, rand, ref

raw, layer_of, norm, rand_parts, ref_raw = load("orig")
enh, _, _, _, ref_enh = load(a.enh)
zr = copy.deepcopy(raw)                                           # cascading randomisation from the top: head + explained stage
torch.manual_seed(0)
for get in rand_parts:
    for mod in get(zr).modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
zr.eval()
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(*norm)])

def batch(paths, flip=False):
    x = torch.stack([tf(Image.open(q).convert("RGB")) for q in paths]).to(dev)
    return (torch.flip(x, dims=[3]) if flip else x).requires_grad_(True)

conds = {"R_r": (raw, "p_raw", False), "R_rf": (raw, "p_raw", True), "R_e": (raw, "p_enh", False),
         "E_e": (enh, "p_enh", False), "Z_r": (zr, "p_raw", False)}
cams, preds = {k: [] for k in conds}, {k: [] for k in conds}
t0 = time.time()
for i in range(0, len(te), a.bs):
    d = te.iloc[i:i + a.bs]; y = torch.as_tensor(d["label"].values, device=dev)
    for k, (m, col, flip) in conds.items():
        c, lg = G.cam_cnn(m, layer_of(m), batch(d[col].tolist(), flip), y)
        if flip:
            c = torch.flip(c, dims=[2])
        cams[k].append(c.cpu().numpy()); preds[k].append(lg.argmax(1).cpu().numpy())
cams = {k: np.concatenate(v) for k, v in cams.items()}; preds = {k: np.concatenate(v) for k, v in preds.items()}
print(f"{a.family}: CAMs for {len(te)} test images x {len(conds)} conditions in {time.time()-t0:.0f}s, grid {cams['R_r'].shape[1:]}", flush=True)

comps = {"flip_ref": "R_rf", "input": "R_e", "matched": "E_e", "randomised": "Z_r"}
rows = []
for j in range(len(te)):
    for comp, k in comps.items():
        rows.append({"family": a.family, "comparison": comp, "id": te["id"][j], "group": te["group"][j],
                     "label": int(te["label"][j]), "clean": bool(te["clean"][j]),
                     "spearman": G.spearman(cams["R_r"][j], cams[k][j]), "iou20": G.iou_top(cams["R_r"][j], cams[k][j])})
per = pd.DataFrame(rows)
os.makedirs(a.out, exist_ok=True)
per.to_csv(f"{a.out}/cam_{a.family}_perimage.csv", index=False)
summ = G.summarise(per[per["clean"]], B=a.B)
summ.to_csv(f"{a.out}/cam_{a.family}_summary.csv", index=False)

from sklearn.metrics import f1_score
cl = te["clean"].values; y = te["label"].values
acc = {"family": a.family, "enh": a.enh, "seed": a.seed, "n_test": int(len(te)), "n_clean": int(cl.sum()),
       "clean_mF1_raw_recomputed": float(f1_score(y[cl], preds["R_r"][cl], average="macro")),
       "clean_mF1_enh_recomputed": float(f1_score(y[cl], preds["E_e"][cl], average="macro")),
       "clean_mF1_raw_d30": float(f1_score(y[cl], preds["R_r"][cl], labels=np.unique(y[cl]), average="macro")),
       "clean_mF1_enh_d30": float(f1_score(y[cl], preds["E_e"][cl], labels=np.unique(y[cl]), average="macro")),
       "clean_mF1_raw_trainpy": ref_raw, "clean_mF1_enh_trainpy": ref_enh,
       "clean_pred_agree_input": float((preds["R_r"][cl] == preds["R_e"][cl]).mean()),
       "clean_pred_agree_matched": float((preds["R_r"][cl] == preds["E_e"][cl]).mean())}
json.dump(acc, open(f"{a.out}/cam_{a.family}_acc.json", "w"), indent=2)
fig = te["id"].isin(a.fig_ids).values
np.savez_compressed(f"{a.out}/cam_{a.family}_fig.npz", ids=np.asarray(te["id"].values[fig], dtype="U32"), labels=y[fig],
                    **{k: v[fig] for k, v in cams.items()}, **{f"pred_{k}": v[fig] for k, v in preds.items()})
print(summ.round(3).to_string()); print(json.dumps(acc))
print(f"CAM_DONE {a.family}", flush=True)
