# run_cam_seedref.py - D34a seed reference for the matched Grad-CAM comparison (CPU).
# A second raw model (same recipe, other seed) is trained in this notebook; its true-class Grad-CAMs on the raw clean-test
# images are compared with those of the raw seed-42 model from the D34 GPU notebook (attached as input):
#   seed_ref = agreement(raw s42 on raw image, raw s<seed> on raw image)  -> model-to-model variation without enhancement
# The per-image matched/input values of the GPU run are joined by image id, and the paired differences
# matched - seed_ref and input - seed_ref get group-bootstrap CIs. Same metrics/grid/clean test as run_cam_cnn.py.
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import transforms as T, models

p = argparse.ArgumentParser()
p.add_argument("--family", required=True, choices=["resnet50", "convnext"])
p.add_argument("--seed", type=int, default=1)
p.add_argument("--runs", default="/kaggle/working/runs"); p.add_argument("--out", default="/kaggle/working/gradcam")
p.add_argument("--bs", type=int, default=32); p.add_argument("--B", type=int, default=10000)
p.add_argument("--limit", type=int, default=0)                               # local tests only
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gradcam_core as G

IN = os.environ.get("TRAIN_INPUT_ROOT", "/kaggle/input")
torch.set_num_threads(max(1, os.cpu_count() or 1))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
found = glob.glob(f"{IN}/**/aqua20_data.csv", recursive=True); assert found, "aqua20_data.csv not found"
base = os.path.dirname(found[0]); df = pd.read_csv(found[0]); NUM = int(df["label"].max()) + 1
te = df[df["subset"] == "test"].reset_index(drop=True)
te["clean"] = ~te["test_leak"].astype(str).str.lower().isin(["true", "1"])
te["p_raw"] = base + "/" + te["path_orig"]
te["id"] = te["path_orig"].map(lambda s: os.path.splitext(os.path.basename(s))[0])
if a.limit:
    te = te.head(a.limit)

def build():
    if a.family == "resnet50":
        m = models.resnet50(weights=None); m.fc = nn.Linear(m.fc.in_features, NUM)
        return m, (lambda mm: mm.layer4), ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    import timm, timm.data
    m = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=False, num_classes=NUM, drop_path_rate=0.1)
    cfg = timm.data.resolve_model_data_config(m)
    return m, (lambda mm: mm.stages[-1]), (tuple(cfg["mean"]), tuple(cfg["std"]))

def load(ck):
    m, layer, norm = build(); m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)); return m.to(dev).eval(), layer, norm

r42 = f"{a.family}_orig_improved_ce_none_s42"; rS = f"{a.family}_orig_improved_ce_none_s{a.seed}"
ck42 = sorted(glob.glob(f"{IN}/**/runs/{r42}/best.pt", recursive=True)); assert ck42, f"{r42}/best.pt not in inputs (attach the D34 GPU notebook)"
ckS = sorted(glob.glob(f"{a.runs}/{rS}/best.pt")); assert ckS, f"{rS}/best.pt not found in {a.runs}"
pi = sorted(glob.glob(f"{IN}/**/gradcam/cam_{a.family}_perimage.csv", recursive=True)); assert pi, "GPU per-image CAM table not in inputs"
m42, layer_of, norm = load(ck42[0]); mS, _, _ = load(ckS[0])
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(*norm)])

cams, preds, t0 = {"R": [], "S": []}, {"R": [], "S": []}, time.time()
for i in range(0, len(te), a.bs):
    d = te.iloc[i:i + a.bs]; y = torch.as_tensor(np.asarray(d["label"].values), device=dev)
    for k, m in (("R", m42), ("S", mS)):
        x = torch.stack([tf(Image.open(q).convert("RGB")) for q in d["p_raw"]]).to(dev).requires_grad_(True)
        c, lg = G.cam_cnn(m, layer_of(m), x, y)
        cams[k].append(c.cpu().numpy()); preds[k].append(lg.argmax(1).cpu().numpy())
cams = {k: np.concatenate(v) for k, v in cams.items()}; preds = {k: np.concatenate(v) for k, v in preds.items()}
print(f"{a.family}: seed-ref CAMs for {len(te)} images in {time.time()-t0:.0f}s", flush=True)

ref = pd.DataFrame({"id": te["id"].values, "group": te["group"].values, "clean": te["clean"].values,
                    "seed_ref_spearman": [G.spearman(cams["R"][j], cams["S"][j]) for j in range(len(te))],
                    "seed_ref_iou20": [G.iou_top(cams["R"][j], cams["S"][j]) for j in range(len(te))]})
gpu = pd.read_csv(pi[0], dtype={"id": str})
wide = gpu.pivot_table(index="id", columns="comparison", values=["spearman", "iou20"])
wide.columns = [f"{c}_{m}" for m, c in wide.columns]
ref["id"] = ref["id"].astype(str)
J = ref.merge(wide.reset_index(), on="id", how="left")
os.makedirs(a.out, exist_ok=True); J.to_csv(f"{a.out}/cam_{a.family}_seedref_perimage.csv", index=False)
C = J[J["clean"]]
rows = []
for met in ("spearman", "iou20"):
    rows.append({"family": a.family, "quantity": "seed_ref", "metric": met, **G.group_boot_mean(C[f"seed_ref_{met}"], C["group"], B=a.B)})
    for comp in ("matched", "input", "flip_ref"):
        if f"{comp}_{met}" in C:
            rows.append({"family": a.family, "quantity": f"{comp}_minus_seed_ref", "metric": met,
                         **G.group_boot_mean(C[f"{comp}_{met}"] - C[f"seed_ref_{met}"], C["group"], B=a.B)})
S = pd.DataFrame(rows); S.to_csv(f"{a.out}/cam_{a.family}_seedref_summary.csv", index=False)
from sklearn.metrics import f1_score
cl = te["clean"].values; y = te["label"].values
acc = {"family": a.family, "seed": a.seed, "device": dev.type, "n_matched_ids": int(J["matched_spearman"].notna().sum()),
       "clean_mF1_s42": float(f1_score(y[cl], preds["R"][cl], labels=np.unique(y[cl]), average="macro")),
       f"clean_mF1_s{a.seed}": float(f1_score(y[cl], preds["S"][cl], labels=np.unique(y[cl]), average="macro")),
       "clean_pred_agree": float((preds["R"][cl] == preds["S"][cl]).mean())}
json.dump(acc, open(f"{a.out}/cam_{a.family}_seedref_acc.json", "w"), indent=2)
print(S.round(3).to_string()); print(json.dumps(acc)); print(f"SEEDREF_DONE {a.family}", flush=True)
