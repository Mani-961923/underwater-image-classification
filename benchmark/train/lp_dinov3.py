# lp_dinov3.py - D21 A: DINOv3 linear probe. Frozen ViT-B/16 (timm vit_base_patch16_dinov3.lvd1689m), 224 px,
# feature = concat(CLS token, mean of patch tokens) after the final norm, cached once per (dataset, version);
# classifier = L2-regularised multinomial logistic regression on standardised features, C chosen on VALIDATION
# macro-F1 only (standard method, not claimed as novel). Deterministic -> one run per version.
# Writes the same files as train.py (metrics.json, val/test logits incl. TTA = mean of image + mirror features,
# labels, clean mask) into <out>/<prefix>dinov3lp_<variant>_lp_s0 so every analysis script reads it unchanged.
# Usage: python lp_dinov3.py --dataset aqua20 --variants orig clahe mlle semiuir ssuie cclnet
import argparse, os, sys, json, time, glob, numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms as T
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
p = argparse.ArgumentParser()
p.add_argument("--dataset", default="aqua20", choices=["aqua20", "f4k", "plankton"])
p.add_argument("--variants", nargs="+", required=True)
p.add_argument("--out", default="/kaggle/working/runs"); p.add_argument("--bs", type=int, default=64)
p.add_argument("--smoke", action="store_true")
p.add_argument("--external", default=None, choices=[None, "seaanimals"])   # D25: also score the LP on an external set
a = p.parse_args()
sys.argv = [sys.argv[0], "--model", "resnet18"]                 # reuse train.py's data helpers without training
IN = os.environ.get("TRAIN_INPUT_ROOT", "/kaggle/input"); PRETRAINED = os.environ.get("TRAIN_NO_PRETRAINED") is None
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "train.py")).read()
ns = {"__name__": "train_helpers"}
exec(compile(src[:src.index("found = glob.glob(")].replace("args = p.parse_args()", "args = p.parse_args([\"--model\", \"resnet18\"])"), "train.py", "exec"), ns)
enhanced_root, ENHANCED = ns["enhanced_root"], ns["ENHANCED"]
import timm, timm.data
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BACKBONE = "vit_base_patch16_dinov3.lvd1689m"
model = timm.create_model(BACKBONE, pretrained=PRETRAINED, num_classes=0).to(dev).eval()
cfg = timm.data.resolve_model_data_config(model)
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
npt = getattr(model, "num_prefix_tokens", 1)

@torch.no_grad()
def feats(paths):
    out, out_flip = [], []
    for i in range(0, len(paths), a.bs):
        x = torch.stack([tf(Image.open(q).convert("RGB")) for q in paths[i:i + a.bs]]).to(dev)
        for xx, dst in ((x, out), (torch.flip(x, dims=[3]), out_flip)):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                t = model.forward_features(xx).float()                     # (B, prefix + patches, D), after final norm
            dst.append(torch.cat([t[:, 0], t[:, npt:].mean(1)], 1).cpu())
    return torch.cat(out).numpy(), torch.cat(out_flip).numpy()

found = glob.glob(f"{IN}/**/{a.dataset}_data.csv", recursive=True); assert found, f"{a.dataset}_data.csv not found"
base = os.path.dirname(found[0])
df0 = pd.read_csv(found[0], usecols=lambda c: c in {"label", "class", "test_leak", "path_orig", "path_clahe", "subset"})
NUM = int(df0["label"].max()) + 1
class_names = df0.drop_duplicates("label").sort_values("label")["class"].tolist()
counts = np.maximum(np.bincount(df0.loc[df0["subset"] == "train", "label"], minlength=NUM), 1)
def scores(y, logits):
    pred = logits.argmax(1)
    P, R, F1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    per = f1_score(y, pred, labels=list(range(NUM)), average=None, zero_division=0); order = np.argsort(counts)
    return {"acc": float(accuracy_score(y, pred)), "macro_p": float(P), "macro_r": float(R), "macro_f1": float(F1),
            "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
            "bottom5_f1": float(per[order[:5]].mean()), "top5_f1": float(per[order[-5:]].mean()),
            "per_class_f1": {class_names[k]: float(per[k]) for k in range(NUM)}}
CS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0]
prefix = "" if a.dataset == "aqua20" else f"{a.dataset}_"
for v in a.variants:
    name = f"{prefix}dinov3lp_{v}_lp_s0" + (f"_ext_{a.external}" if a.external else "") + ("_smoke" if a.smoke else "")
    out = os.path.join(a.out, name)
    if os.path.exists(f"{out}/metrics.json") and not a.smoke:
        print("Already finished, skipping:", name); continue
    os.makedirs(out, exist_ok=True); t0 = time.time()
    df = df0.copy()
    df["path"] = (enhanced_root(v, a.dataset) + "/" + df["path_orig"]) if v in ENHANCED else (base + "/" + df[f"path_{v}"])
    assert df["path"].map(os.path.exists).all(), f"{v}: images missing"
    tr, va, te = [df[df["subset"] == s].reset_index(drop=True) for s in ("train", "val", "test")]
    if a.smoke:
        tr, va, te = tr.head(120), va.head(40), te.head(40)
    (Xtr, _), (Xva, Xva_f), (Xte, Xte_f) = feats(tr["path"].tolist()), feats(va["path"].tolist()), feats(te["path"].tolist())
    t_feat = time.time() - t0
    sc = StandardScaler().fit(Xtr); Xtr_s = sc.transform(Xtr)
    sweep = []
    for C in CS:                                                             # choose C on validation macro-F1 only
        clf = LogisticRegression(C=C, max_iter=1000).fit(Xtr_s, tr["label"].values)
        sweep.append((scores(va["label"].values, clf.decision_function(sc.transform(Xva)))["macro_f1"], C, clf))
    best_f1, C, clf = max(sweep, key=lambda r: (r[0], -r[1]))                # ties -> stronger regularisation
    lg = lambda X: clf.decision_function(sc.transform(X))
    val_logits, test_logits = lg(Xva), lg(Xte)
    val_tta, test_tta = (val_logits + lg(Xva_f)) / 2, (test_logits + lg(Xte_f)) / 2   # same TTA idea as train.py
    yt, clean = te["label"].values, ~te["test_leak"].astype(bool).values
    for k, arr in {"val_logits": val_logits, "test_logits": test_logits, "val_logits_tta": val_tta, "test_logits_tta": test_tta,
                   "val_labels": va["label"].values, "test_labels": yt, "test_clean_mask": clean}.items():
        np.save(f"{out}/{k}.npy", arr)
    res = {"run": name, "dataset": a.dataset, "model": "dinov3lp", "variant": v, "recipe": "lp", "seed": 0, "backbone": BACKBONE,
           "readout": "concat(CLS, mean patch), 224 px, standardised", "C": C, "C_sweep": [(c, f) for f, c, _ in sweep],
           "epochs_trained": 0, "best_val_macro_f1": best_f1, "mean_epoch_sec": 0.0, "feature_sec": t_feat,
           "val": scores(va["label"].values, val_logits), "test": scores(yt, test_logits),
           "test_clean": scores(yt[clean], test_logits[clean]),
           "val_tta": scores(va["label"].values, val_tta), "test_tta": scores(yt, test_tta),
           "test_clean_tta": scores(yt[clean], test_tta[clean])}
    if a.external:      # D25: the SAME fitted probe (version v) scores the external set processed with version v
        fe = glob.glob(f"{IN}/**/{a.external}_data.csv", recursive=True); assert fe, f"{a.external}_data.csv not found"
        ex = pd.read_csv(fe[0])
        ex["path"] = (enhanced_root(v, a.external) + "/" + ex["path_orig"]) if v in ENHANCED else (os.path.dirname(fe[0]) + "/" + ex[f"path_{v}"])
        assert ex["path"].map(os.path.exists).all(), f"{a.external} {v}: images missing"
        if a.smoke:
            ex = ex.head(40)
        Xex, Xex_f = feats(ex["path"].tolist()); ex_logits = lg(Xex); ex_tta = (ex_logits + lg(Xex_f)) / 2
        ye, eclean = ex["label"].values, ~ex["test_leak"].astype(bool).values
        for k, arr in {"ext_logits": ex_logits, "ext_logits_tta": ex_tta, "ext_labels": ye, "ext_clean_mask": eclean,
                       "ext_groups": ex["group"].values}.items():
            np.save(f"{out}/{k}.npy", arr)
        res["external"] = {"dataset": a.external, "n": int(len(ex)), "n_clean": int(eclean.sum()),
                           "all": scores(ye, ex_logits), "clean": scores(ye[eclean], ex_logits[eclean]),
                           "clean_tta": scores(ye[eclean], ex_tta[eclean])}
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=2)
    t = res["test"]
    print(f"DONE {name} | C {C} | features {t_feat:.0f}s | test acc {t['acc']:.4f} | macroF1 {t['macro_f1']:.4f} "
          f"| clean-test acc {res['test_clean']['acc']:.4f} | TTA acc {res['test_tta']['acc']:.4f}", flush=True)
