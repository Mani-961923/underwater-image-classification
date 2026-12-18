# metrics_table.py - absolute test metrics per (backbone, version): mean ± SD over seeds, clean and official test.
import os, sys, glob, json, numpy as np, pandas as pd
IN = globals().get("INPUT_ROOT", "/kaggle/input"); W = globals().get("WORK", "/kaggle/working")
data_csv = sorted(glob.glob(os.path.join(IN, "**", "aqua20_data.csv"), recursive=True))[0]
d = pd.read_csv(data_csv); te = d[d["subset"] == "test"].reset_index(drop=True)
K = int(d["label"].max()) + 1; y = te["label"].values
clean = ~te["test_leak"].astype(str).str.lower().isin(["true", "1"]).values
def m(yt, yp):
    tp = np.bincount(yt[yp == yt], minlength=K).astype(float); pc = np.bincount(yp, minlength=K).astype(float)
    tc = np.bincount(yt, minlength=K).astype(float); pres = (tc > 0) | (pc > 0)
    prec = np.where(pc > 0, tp / np.maximum(pc, 1), 0.0); rec = np.where(tc > 0, tp / np.maximum(tc, 1), 0.0)
    f1 = np.where(pc + tc > 0, 2 * tp / np.maximum(pc + tc, 1), 0.0)
    return {"acc": (yp == yt).mean(), "mF1": f1[pres].mean(), "mP": prec[pres].mean(), "mR": rec[pres].mean(),
            "bal_acc": rec[tc > 0].mean()}
rows = []
for f in sorted(glob.glob(os.path.join(IN, "**", "runs", "*", "metrics.json"), recursive=True)):
    j = json.load(open(f)); r = os.path.dirname(f)
    if j.get("dataset", "aqua20") != "aqua20" or j.get("smoke") or j.get("eval_only") or j.get("split", "subset") != "subset": continue
    if j.get("no_jitter"): continue
    if j["model"] != "dinov3lp" and (j.get("recipe") != "improved" or j.get("loss") != "ce" or j.get("sampler") != "none"): continue
    lab = np.load(f"{r}/test_labels.npy"); assert (lab == y).all()
    p = np.load(f"{r}/test_logits.npy").argmax(1)
    for tname, mask in (("clean", clean), ("official", np.ones(len(y), bool))):
        rows.append({"backbone": j["model"], "version": j["variant"], "seed": int(j["seed"]), "test": tname, **m(y[mask], p[mask])})
R = pd.DataFrame(rows)
assert not R.duplicated(["backbone", "version", "seed", "test"]).any()
order_b = ["resnet18", "resnet50", "convnext", "eva02", "dinov3lp", "dinov3_lora"]; order_v = ["orig", "clahe", "mlle", "semiuir", "ssuie", "cclnet"]
G = R.groupby(["test", "backbone", "version"]).agg(n=("seed", "size"), **{f"{k}_{s}": (k, s) for k in ["acc", "mF1", "mP", "mR", "bal_acc"] for s in ["mean", "std"]}).reset_index()
G["b"] = G.backbone.map(order_b.index); G["v"] = G.version.map(order_v.index); G = G.sort_values(["test", "b", "v"]).drop(columns=["b", "v"])
os.makedirs(f"{W}/analysis", exist_ok=True); G.to_csv(f"{W}/analysis/metrics_aqua20.csv", index=False); R.to_csv(f"{W}/analysis/metrics_aqua20_per_seed.csv", index=False)
print("RUNS", len(R) // 2); print("#TABLE"); print(G.to_csv(index=False, float_format="%.4f")); print("#END")
