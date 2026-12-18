# ===== D28 COLOUR-JITTER x ENHANCEMENT ABLATION (CPU only; own Holm family) =====
# Approved 11 Dec 2026 (D28), fixed before any ablation run existed:
#   arms        improved recipe WITH colour jitter (existing D20 runs) vs WITHOUT (--no_jitter); same seeds (42, 1, 2)
#   backbones   ResNet-50, ConvNeXt-T;   versions: raw + CLAHE, MLLE, Semi-UIR, SS-UIE, CCL-Net
#   effect      I_{b,v} = mean_s { [mF1(nj, v, s) - mF1(nj, raw, s)] - [mF1(j, v, s) - mF1(j, raw, s)] }  (clean test)
#               > 0 means enhancement helps MORE without jitter, i.e. jitter was masking part of a benefit.
#   also        Delta_nojitter (the enhancement effect without jitter) with its own CI, reported descriptively.
#   CI / p      cluster bootstrap over photo groups (2,000); p from the bootstrap normal approximation (as for the
#               RQ4 oracle, since an interaction of macro-F1 differences has no simple exact permutation scheme).
#   family      Holm over the 10 (backbone, enhancer) interactions.
import os, sys, glob, json, argparse, numpy as np, pandas as pd
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from analysis_d23 import macro_f1, holm

SEEDS = [42, 1, 2]; BACKBONES = ["resnet50", "convnext"]; ENH = ["clahe", "mlle", "semiuir", "ssuie", "cclnet"]

def load_all(pattern, ds="aqua20"):
    """{(model, variant, seed, no_jitter): run_dir} for improved/ce/none fine-tuned runs."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(pattern, "metrics.json"), recursive=True)):
        m = json.load(open(f)); d = os.path.dirname(f)
        if m.get("dataset", "aqua20") != ds or m.get("smoke") or m.get("eval_only") or m.get("split", "subset") != "subset": continue
        if m["model"] == "dinov3lp" or m.get("recipe") != "improved" or m.get("loss") != "ce" or m.get("sampler") != "none": continue
        k = (m["model"], m["variant"], int(m["seed"]), bool(m.get("no_jitter", False)))
        assert k not in runs, f"duplicate run {k}: {runs[k]} / {d}"
        runs[k] = d
    return runs

def analyse_jitter(runs, data_csv, B=2000, seed=0, backbones=BACKBONES, enh=ENH, seeds=SEEDS):
    d = pd.read_csv(data_csv); te = d[d["subset"] == "test"].reset_index(drop=True)
    K = int(d["label"].max()) + 1; clean = ~te["test_leak"].astype(str).str.lower().isin(["true", "1"]).values
    y_all = te["label"].values; y = y_all[clean]; g = pd.factorize(pd.factorize(te["group"])[0][clean])[0]
    def P(r):
        lab = np.load(f"{r}/test_labels.npy"); assert (lab == y_all).all(), f"test order mismatch in {r}"
        return np.load(f"{r}/test_logits.npy").argmax(1)[clean]
    G = g.max() + 1; order = np.argsort(g, kind="stable"); starts = np.searchsorted(g[order], np.arange(G)); sizes = np.bincount(g, minlength=G)
    rows, missing = [], []
    for b in backbones:
        for v in enh:
            ss = [s for s in seeds if all((b, vv, s, nj) in runs for vv in ("orig", v) for nj in (False, True))]
            if not ss: missing.append(f"{b}/{v}"); continue
            pr = {(vv, s, nj): P(runs[(b, vv, s, nj)]) for vv in ("orig", v) for s in ss for nj in (False, True)}
            def stats(idx):
                dj = np.mean([macro_f1(y[idx], pr[(v, s, False)][idx], K) - macro_f1(y[idx], pr[("orig", s, False)][idx], K) for s in ss])
                dn = np.mean([macro_f1(y[idx], pr[(v, s, True)][idx], K) - macro_f1(y[idx], pr[("orig", s, True)][idx], K) for s in ss])
                return dn - dj, dn, dj
            full = np.arange(len(y)); I, dn, dj = stats(full)
            rng = np.random.default_rng(seed); bs = np.empty((B, 3))
            for k in range(B):
                pick = rng.integers(0, G, G); idx = np.concatenate([order[starts[q]:starts[q] + sizes[q]] for q in pick])
                bs[k] = stats(idx)
            se = bs[:, 0].std(ddof=1)
            rows.append({"backbone": b, "version": v, "n_seeds": len(ss), "delta_jitter": dj, "delta_nojitter": dn,
                         "nojit_ci95_lo": np.percentile(bs[:, 1], 2.5), "nojit_ci95_hi": np.percentile(bs[:, 1], 97.5),
                         "interaction": I, "int_ci95_lo": np.percentile(bs[:, 0], 2.5), "int_ci95_hi": np.percentile(bs[:, 0], 97.5),
                         "p_boot_normal": float(2 * norm.sf(abs(I / se))) if se > 0 else 1.0})
    t = pd.DataFrame(rows)
    if len(t): t["p_holm_jitter"] = holm(t["p_boot_normal"].values); t["sig_jitter"] = t["p_holm_jitter"] < 0.05
    return t, missing

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--data_csv", required=True)
    ap.add_argument("--out", default="."); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    t, miss = analyse_jitter(load_all(a.runs), a.data_csv, a.B)
    print("D28 jitter ablation: tests", len(t), "| missing", miss)
    os.makedirs(a.out, exist_ok=True); t.to_csv(f"{a.out}/d28_jitter_aqua20.csv", index=False)
