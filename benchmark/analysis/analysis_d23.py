# ===== D23 PRIMARY ANALYSIS: enhanced vs raw, group-aware, Holm per dataset (CPU only) =====
# Pre-registered (decision D23, 9 Dec 2026, fixed before any D20 result was inspected):
#   estimand  Delta_{b,v} = mean over seeds of [ mF1(enhanced v) - mF1(raw) ]  on the CLEAN test set,
#             for backbone condition b, enhanced version v (matched train/test version).
#   CI        95% percentile cluster bootstrap (whole photo groups resampled; the same resample for all seeds).
#   p-value   two-sided paired cluster permutation test (each group's enhanced/raw predictions swapped together,
#             the same swap for all seeds), add-one corrected.
#   family    PRIMARY: Holm across all (b, v) in one dataset (AQUA20 6 x 5 = 30; F4K 2 x 6 = 12).
#             SENSITIVITY (pre-specified, always reported): Holm within each backbone.
# Inputs: run folders written by train.py / lp_dinov3.py (metrics.json + *_logits.npy + labels + clean mask)
#         and <dataset>_data.csv (columns label, subset, group, test_leak).
# Usage:  python analysis_d23.py --dataset aqua20 --runs "/kaggle/input/**/runs/*" --data_csv ".../aqua20_data.csv"
import os, glob, json, argparse, numpy as np, pandas as pd

MACRO_LEGACY = os.environ.get("MACRO_LEGACY", "0") == "1"   # D30: legacy definition only for the supplement sensitivity

def macro_f1(y, p, K):
    """D30 (13 Dec 2026): mean F1 over the classes present in the TRUE labels of the (re)sample.
    Predictions into classes absent from y still count as errors (false negatives of the true class).
    Legacy (MACRO_LEGACY=1): mean over classes present in y OR p (sklearn default without labels=)."""
    tp = np.bincount(y[p == y], minlength=K).astype(float)
    pc = np.bincount(p, minlength=K).astype(float); tc = np.bincount(y, minlength=K).astype(float)
    den = pc + tc; f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    present = ((tc > 0) | (pc > 0)) if MACRO_LEGACY else (tc > 0)
    return f1[present].mean()

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p, kind="stable"); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

def load_runs(pattern, ds, recipe_ft="improved"):
    """{(model, variant, seed): run_dir}; refuses duplicates so old/new runs of one cell cannot be mixed silently."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(pattern, "metrics.json"), recursive=True)):
        m = json.load(open(f)); d = os.path.dirname(f)
        if m.get("dataset", "aqua20") != ds or m.get("smoke") or m.get("eval_only"): continue
        if m.get("split", "subset") != "subset": continue
        if m.get("no_jitter"): continue                 # D28 ablation runs are analysed separately (analysis_jitter.py)
        if m["model"] != "dinov3lp" and (m.get("recipe") != recipe_ft or m.get("loss") != "ce" or m.get("sampler") != "none"): continue
        k = (m["model"], m["variant"], int(m["seed"]))
        assert k not in runs, f"duplicate run for {k}: {runs[k]} and {d} - pass a narrower --runs pattern"
        runs[k] = d
    return runs

def effect(y, g, K, P_enh, P_raw, B_boot, B_perm, seed):
    """P_*: (S, N) predictions for S paired seeds. Returns delta, CI, p."""
    S = len(P_enh); G = g.max() + 1
    obs = np.mean([macro_f1(y, P_enh[s], K) - macro_f1(y, P_raw[s], K) for s in range(S)])
    rng = np.random.default_rng(seed)
    order = np.argsort(g, kind="stable"); starts = np.searchsorted(g[order], np.arange(G)); sizes = np.bincount(g, minlength=G)
    boots = np.empty(B_boot)
    for b in range(B_boot):
        pick = rng.integers(0, G, G)
        i = np.concatenate([order[starts[k]:starts[k] + sizes[k]] for k in pick])
        boots[b] = np.mean([macro_f1(y[i], P_enh[s][i], K) - macro_f1(y[i], P_raw[s][i], K) for s in range(S)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rng = np.random.default_rng(seed + 1); c = 0
    for _ in range(B_perm):
        sw = (rng.random(G) < 0.5)[g]
        d = np.mean([macro_f1(y, np.where(sw, P_raw[s], P_enh[s]), K) - macro_f1(y, np.where(sw, P_enh[s], P_raw[s]), K) for s in range(S)])
        c += abs(d) >= abs(obs) - 1e-12
    return obs, lo, hi, (c + 1) / (B_perm + 1)

def analyse(ds, runs, data_csv, conditions, versions, B_boot=2000, B_perm=5000, seed=0, tta=False):
    d = pd.read_csv(data_csv); te = d[d["subset"] == "test"].reset_index(drop=True)
    K = int(d["label"].max()) + 1; clean = ~te["test_leak"].astype(bool).values
    y_all = te["label"].values; g_all = pd.factorize(te["group"])[0]
    y = y_all[clean]; g = pd.factorize(g_all[clean])[0]
    suf = "_tta" if tta else ""
    def preds(r):
        lab = np.load(f"{r}/test_labels.npy"); assert (lab == y_all).all(), f"test order mismatch in {r}"
        return np.load(f"{r}/test_logits{suf}.npy")[clean].argmax(1)
    rows, missing = [], []
    for b in conditions:
        for v in versions:
            seeds = sorted(s for (m, vv, s) in runs if m == b and vv == v and (m, "orig", s) in runs)
            if not seeds: missing.append(f"{b}/{v}"); continue
            Pe = [preds(runs[(b, v, s)]) for s in seeds]; Pr = [preds(runs[(b, "orig", s)]) for s in seeds]
            raw_f1 = np.mean([macro_f1(y, p, K) for p in Pr])
            obs, lo, hi, p = effect(y, g, K, Pe, Pr, B_boot, B_perm, seed)
            rows.append({"dataset": ds, "backbone": b, "version": v, "n_seeds": len(seeds), "raw_mF1": raw_f1,
                         "delta_mF1": obs, "ci95_lo": lo, "ci95_hi": hi, "p_perm": p})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm_primary"] = holm(t["p_perm"])                               # one family per dataset
        t["p_holm_per_backbone"] = t.groupby("backbone")["p_perm"].transform(lambda s: holm(s.values))
        t["sig_primary"] = t["p_holm_primary"] < 0.05
    return t, missing, {"test_images_clean": int(clean.sum()), "test_groups_clean": int(g.max() + 1), "K": K}

DESIGN = {"aqua20": (["resnet18", "resnet50", "convnext", "eva02", "dinov3lp", "dinov3_lora"],
                     ["clahe", "mlle", "semiuir", "ssuie", "cclnet"]),
          "f4k":    (["resnet50", "dinov3lp"], ["clahe", "mlle", "semiuir", "ssuie", "cclnet", "ushape"]),
          "plankton": (["resnet50", "dinov3lp"], ["clahe"])}       # D29/D29a: grayscale, CLAHE only, same models as F4K (own family, 2 tests)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DESIGN))
    ap.add_argument("--runs", required=True); ap.add_argument("--data_csv", required=True)
    ap.add_argument("--out", default="."); ap.add_argument("--B_boot", type=int, default=2000); ap.add_argument("--B_perm", type=int, default=5000)
    ap.add_argument("--conditions", nargs="*"); ap.add_argument("--versions", nargs="*")
    a = ap.parse_args()
    cond, vers = DESIGN[a.dataset]; cond = a.conditions or cond; vers = a.versions or vers
    runs = load_runs(a.runs, a.dataset)
    t, missing, info = analyse(a.dataset, runs, a.data_csv, cond, vers, a.B_boot, a.B_perm)
    print(f"D23 {a.dataset}: runs {len(runs)} | tests {len(t)} | {info}")
    if missing: print("MISSING (excluded from the family - must be resolved before reporting):", missing)
    os.makedirs(a.out, exist_ok=True); t.to_csv(f"{a.out}/d23_primary_{a.dataset}.csv", index=False)
    print(f"saved {a.out}/d23_primary_{a.dataset}.csv")
