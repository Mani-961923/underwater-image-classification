# ===== D26 RARE-SPECIES TRACK (secondary, own Holm family per dataset; CPU only) =====
# Approved 10 Dec 2026 (D26), fixed before any result was inspected:
#   rare classes  R = classes with < RARE_MAX (50) TRAINING images in our split (subset == "train"), defined from
#                 the data csv only (never from results).
#   metric        rare-mF1 = mean per-class F1 over the classes of R that occur in the TRUE labels of the (re)sample
#                 (D30, 13 Dec 2026: the same true-class convention as the primary macro-F1, restricted to R;
#                 MACRO_LEGACY=1 restores the earlier 'y or predictions' convention for the supplement).
#   estimand      Delta^rare_{b,v} = mean over seeds of [rare-mF1(enhanced v) - rare-mF1(raw)] on the CLEAN test set.
#   CI / p        identical machinery to D23 (cluster bootstrap over photo groups; paired cluster permutation test).
#   family        Holm across all (b, v) of one dataset - a SEPARATE family from the D23 primary family.
#   descriptive   bottom-5 F1 (as planned, Section 4.4): mean F1 of the 5 classes with the FEWEST TRAINING images (fixed
#                 from the data csv; never selected on results); reported as a descriptive delta only, no test.
# Usage: python analysis_rare.py --dataset aqua20 --runs "/kaggle/input/**/runs/*" --data_csv ".../aqua20_data.csv"
import os, argparse, numpy as np, pandas as pd
from analysis_d23 import holm, load_runs, DESIGN

RARE_MAX = 50

def per_class_f1(y, p, K):
    tp = np.bincount(y[p == y], minlength=K).astype(float)
    pc = np.bincount(p, minlength=K).astype(float); tc = np.bincount(y, minlength=K).astype(float)
    den = pc + tc
    legacy = os.environ.get("MACRO_LEGACY", "0") == "1"          # D30: classes present in the TRUE labels
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0), (((tc > 0) | (pc > 0)) if legacy else (tc > 0))

def subset_f1(y, p, K, cls):
    f1, present = per_class_f1(y, p, K); m = np.zeros(K, bool); m[cls] = True; m &= present
    return f1[m].mean() if m.any() else 0.0

def effect_metric(y, g, P_enh, P_raw, metric, B_boot, B_perm, seed):
    """Same resampling as analysis_d23.effect, with an arbitrary metric(y, p)."""
    S = len(P_enh); G = g.max() + 1
    obs = np.mean([metric(y, P_enh[s]) - metric(y, P_raw[s]) for s in range(S)])
    rng = np.random.default_rng(seed)
    order = np.argsort(g, kind="stable"); starts = np.searchsorted(g[order], np.arange(G)); sizes = np.bincount(g, minlength=G)
    boots = np.empty(B_boot)
    for b in range(B_boot):
        pick = rng.integers(0, G, G)
        i = np.concatenate([order[starts[k]:starts[k] + sizes[k]] for k in pick])
        boots[b] = np.mean([metric(y[i], P_enh[s][i]) - metric(y[i], P_raw[s][i]) for s in range(S)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rng = np.random.default_rng(seed + 1); c = 0
    for _ in range(B_perm):
        sw = (rng.random(G) < 0.5)[g]
        d = np.mean([metric(y, np.where(sw, P_raw[s], P_enh[s])) - metric(y, np.where(sw, P_enh[s], P_raw[s])) for s in range(S)])
        c += abs(d) >= abs(obs) - 1e-12
    return obs, lo, hi, (c + 1) / (B_perm + 1)

def rare_classes(d, K, rare_max=RARE_MAX):
    n_train = np.bincount(d.loc[d["subset"] == "train", "label"].values, minlength=K)
    return np.flatnonzero(n_train < rare_max), n_train

def analyse_rare(ds, runs, data_csv, conditions, versions, B_boot=2000, B_perm=5000, seed=0, rare_max=RARE_MAX):
    d = pd.read_csv(data_csv); te = d[d["subset"] == "test"].reset_index(drop=True)
    K = int(d["label"].max()) + 1; clean = ~te["test_leak"].astype(bool).values
    y_all = te["label"].values; g_all = pd.factorize(te["group"])[0]
    y = y_all[clean]; g = pd.factorize(g_all[clean])[0]
    R, n_train = rare_classes(d, K, rare_max)
    R_test = np.intersect1d(R, np.unique(y))
    info = {"K": K, "rare_max": rare_max, "rare_classes": R.tolist(), "rare_in_clean_test": R_test.tolist(),
            "rare_test_images": int(np.isin(y, R).sum()), "rare_train_counts": n_train[R].tolist()}
    if len(R_test) == 0:
        return pd.DataFrame(), [], info
    def preds(r):
        lab = np.load(f"{r}/test_labels.npy"); assert (lab == y_all).all(), f"test order mismatch in {r}"
        return np.load(f"{r}/test_logits.npy")[clean].argmax(1)
    metric = lambda yy, pp: subset_f1(yy, pp, K, R)
    rows, missing = [], []
    for b in conditions:
        for v in versions:
            seeds = sorted(s for (m, vv, s) in runs if m == b and vv == v and (m, "orig", s) in runs)
            if not seeds: missing.append(f"{b}/{v}"); continue
            Pe = [preds(runs[(b, v, s)]) for s in seeds]; Pr = [preds(runs[(b, "orig", s)]) for s in seeds]
            obs, lo, hi, p = effect_metric(y, g, Pe, Pr, metric, B_boot, B_perm, seed)
            raw_pc = np.mean([per_class_f1(y, q, K)[0] for q in Pr], 0)
            enh_pc = np.mean([per_class_f1(y, q, K)[0] for q in Pe], 0)
            # bottom-5 as planned in Section 4.4: the 5 classes with the fewest TRAINING images (present in the clean test);
            # fixed from the data csv, so no selection on results (ties -> lower class index)
            present_cls = np.unique(y); bot5 = present_cls[np.lexsort((present_cls, n_train[present_cls]))[:5]]
            rows.append({"dataset": ds, "backbone": b, "version": v, "n_seeds": len(seeds),
                         "raw_rare_mF1": np.mean([metric(y, q) for q in Pr]), "delta_rare_mF1": obs,
                         "ci95_lo": lo, "ci95_hi": hi, "p_perm": p,
                         "bottom5_classes": " ".join(map(str, bot5)), "raw_bottom5_F1": raw_pc[bot5].mean(),
                         "delta_bottom5_F1_descriptive": (enh_pc[bot5] - raw_pc[bot5]).mean()})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm_rare"] = holm(t["p_perm"]); t["sig_rare"] = t["p_holm_rare"] < 0.05
    return t, missing, info

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DESIGN))
    ap.add_argument("--runs", required=True); ap.add_argument("--data_csv", required=True)
    ap.add_argument("--out", default="."); ap.add_argument("--B_boot", type=int, default=2000); ap.add_argument("--B_perm", type=int, default=5000)
    ap.add_argument("--rare_max", type=int, default=RARE_MAX)
    a = ap.parse_args()
    cond, vers = DESIGN[a.dataset]
    runs = load_runs(a.runs, a.dataset)
    t, missing, info = analyse_rare(a.dataset, runs, a.data_csv, cond, vers, a.B_boot, a.B_perm, rare_max=a.rare_max)
    print(f"D26 rare {a.dataset}: tests {len(t)} | {info}")
    if missing: print("MISSING (excluded from the family - must be resolved before reporting):", missing)
    os.makedirs(a.out, exist_ok=True); t.to_csv(f"{a.out}/d26_rare_{a.dataset}.csv", index=False)
    print(f"saved {a.out}/d26_rare_{a.dataset}.csv")
