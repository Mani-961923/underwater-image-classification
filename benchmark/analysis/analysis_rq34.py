# ===== RQ3 + RQ4 SECONDARY ANALYSES on the D20 grid (CPU only) - pre-specified families (D23) =====
# RQ3 protocol sensitivity: the same enhanced-vs-raw contrasts (clean-test macro-F1, Δ = mean over seeds) under
#   P0 primary      clean test, photo-group unit        (= analysis_d23.py)
#   P1 leaky test   official test incl. near-copies of training images, group unit
#   P2 image unit   clean test, every image its own unit (ignores near-duplicate correlation)
#   P3 naive        official test + image unit
#   P4 unexposed    clean test minus images near-duplicate (pHash <= 6) to the enhancer's KNOWN training collections
#                   (learned enhancers only, D14) + exposed-vs-unexposed gap
#   Each protocol gets its own Holm family over its contrasts; we report how many conclusions change vs P0.
# RQ4 severity: logistic GEE  correct ~ enh * z_wc + C(label) + enh:C(label), clusters = photo groups, all seeds
#   stacked (X3b specification, decision D11); paired OLS check d_i ~ z_wc + C(label), cluster-robust SE.
#   Holm over all (backbone, version) interaction tests.
# RQ4 oracle: best-of(raw, enhanced) per image (Awad et al. 2026 mixed-set bound) vs the SAME bound between two raw
#   seeds (seed-noise control). Attributable headroom = oracle gain - seed-noise gain; group bootstrap CI; Holm.
# Standard methods (Holm 1979; GEE Liang & Zeger 1986; cluster bootstrap/permutation) - not claimed as novel.
import os, sys, glob, json, argparse, itertools, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from analysis_d23 import macro_f1, holm, load_runs, effect, DESIGN
try:
    import statsmodels.api as sm, statsmodels.formula.api as smf
except ImportError:                       # local tests only; Kaggle has statsmodels
    sm = smf = None
THR = 6
LEARNED = ["semiuir", "ssuie", "cclnet"]
# Known training collections among those hashed in X2b (D14; verified 10 Dec 2026 from the papers):
#   Semi-UIR: EUVP unpaired (Huang et al. 2023).
#   SS-UIE:   UIEB (800 pairs) and LSUI (3,879 pairs) (Peng & Bian 2025). The paper does not say which data the released
#             checkpoint used, so LSUI raw + reference columns are flagged (conservative). UIEB cannot be audited.
#   CCL-Net:  UIEB only (800 pairs) (Liu et al. 2024) -> no audited collection; exposure unknown (UIEB, limitation).
EXPOSURE = {"semiuir": ["EUVP_unpaired"], "ssuie": ["LSUI"], "cclnet": []}

def ols_cluster(y, X, g):
    """OLS with cluster-robust (CR1) covariance; returns coef, se."""
    XtX_inv = np.linalg.pinv(X.T @ X); b = XtX_inv @ X.T @ y; u = y - X @ b
    G = g.max() + 1; S = np.zeros((X.shape[1], X.shape[1]))
    for k in range(G):
        m = g == k
        if m.any():
            s = X[m].T @ u[m]; S += np.outer(s, s)
    n, p = X.shape; c = G / max(G - 1, 1) * (n - 1) / max(n - p, 1)
    V = c * XtX_inv @ S @ XtX_inv
    return b, np.sqrt(np.maximum(np.diag(V), 0))

def main(a):
    from scipy.stats import norm
    d = pd.read_csv(a.data_csv); te = d[d["subset"] == "test"].reset_index(drop=True)
    K = int(d["label"].max()) + 1; y_all = te["label"].values
    leak = te["test_leak"].astype(str).str.lower().isin(["true", "1"]).values; clean = ~leak
    g_all = pd.factorize(te["group"])[0]
    key = te["path_orig"].map(os.path.basename).values
    # exposure flags per collection (x2b distances, matched on file name)
    expo = {}
    if a.distances:
        D = pd.read_csv(a.distances); D["key"] = D["path"].map(os.path.basename); D = D.set_index("key")
        for v, cols in EXPOSURE.items():
            cc = [c for c in D.columns if any(c.startswith("d_" + k) for k in cols)]
            expo[v] = (D.loc[key, cc].min(1).values <= THR) if cc else np.zeros(len(te), bool)
    sev = None
    if a.degradation:
        S = pd.read_csv(a.degradation); S["key"] = S["path_orig"].map(os.path.basename)
        sev = within_class_z(S).set_index("key").loc[key, "z_wc"].values

    runs = load_runs(a.runs, a.dataset); cond, vers = DESIGN[a.dataset]
    cond = a.conditions or cond; vers = a.versions or vers
    def P(r, mask):
        lab = np.load(f"{r}/test_labels.npy"); assert (lab == y_all).all(), f"test order mismatch in {r}"
        return np.load(f"{r}/test_logits.npy").argmax(1)[mask]
    rq3, rq4s, rq4o = [], [], []
    for b, v in itertools.product(cond, vers):
        seeds = sorted(s for (m, vv, s) in runs if m == b and vv == v and (m, "orig", s) in runs)
        if not seeds: continue
        protos = {"P0_primary": (clean, True), "P1_leaky_test": (np.ones(len(te), bool), True),
                  "P2_image_unit": (clean, False), "P3_naive": (np.ones(len(te), bool), False)}
        if v in expo and expo[v].any():      # no audited exposure (e.g. CCL-Net: UIEB only) -> P4 would just repeat P0
            protos["P4_unexposed"] = (clean & ~expo[v], True); protos["P4b_exposed"] = (clean & expo[v], True)
        for pname, (mask, grouped) in protos.items():
            if mask.sum() < 20: continue
            yy = y_all[mask]; gg = pd.factorize(g_all[mask])[0] if grouped else np.arange(mask.sum())
            Pe = [P(runs[(b, v, s)], mask) for s in seeds]; Pr = [P(runs[(b, "orig", s)], mask) for s in seeds]
            obs, lo, hi, p = effect(yy, gg, K, Pe, Pr, a.B_boot, a.B_perm, a.seed)
            rq3.append({"backbone": b, "version": v, "protocol": pname, "n_images": int(mask.sum()),
                        "n_units": int(gg.max() + 1), "n_seeds": len(seeds), "delta_mF1": obs, "ci95_lo": lo, "ci95_hi": hi, "p": p})
        # ---------- RQ4 severity interaction (clean test) ----------
        if sev is not None:
            m = clean & np.isfinite(sev); rows = []
            for s in seeds:
                for enh, r in ((1, runs[(b, v, s)]), (0, runs[(b, "orig", s)])):
                    rows.append(pd.DataFrame({"correct": (P(r, m) == y_all[m]).astype(int), "enh": enh, "z_wc": sev[m],
                                              "label": y_all[m], "gid": g_all[m], "seed": s}))
            L = pd.concat(rows, ignore_index=True)
            rec = {"backbone": b, "version": v, "n_seeds": len(seeds)}
            if smf is not None:
                try:
                    fml = "correct ~ enh * z_wc + C(label) + enh:C(label)"
                    rg = smf.gee(fml, groups="gid", data=L, family=sm.families.Binomial(),
                                 cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=100)
                    rec.update(gee_logOR_int=float(rg.params["enh:z_wc"]), gee_p=float(rg.pvalues["enh:z_wc"]))
                except Exception as e:
                    print(f"  GEE failed {b}/{v}: {type(e).__name__}: {str(e)[:80]}")
            # paired check: per-image accuracy difference (mean over seeds) ~ z_wc + C(label), cluster-robust SE
            dd = np.mean([(P(runs[(b, v, s)], m) == y_all[m]).astype(float) - (P(runs[(b, "orig", s)], m) == y_all[m]) for s in seeds], 0)
            lab = y_all[m]
            X = np.column_stack([np.ones(m.sum()), sev[m]] + [(lab == c).astype(float) for c in np.unique(lab)[1:]])
            coef, se = ols_cluster(dd, X, pd.factorize(g_all[m])[0])
            rec.update(ols_slope=float(coef[1]), ols_p=float(2 * norm.sf(abs(coef[1] / se[1]))) if se[1] > 0 else 1.0)
            rq4s.append(rec)
        # ---------- RQ4 oracle vs seed noise (clean test) ----------
        yy = y_all[clean]; gg = pd.factorize(g_all[clean])[0]
        raw = {s: P(runs[(b, "orig", s)], clean) for s in seeds}; enh = {s: P(runs[(b, v, s)], clean) for s in seeds}
        orc = lambda pa, pb: np.where(pa == yy, pa, pb)                     # oracle: right if either is right
        def stat(idx):
            gain = np.mean([macro_f1(yy[idx], orc(raw[s], enh[s])[idx], K) - macro_f1(yy[idx], raw[s][idx], K) for s in seeds])
            pairs = list(itertools.permutations(seeds, 2))
            noise = np.mean([macro_f1(yy[idx], orc(raw[s], raw[t])[idx], K) - macro_f1(yy[idx], raw[s][idx], K) for s, t in pairs]) if pairs else np.nan
            return gain, noise
        full = np.arange(len(yy)); gain, noise = stat(full)
        rng = np.random.default_rng(a.seed); G = gg.max() + 1; order = np.argsort(gg, kind="stable")
        starts = np.searchsorted(gg[order], np.arange(G)); sizes = np.bincount(gg, minlength=G); bs = []
        for _ in range(a.B_boot_oracle if len(seeds) > 1 else 0):
            pick = rng.integers(0, G, G); idx = np.concatenate([order[starts[k]:starts[k] + sizes[k]] for k in pick])
            g1, n1 = stat(idx); bs.append(g1 - n1)
        lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
        se_b = np.std(bs, ddof=1) if len(bs) > 1 else np.nan
        p_o = float(2 * norm.sf(abs((gain - noise) / se_b))) if bs and se_b > 0 else np.nan
        rq4o.append({"backbone": b, "version": v, "n_seeds": len(seeds), "oracle_gain_mF1": gain, "seed_noise_gain_mF1": noise,
                     "attributable_mF1": gain - noise, "ci95_lo": lo, "ci95_hi": hi, "p_boot_normal": p_o})
    R3 = pd.DataFrame(rq3)
    if len(R3):
        R3["p_holm_within_protocol"] = R3.groupby("protocol")["p"].transform(lambda s: holm(s.values))
        R3["sig"] = R3["p_holm_within_protocol"] < 0.05
        base = R3[R3.protocol == "P0_primary"].set_index(["backbone", "version"])
        R3["sig_P0"] = [base["sig"].get((b, v), np.nan) for b, v in zip(R3.backbone, R3.version)]
        R3["sign_flip_vs_P0"] = [np.sign(x) != np.sign(base["delta_mF1"].get((b, v), np.nan)) for b, v, x in zip(R3.backbone, R3.version, R3.delta_mF1)]
    R4s, R4o = pd.DataFrame(rq4s), pd.DataFrame(rq4o)
    for T, col in ((R4s, "gee_p"), (R4s, "ols_p"), (R4o, "p_boot_normal")):
        if len(T) and col in T and T[col].notna().any():
            ok = T[col].notna(); T.loc[ok, col + "_holm"] = holm(T.loc[ok, col].values)
    os.makedirs(a.out, exist_ok=True)
    for name, T in (("rq3_protocol", R3), ("rq4_severity", R4s), ("rq4_oracle", R4o)):
        T.to_csv(f"{a.out}/{name}_{a.dataset}.csv", index=False)
    if len(R3):
        summ = R3.groupby("protocol").agg(contrasts=("sig", "size"), significant=("sig", "sum"),
                                          changed_vs_P0=("sig", lambda s: int((s != R3.loc[s.index, "sig_P0"]).sum())),
                                          sign_flips=("sign_flip_vs_P0", "sum"))
        print("RQ3 summary (Holm within protocol):\n" + summ.to_string())
    print(f"saved rq3 ({len(R3)} rows), rq4 severity ({len(R4s)}), rq4 oracle ({len(R4o)}) -> {a.out}")
    return R3, R4s, R4o

def within_class_z(S, min_train=15):
    """X3b within-class standardised severity: per class, z = (score - mean_train) / sd_train (global fallback)."""
    tr = (S["subset"] == "train").values; s_all = S["degradation_score"].values; z = np.full(len(S), np.nan)
    gmu, gsd = s_all[tr].mean(), s_all[tr].std()
    for c, idx in S.groupby("label").indices.items():
        trc = s_all[idx][tr[idx]]
        mu, sd = (trc.mean(), trc.std(ddof=1)) if len(trc) >= min_train else (gmu, gsd)
        z[idx] = (s_all[idx] - mu) / (sd if sd > 0 else 1.0)
    return S.assign(z_wc=z)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aqua20", choices=list(DESIGN)); ap.add_argument("--runs", required=True)
    ap.add_argument("--data_csv", required=True); ap.add_argument("--distances"); ap.add_argument("--degradation")
    ap.add_argument("--out", default="."); ap.add_argument("--B_boot", type=int, default=2000); ap.add_argument("--B_perm", type=int, default=5000)
    ap.add_argument("--B_boot_oracle", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conditions", nargs="*"); ap.add_argument("--versions", nargs="*")
    main(ap.parse_args())
