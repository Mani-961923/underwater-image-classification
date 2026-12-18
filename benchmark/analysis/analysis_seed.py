# ===== D32 SEED-AWARE (TWO-LEVEL) SENSITIVITY ANALYSIS (CPU only) =====
# Approved 13 Dec 2026 20:34 IST (D32, option B), AFTER all primary results were known (disclosed in Table S2).
# Why: the pre-registered CIs/p-values (analysis_d23.effect) resample test groups only and are conditional on the
#      trained models; the seed-to-seed SD of the paired effect is 1-6 mF1 points for the fine-tuned CNNs/EVA-02.
# What: for every seed-paired contrast, a two-level bootstrap that resamples
#         (1) seeds with replacement (the same seed index for both arms, keeping the pairing), and
#         (2) test groups with replacement (the same groups for every seed),
#       and averages the per-seed statistic over the drawn seeds.  Percentile 95% CI;
#       two-sided bootstrap p = min(1, 2 * min(#{d*<=0}+1, #{d*>=0}+1) / (B+1)).
#       Also reported: seed-level SD of the per-seed effect on the full clean test and a t-interval over seeds.
#       Holm within the same families as the primary analysis. With S=1 (DINOv3-LP) this reduces to the
#       group bootstrap. Known caveat: with S=3-5 the bootstrap under-states seed variance by about (S-1)/S,
#       hence the t-interval is reported alongside.
# The pre-registered analysis stays primary; headline wording must hold under BOTH analyses.
import numpy as np
from scipy import stats as st

def group_index(g):
    G = g.max() + 1; order = np.argsort(g, kind="stable")
    starts = np.searchsorted(g[order], np.arange(G)); sizes = np.bincount(g, minlength=G)
    return G, order, starts, sizes

def two_level(stat, S, g, B=5000, seed=0):
    """stat(s, idx) -> per-seed statistic on test-index array idx. Returns dict."""
    n = len(g); full = np.arange(n)
    per_seed = np.array([stat(s, full) for s in range(S)])
    obs = per_seed.mean()
    G, order, starts, sizes = group_index(g)
    rng = np.random.default_rng(seed)
    D = np.empty((B, S))
    for b in range(B):                                   # group resample shared by all seeds
        pick = rng.integers(0, G, G)
        idx = np.concatenate([order[starts[k]:starts[k] + sizes[k]] for k in pick])
        D[b] = [stat(s, idx) for s in range(S)]
    rs = np.random.default_rng(seed + 7)
    sp = rs.integers(0, S, (B, S))                       # seed resample (independent of the group draw)
    boots = np.take_along_axis(D, sp, axis=1).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min((boots <= 0).sum() + 1, (boots >= 0).sum() + 1) / (B + 1))
    out = {"delta": obs, "ci2_lo": lo, "ci2_hi": hi, "p_2level": p, "n_seeds": S,
           "group_only_lo": np.percentile(D.mean(1), 2.5), "group_only_hi": np.percentile(D.mean(1), 97.5)}
    if S > 1:
        sd = per_seed.std(ddof=1); h = st.t.ppf(0.975, S - 1) * sd / np.sqrt(S)
        out.update({"seed_sd": sd, "t_lo": obs - h, "t_hi": obs + h,
                    "p_t": float(st.ttest_1samp(per_seed, 0).pvalue) if sd > 0 else (0.0 if obs != 0 else 1.0),
                    "per_seed": " ".join(f"{x:+.4f}" for x in per_seed)})
    else:
        out.update({"seed_sd": np.nan, "t_lo": np.nan, "t_hi": np.nan, "p_t": np.nan, "per_seed": f"{obs:+.4f}"})
    return out

def diff_stat(y, K, Pa, Pb, f1):
    """per-seed mF1(Pa[s]) - mF1(Pb[s]) on idx."""
    return lambda s, idx: f1(y[idx], Pa[s][idx], K) - f1(y[idx], Pb[s][idx], K)

def interaction_stat(y, K, Pv_nj, Pr_nj, Pv_j, Pr_j, f1):
    """per-seed [d_nojitter - d_jitter] on idx (D28)."""
    return lambda s, idx: ((f1(y[idx], Pv_nj[s][idx], K) - f1(y[idx], Pr_nj[s][idx], K))
                           - (f1(y[idx], Pv_j[s][idx], K) - f1(y[idx], Pr_j[s][idx], K)))
