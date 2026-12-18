# ===== D24 EIA-LoRA PILOT ANALYSIS (AQUA20, CPU only; own Holm family of 2) =====
# Approved 9 Dec 2026 (D24), fixed before any pilot run existed:
#   arms      DINOv3-LoRA raw-only (D20 runs, variant 'orig'), enhancement-as-augmentation ('enhaug'), EIA ('eia');
#             seeds 42, 1, 2, 3, 4; all tested on the RAW clean test set (primary).
#   contrasts C1 = EIA - enhaug (the consistency term's added value), C2 = enhaug - raw-only (augmentation's value).
#   estimate  mean over paired seeds of the macro-F1 difference (as Eq. 4); CI = 95% cluster bootstrap over photo groups;
#             p = paired cluster permutation test - identical machinery to analysis_d23.effect.
#   family    Holm over {C1, C2}.
#   go/no-go  EIA counts as a method contribution only if the 95% CI of C1 lies entirely above 0 (D10/D24);
#             otherwise it is reported as a negative ablation.
import os, sys, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analysis_d23 as A

CONTRASTS = [("eia", "enhaug"), ("enhaug", "orig")]
MODEL = "dinov3_lora"; SEEDS = [42, 1, 2, 3, 4]

def analyse_eia(runs, data_csv, B_boot=2000, B_perm=5000, seed=0, model=MODEL, seeds=SEEDS):
    d = pd.read_csv(data_csv); te = d[d["subset"] == "test"].reset_index(drop=True)
    K = int(d["label"].max()) + 1; clean = ~te["test_leak"].astype(str).str.lower().isin(["true", "1"]).values
    y_all = te["label"].values; y = y_all[clean]; g = pd.factorize(pd.factorize(te["group"])[0][clean])[0]
    def P(r):
        lab = np.load(f"{r}/test_labels.npy"); assert (lab == y_all).all(), f"test order mismatch in {r}"
        return np.load(f"{r}/test_logits.npy").argmax(1)[clean]
    rows, missing = [], []
    for a, b in CONTRASTS:
        ss = [s for s in seeds if (model, a, s) in runs and (model, b, s) in runs]
        if not ss: missing.append(f"{a}-{b}"); continue
        Pa = [P(runs[(model, a, s)]) for s in ss]; Pb = [P(runs[(model, b, s)]) for s in ss]
        obs, lo, hi, p = A.effect(y, g, K, Pa, Pb, B_boot, B_perm, seed)
        rows.append({"contrast": f"{a} - {b}", "n_seeds": len(ss), "seeds": " ".join(map(str, ss)),
                     f"mF1_{a}": np.mean([A.macro_f1(y, q, K) for q in Pa]), f"mF1_{b}": np.mean([A.macro_f1(y, q, K) for q in Pb]),
                     "delta_mF1": obs, "ci95_lo": lo, "ci95_hi": hi, "p_perm": p})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm_eia"] = A.holm(t["p_perm"].values); t["sig"] = t["p_holm_eia"] < 0.05
    go = bool(len(t) and (t["contrast"] == "eia - enhaug").any() and t.loc[t["contrast"] == "eia - enhaug", "ci95_lo"].iloc[0] > 0)
    return t, missing, go

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--data_csv", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--B_boot", type=int, default=2000); ap.add_argument("--B_perm", type=int, default=5000)
    a = ap.parse_args()
    runs = A.load_runs(a.runs, "aqua20")
    t, miss, go = analyse_eia(runs, a.data_csv, a.B_boot, a.B_perm)
    print(t.to_string()); print("MISSING:", miss or "none"); print("GO (EIA CI above 0):", go)
    os.makedirs(a.out, exist_ok=True); t.to_csv(f"{a.out}/d24_eia_aqua20.csv", index=False)
