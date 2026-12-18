# ===== D25 SEA ANIMALS EXTERNAL TEST (CPU only; own Holm family) =====
# Fixed before the external run (D25, Methods 3.4/4.6):
#   model     DINOv3 linear probe fitted on AQUA20 version v, applied to Sea Animals processed with the same version v
#   contrasts Delta_v = mF1_SA(v) - mF1_SA(raw) on the CLEAN Sea Animals set (9,705 images; near-copies of AQUA20
#             train/val excluded), v in {CLAHE, Semi-UIR, SS-UIE, CCL-Net} (+ MLLE if run)
#   CI / p    cluster bootstrap / paired cluster permutation over Sea Animals near-duplicate groups (analysis_d23.effect)
#   family    Holm over the available contrasts (4, or 5 with MLLE)
#   sensitivity  drop the two imperfectly mapped classes (Turtle_Tortoise -> Turtle, Nudibranchs -> SeaSlug)
# The probe predicts over all 20 AQUA20 classes; macro-F1 averages over classes present in labels or predictions.
import os, sys, glob, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analysis_d23 as A

VERSIONS = ["clahe", "mlle", "semiuir", "ssuie", "cclnet"]
SENS_DROP = ["turtle", "seaslug"]                      # AQUA20 class names are lowercase (verified: seaanimals_prep.py)

def load_ext(pattern, ext="seaanimals"):
    """{version: run_dir} for LP runs that carry external-set outputs."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(pattern, "metrics.json"), recursive=True)):
        m = json.load(open(f)); d = os.path.dirname(f)
        if m.get("smoke") or m.get("model") != "dinov3lp" or (m.get("external") or {}).get("dataset") != ext: continue
        if not os.path.exists(f"{d}/ext_logits.npy"): continue
        assert m["variant"] not in runs, f"duplicate external run for {m['variant']}: {runs[m['variant']]} / {d}"
        runs[m["variant"]] = d
    return runs

def analyse_ext(runs, class_names, B_boot=2000, B_perm=5000, seed=0, versions=VERSIONS, drop=None):
    assert "orig" in runs, "raw external run missing"
    r0 = runs["orig"]; y_all = np.load(f"{r0}/ext_labels.npy"); clean = np.load(f"{r0}/ext_clean_mask.npy").astype(bool)
    g_all = pd.factorize(np.load(f"{r0}/ext_groups.npy", allow_pickle=True))[0]
    keep = clean.copy()
    if drop:
        bad = [i for i, c in enumerate(class_names) if str(c).lower() in {x.lower() for x in drop}]
        assert len(bad) == len(drop), f"sensitivity classes not found: {drop} vs {class_names}"
        keep &= ~np.isin(y_all, bad)
    y = y_all[keep]; g = pd.factorize(g_all[keep])[0]; K = len(class_names)
    def P(v):
        r = runs[v]
        assert (np.load(f"{r}/ext_labels.npy") == y_all).all() and (np.load(f"{r}/ext_clean_mask.npy").astype(bool) == clean).all(), f"order mismatch {r}"
        return np.load(f"{r}/ext_logits.npy").argmax(1)[keep]
    pr = P("orig"); raw = A.macro_f1(y, pr, K); rows, missing = [], []
    for v in versions:
        if v not in runs: missing.append(v); continue
        pe = P(v); obs, lo, hi, p = A.effect(y, g, K, [pe], [pr], B_boot, B_perm, seed)
        rows.append({"version": v, "n_images": int(len(y)), "n_groups": int(g.max() + 1), "raw_mF1": raw,
                     "enh_mF1": A.macro_f1(y, pe, K), "raw_acc": float((pr == y).mean()), "enh_acc": float((pe == y).mean()),
                     "delta_mF1": obs, "ci95_lo": lo, "ci95_hi": hi, "p_perm": p})
    t = pd.DataFrame(rows)
    if len(t): t["p_holm_ext"] = A.holm(t["p_perm"].values); t["sig"] = t["p_holm_ext"] < 0.05
    return t, missing

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--aqua20_csv", required=True); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    d = pd.read_csv(a.aqua20_csv); names = d.groupby("label")["class"].first().sort_index().tolist()
    runs = load_ext(a.runs)
    for tag, drop in [("primary", None), ("sens_drop2", SENS_DROP)]:
        t, miss = analyse_ext(runs, names, drop=drop); print(tag); print(t.to_string()); print("missing:", miss)
        t.to_csv(f"{a.out}/d25_ext_seaanimals_{tag}.csv", index=False)
