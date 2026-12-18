# ===== X3: PER-IMAGE DEGRADATION DESCRIPTORS + PILOT "WHERE DOES CLAHE HELP?" ANALYSIS (CPU, ~10-20 min) =====
# 1) Computes simple, interpretable degradation descriptors for every stored ORIGINAL image (256x256).
# 2) Builds one composite degradation score; severity tertiles are fixed on TRAIN images only.
# 3) Pilot for H4: CLAHE - original accuracy by severity tertile, using saved test logits (group-aware bootstrap).
# Inputs: aqua20-clahe, f4k-data-prep, plankton-data-prep, aqua20-training, aqua20-train-e2e3, aqua20-seeds,
#         aqua20-strong, f4k-plankton-train, f4k-strong, plankton-strong
import os, glob, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
OUT = "/kaggle/working"; SEED = 0; B_BOOT = 2000

# ---------------- descriptors ----------------
def colourfulness(rgb):                                   # Hasler & Suesstrunk (2003)
    R, G, B = [rgb[..., k].astype(np.float32) for k in range(3)]
    rg, yb = R - G, 0.5 * (R + G) - B
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

def uciqe(rgb):                                           # Yang & Sowmya (2015), common OpenCV-LAB implementation
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    chroma = np.sqrt(a ** 2 + b ** 2)
    sat = chroma / np.maximum(np.sqrt(chroma ** 2 + L ** 2), 1e-6)
    lo, hi = np.percentile(L, [1, 99])
    return float(0.4680 * chroma.std() + 0.2745 * (hi - lo) + 0.2576 * sat.mean())

def noise_sigma(gray):                                    # Immerkaer (1996) fast noise estimate
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = gray.shape
    return float(np.sqrt(np.pi / 2) / (6 * (w - 2) * (h - 2)) * np.abs(cv2.filter2D(gray.astype(np.float32), -1, k)[1:-1, 1:-1]).sum())

def describe(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None: return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m = rgb.reshape(-1, 3).astype(np.float32).mean(0) + 1e-3
    dark = cv2.erode(rgb.min(2), np.ones((15, 15), np.uint8))           # dark channel prior, 15x15 patch
    p = np.bincount(lab[..., 0].astype(np.uint8).ravel(), minlength=256) / gray.size; p = p[p > 0]
    return {"r_over_g": m[0] / m[1], "b_over_g": m[2] / m[1],
            "cast_ab": float(np.hypot(lab[..., 1].mean() - 128, lab[..., 2].mean() - 128)),   # colour cast strength
            "dark_channel": float(dark.mean() / 255),                                            # haze / veiling light
            "brightness": float(lab[..., 0].mean() / 255), "rms_contrast": float(lab[..., 0].std() / 255),
            "entropy": float(-(p * np.log2(p)).sum()), "log_lap_var": float(np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var())),
            "noise_sigma": noise_sigma(gray), "colourfulness": colourfulness(rgb), "uciqe": uciqe(rgb)}

# composite score: higher = more degraded. Signs: more cast/haze = worse; more contrast/sharpness/colour = better
SIGNS = {"cast_ab": +1, "dark_channel": +1, "rms_contrast": -1, "log_lap_var": -1, "colourfulness": -1}
SIGNS_GRAY = {"rms_contrast": -1, "log_lap_var": -1, "entropy": -1, "noise_sigma": +1}

def build(ds):
    f = glob.glob(f"/kaggle/input/**/{ds}_data.csv", recursive=True)
    if not f: print(f"[skip] {ds}_data.csv not attached"); return None
    base = os.path.dirname(f[0]); d = pd.read_csv(f[0])
    paths = (base + "/" + d["path_orig"]).tolist()
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(describe, paths, chunksize=64)
    bad = sum(r is None for r in rows); assert bad == 0, f"{bad} unreadable images in {ds}"
    X = pd.DataFrame(rows)
    signs = SIGNS_GRAY if ds == "plankton" else SIGNS
    tr = (d["subset"] == "train").values
    z = sum(s * (X[c] - X.loc[tr, c].mean()) / X.loc[tr, c].std() for c, s in signs.items()) / len(signs)
    X["degradation_score"] = z
    t1, t2 = np.percentile(z[tr], [100 / 3, 200 / 3])                  # thresholds from TRAIN only
    X["severity"] = np.select([z <= t1, z <= t2], ["mild", "medium"], "severe")
    keep = [c for c in ["label", "class", "subset", "group", "test_leak", "path_orig"] if c in d.columns]
    out = pd.concat([d[keep].reset_index(drop=True), X], axis=1)
    out.to_csv(f"{OUT}/{ds}_degradation.csv", index=False)
    print(f"\n=== {ds}: {len(out)} images, severity thresholds (train) {t1:.3f} / {t2:.3f} ===")
    print(out.groupby("subset")["severity"].value_counts().unstack().to_string())
    cols = list(signs) + ["degradation_score"]
    print("Descriptor correlation with composite score (train):")
    print(out.loc[tr, cols].corr()["degradation_score"].round(3).to_string())
    return out

# ---------------- pilot H4: CLAHE - original by severity tertile ----------------
RUNS = {}
for f in sorted(glob.glob("/kaggle/input/**/runs/*/metrics.json", recursive=True)):
    RUNS.setdefault(os.path.basename(os.path.dirname(f)), os.path.dirname(f))
print("Runs found:", len(RUNS))
B6 = ["resnet18", "resnet50", "densenet121", "vit", "convnext", "eva02"]

def pilot(ds, deg, seeds):
    te = deg[deg["subset"] == "test"].reset_index(drop=True)
    y = te["label"].values; g = pd.factorize(te["group"])[0] if "group" in te else np.arange(len(te))
    sev = te["severity"].values; rows = []
    pre = "" if ds == "aqua20" else f"{ds}_"
    for m in B6:
        ss = [s for s in seeds if f"{pre}{m}_orig_improved_ce_none_s{s}" in RUNS and f"{pre}{m}_clahe_improved_ce_none_s{s}" in RUNS]
        if not ss: continue
        P = {}
        for v in ("orig", "clahe"):
            P[v] = []
            for s in ss:
                d = RUNS[f"{pre}{m}_{v}_improved_ce_none_s{s}"]
                assert (np.load(f"{d}/test_labels.npy") == y).all(), "test order mismatch"
                P[v].append(np.load(f"{d}/test_logits.npy").argmax(1) == y)
        Co, Cc = np.mean(P["orig"], 0), np.mean(P["clahe"], 0)       # per-image accuracy averaged over seeds
        rng = np.random.default_rng(SEED)
        for lvl in ["mild", "medium", "severe", "all"]:
            msk = np.ones(len(y), bool) if lvl == "all" else (sev == lvl)
            gi = g[msk]; diff = (Cc - Co)[msk]; ug = np.unique(gi)
            sums = pd.Series(diff).groupby(gi).sum().reindex(ug).values; cnt = pd.Series(diff).groupby(gi).size().reindex(ug).values
            bs = []
            for _ in range(B_BOOT):
                k = rng.integers(0, len(ug), len(ug)); bs.append(sums[k].sum() / cnt[k].sum())
            rows.append({"dataset": ds, "backbone": m, "seeds": len(ss), "severity": lvl, "n_test": int(msk.sum()),
                         "acc_orig": round(Co[msk].mean(), 4), "acc_clahe": round(Cc[msk].mean(), 4),
                         "d_acc_pts": round(100 * diff.mean(), 2),
                         "d_acc_95CI_pts": f"[{100 * np.percentile(bs, 2.5):+.2f}, {100 * np.percentile(bs, 97.5):+.2f}]"})
    return pd.DataFrame(rows)

allp = []
for ds, seeds in [("aqua20", (42, 1, 2)), ("f4k", (42,)), ("plankton", (42,))]:
    deg = build(ds)
    if deg is not None:
        p = pilot(ds, deg, seeds)
        if len(p): allp.append(p)
P = pd.concat(allp) if allp else pd.DataFrame()
P.to_csv(f"{OUT}/x3_clahe_by_severity.csv", index=False)
print("\n=== Pilot H4: CLAHE - original accuracy by degradation tertile (test; group-aware bootstrap CI) ===")
for ds in P["dataset"].unique() if len(P) else []:
    t = P[P.dataset == ds].pivot_table(index="backbone", columns="severity", values="d_acc_pts", aggfunc="first")[["mild", "medium", "severe", "all"]]
    print(f"\n{ds}  (d_acc in percentage points)\n", t.to_string())
print("\nFull table:\n", P.to_string(index=False))
print("\nDONE")
