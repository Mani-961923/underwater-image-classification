# ===== X2: ENHANCER TRAINING-SET OVERLAP AUDIT (approved run-order step 3) — CPU, ~10-20 min =====
# Question: do our benchmark images (AQUA20, F4K) also appear in the data the learned enhancers were trained on?
#   - Semi-UIR (CVPR 2023): unlabeled training images sampled from the EUVP UNPAIRED set; labeled pairs from UIEB + synthetic.
#   - U-shape Transformer (TIP 2023): LSUI (sources RUIE, SQUID, WaterGAN, UGAN data); variants also trained on EUVP pairs.
#   - VRS-UIE / RD-UIE: UIEB + LSUI.  AQUA20 itself was built mostly from EUVP (Fuad et al. 2025).
# Method (standard, not claimed as novel): exact duplicates by MD5 + near-duplicates by 64-bit perceptual hash (pHash,
#   DCT of 32x32 grey image) with Hamming-distance thresholds, as in near-duplicate audits (Barz & Denzler 2020) and our
#   own split audit (split_cell.py, Hamming <= 6). Pairs are shown in montages for visual verification.
# UIEB is NOT checked here: its licence forbids redistribution, so third-party Kaggle copies are not used.
# Uses only numpy, pandas, cv2. Inputs: aqua20-clahe (aqua20_data.csv + images), f4k-data-prep,
#   Kaggle datasets pamuduranasinghe/euvp-dataset and noureldin199/lsui-large-scale-underwater-image-dataset
import os, glob, hashlib, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
OUT = "/kaggle/working"; IN = "/kaggle/input"
THRESH = [0, 4, 6, 8, 10]          # Hamming thresholds reported; 6 = the threshold used for our own split audit
EXT = (".jpg", ".jpeg", ".png", ".bmp")

def phash_md5(path):
    try:
        raw = open(path, "rb").read()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None: return None
        g = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        low = cv2.dct(g)[:8, :8].flatten()
        bits = (low > np.median(low[1:])).astype(np.uint8)          # median excludes the DC term
        return int(np.packbits(bits).view(">u8")[0]), hashlib.md5(raw).hexdigest()
    except Exception:
        return None

def hash_paths(paths):
    with Pool(os.cpu_count()) as pool:
        res = pool.map(phash_md5, paths, chunksize=64)
    ok = [r is not None for r in res]
    df = pd.DataFrame({"path": [p for p, k in zip(paths, ok) if k]})
    df["phash"] = np.array([r[0] for r in res if r is not None], dtype=np.uint64)
    df["md5"] = [r[1] for r in res if r is not None]
    print(f"   hashed {len(df)} / {len(paths)} files ({len(paths) - len(df)} unreadable)")
    return df

def min_hamming(q, ref, chunk=200):
    """For every query hash: minimum Hamming distance to ref hashes and the index of that ref."""
    best_d = np.full(len(q), 65, np.int64); best_i = np.full(len(q), -1, np.int64)
    for a in range(0, len(q), chunk):
        x = np.bitwise_xor(q[a:a + chunk, None], ref[None, :])
        d = np.bitwise_count(x).astype(np.int64)
        best_i[a:a + chunk] = d.argmin(1); best_d[a:a + chunk] = d.min(1)
    return best_d, best_i

def ref_subset(path):
    """Tag a reference image by its folder path (keeps EUVP sub-collections apart)."""
    p = path.lower()
    src = "EUVP" if "euvp" in p else ("LSUI" if "lsui" in p else "other")
    parts = [x for x in os.path.dirname(path).split("/") if x]
    tail = "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1] if parts else ""
    return src, f"{src}:{tail}"

def montage(pairs, title, fname, n=12, size=128):
    """Side-by-side (benchmark | reference) thumbnails for visual verification."""
    if not len(pairs): return
    rows = []
    for _, r in pairs.head(n).iterrows():
        a, b = cv2.imread(r["path"]), cv2.imread(r["ref_path"])
        if a is None or b is None: continue
        a, b = cv2.resize(a, (size, size)), cv2.resize(b, (size, size))
        bar = np.full((size, 6, 3), 255, np.uint8)
        tile = np.hstack([a, bar, b]); cv2.putText(tile, f"d={r['hamming']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        rows.append(tile)
    if not rows: return
    grid = [np.hstack(rows[i:i + 3] + [np.zeros_like(rows[0])] * (3 - len(rows[i:i + 3]))) for i in range(0, len(rows), 3)]
    img = np.vstack(grid); cv2.imwrite(f"{OUT}/{fname}", img)
    try:
        from IPython.display import display, Image as IPImage
        print(title); display(IPImage(filename=f"{OUT}/{fname}"))
    except Exception:
        print(title, "->", fname)

# ---------------- reference sets (enhancer training data) ----------------
ref_paths = sorted(p for p in glob.glob(f"{IN}/**/*", recursive=True)
                   if p.lower().endswith(EXT) and ("euvp" in p.lower() or "lsui" in p.lower()))
print(f"Reference images found: {len(ref_paths)}")
assert ref_paths, "attach the EUVP and LSUI Kaggle datasets"
R = hash_paths(ref_paths)
R[["source", "subset"]] = pd.DataFrame([ref_subset(p) for p in R["path"]], index=R.index)
print(R.groupby(["source", "subset"]).size().to_string())
R_hash = R["phash"].values; md5_ref = set(R["md5"])

# ---------------- calibration: how far apart are UNRELATED images? ----------------
rng = np.random.default_rng(0)
i, j = rng.integers(0, len(R), 20000), rng.integers(0, len(R), 20000); keep = i != j
d_rand = np.bitwise_count(np.bitwise_xor(R_hash[i[keep]], R_hash[j[keep]]))
print(f"\nCalibration - Hamming distance between random reference pairs: median {np.median(d_rand):.0f}, "
      f"1st percentile {np.percentile(d_rand, 1):.0f}, share <= 10: {100 * (d_rand <= 10).mean():.3f}%")

# ---------------- benchmark sets ----------------
summary, all_hits = [], []
for ds in ["aqua20", "f4k"]:
    f = glob.glob(f"{IN}/**/{ds}_data.csv", recursive=True)
    if not f: print(f"[skip] {ds}_data.csv not attached"); continue
    base = os.path.dirname(f[0]); d = pd.read_csv(f[0])
    print(f"\n######## {ds}: {len(d)} images")
    B = hash_paths((base + "/" + d["path_orig"]).tolist())
    B = B.merge(pd.DataFrame({"path": base + "/" + d["path_orig"], "subset": d["subset"].values,
                              "label": d["label"].values,
                              "test_leak": d["test_leak"].values if "test_leak" in d else False}), on="path", how="left")
    dmin, imin = min_hamming(B["phash"].values, R_hash)
    B["hamming"] = dmin; B["ref_path"] = R["path"].values[imin]
    B["ref_source"] = R["source"].values[imin]; B["ref_subset"] = R["subset"].values[imin]
    B["md5_exact"] = B["md5"].isin(md5_ref)
    B["dataset"] = ds; all_hits.append(B)
    # NOTE: our stored images are re-encoded 256 px copies, so MD5 matches are not expected; pHash is the real test.
    clean = ~B["test_leak"].astype(str).str.lower().isin(["true", "1"])
    groups = [("all", np.ones(len(B), bool)), ("train", B["subset"] == "train"), ("val", B["subset"] == "val"),
              ("test", B["subset"] == "test"), ("test_clean", (B["subset"] == "test") & clean)]
    for gname, m in groups:
        m = np.asarray(m)
        row = {"dataset": ds, "split": gname, "n": int(m.sum()), "md5_exact": int(B["md5_exact"][m].sum())}
        for t in THRESH:
            row[f"pct_d<={t}"] = round(100 * (B["hamming"][m] <= t).mean(), 2)
        for src in ["EUVP", "LSUI"]:
            row[f"pct_d<=6_{src}"] = round(100 * ((B["hamming"][m] <= 6) & (B["ref_source"][m] == src)).mean(), 2)
        summary.append(row)
    print("Nearest-reference distance distribution (all images):")
    print(pd.cut(B["hamming"], [-1, 0, 4, 6, 8, 10, 16, 24, 64]).value_counts().sort_index().to_string())
    print("Which reference sub-collections the d<=6 matches come from:")
    print(B.loc[B["hamming"] <= 6, "ref_subset"].value_counts().head(12).to_string())
    hits = B[B["hamming"] <= 6].sort_values("hamming")
    montage(hits.sample(min(12, len(hits)), random_state=0).sort_values("hamming") if len(hits) else hits,
            f"{ds}: random matches with d<=6 (benchmark | enhancer training image)", f"x2_{ds}_matches_d6.png")
    border = B[(B["hamming"] > 6) & (B["hamming"] <= 10)]
    montage(border.sample(min(12, len(border)), random_state=0).sort_values("hamming") if len(border) else border,
            f"{ds}: borderline pairs 6<d<=10 (check by eye)", f"x2_{ds}_borderline_d7_10.png")

S = pd.DataFrame(summary); H = pd.concat(all_hits) if all_hits else pd.DataFrame()
S.to_csv(f"{OUT}/x2_overlap_summary.csv", index=False)
if len(H):
    H[["dataset", "path", "subset", "label", "test_leak", "hamming", "md5_exact", "ref_source", "ref_subset", "ref_path"]] \
        .to_csv(f"{OUT}/x2_nearest_reference.csv", index=False)
print("\n=================== SUMMARY: % of benchmark images with a near-duplicate in enhancer training data ===================")
print(S.to_string(index=False))
print("\nDONE")
