# ===== X2b: OVERLAP PER ENHANCER-TRAINING COLLECTION (follow-up to X2; same method) — CPU, ~20 min =====
# X2 recorded only the single nearest reference per image. Here: minimum pHash distance of every AQUA20 image to EACH
# training collection separately, so each enhancer can be judged by the data it was actually trained on.
# Hashes are saved (x2b_ref_hashes.csv, x2b_aqua20_hashes.csv) so they never have to be recomputed.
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


def collection(path):
    p = path.lower()
    if "lsui" in p:
        return "LSUI_GT (reference images)" if "/gt/" in p else "LSUI_input (raw)"
    if "unpaired" in p: return "EUVP_unpaired (Semi-UIR unlabeled source)"
    if any(k in p for k in ("underwater_dark", "underwater_imagenet", "underwater_scenes")): return "EUVP_paired"
    return "EUVP_other (test samples / model outputs)"

ref_paths = sorted(p for p in glob.glob(f"{IN}/**/*", recursive=True)
                   if p.lower().endswith(EXT) and ("euvp" in p.lower() or "lsui" in p.lower()))
print(f"Reference images found: {len(ref_paths)}")
assert ref_paths, "attach the EUVP and LSUI Kaggle datasets"
R = hash_paths(ref_paths); R["collection"] = [collection(p) for p in R["path"]]
R.assign(phash=R["phash"].astype(str)).to_csv(f"{OUT}/x2b_ref_hashes.csv", index=False)
print(R["collection"].value_counts().to_string())

f = glob.glob(f"{IN}/**/aqua20_data.csv", recursive=True); assert f, "attach aqua20-clahe"
base = os.path.dirname(f[0]); d = pd.read_csv(f[0])
B = hash_paths((base + "/" + d["path_orig"]).tolist())
B = B.merge(pd.DataFrame({"path": base + "/" + d["path_orig"], "subset": d["subset"].values, "label": d["label"].values,
                          "test_leak": d["test_leak"].values}), on="path", how="left")
B.assign(phash=B["phash"].astype(str)).to_csv(f"{OUT}/x2b_aqua20_hashes.csv", index=False)
clean = ~B["test_leak"].astype(str).str.lower().isin(["true", "1"])
splits = [("all", np.ones(len(B), bool)), ("train", (B["subset"] == "train").values),
          ("test", (B["subset"] == "test").values), ("test_clean", ((B["subset"] == "test") & clean).values)]
rows = []
cols = sorted(R["collection"].unique())
for c in cols:
    dmin, _ = min_hamming(B["phash"].values, R.loc[R["collection"] == c, "phash"].values)
    B[f"d_{c}"] = dmin
    for sname, m in splits:
        rows.append({"collection": c, "split": sname, "n": int(m.sum()),
                     "pct_d<=4": round(100 * (dmin[m] <= 4).mean(), 2), "pct_d<=6": round(100 * (dmin[m] <= 6).mean(), 2)})
anyc = np.min(np.stack([B[f"d_{c}"].values for c in cols]), 0)
for sname, m in splits:
    rows.append({"collection": "ANY (union)", "split": sname, "n": int(m.sum()),
                 "pct_d<=4": round(100 * (anyc[m] <= 4).mean(), 2), "pct_d<=6": round(100 * (anyc[m] <= 6).mean(), 2)})
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/x2b_overlap_per_collection.csv", index=False)
B[["path", "subset", "label", "test_leak"] + [f"d_{c}" for c in cols]].to_csv(f"{OUT}/x2b_aqua20_distances.csv", index=False)
print("\n=================== SUMMARY: % of AQUA20 images with a near-duplicate (pHash Hamming) in each collection ===================")
print(S.pivot_table(index="collection", columns="split", values="pct_d<=6", aggfunc="first")[[s for s, _ in splits]].to_string())
print("\n(d<=4 version)")
print(S.pivot_table(index="collection", columns="split", values="pct_d<=4", aggfunc="first")[[s for s, _ in splits]].to_string())
print("\nDONE")
