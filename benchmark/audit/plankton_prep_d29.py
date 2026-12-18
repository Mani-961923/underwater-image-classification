# ===== D29 PlanktonSet prep (CPU): near-duplicate groups + clean test on top of plankton-data-prep =====
# Input : the plankton-data-prep notebook output (plankton_data.csv + 256-px orig/clahe images; split MD5-grouped).
# Output: /kaggle/working/plankton_data.csv + the same images (copied, same relative paths), with
#   phash          64-bit DCT pHash of the stored 256-px orig image (identical to X2/X2b and seaanimals_prep)
#   group          union-find over EXACT duplicates only (same file MD5 or same decoded 256-px pixels) (cluster unit)
#   d_trainval     min pHash distance to any TRAIN/VAL image (itself excluded) - REPORTED ONLY (audit)
#   test_leak      test image that is an exact duplicate of a train/val image -> excluded from the clean test
# D29b (12 Dec): pHash <= 6 was tried first (v1) and failed on these grayscale silhouettes (72% of test flagged,
#   2,378 with a different-class match, one chained group of 21,228 images), so leak control uses exact duplicates.
# The split itself is unchanged. Montages of matched pairs are saved for a visual check of the threshold.
import os, glob, shutil, hashlib, numpy as np, pandas as pd, cv2
IN = os.environ.get("PL_INPUT_ROOT", "/kaggle/input"); OUT = os.environ.get("PL_OUT", "/kaggle/working")
THR = 6

f = [p for p in glob.glob(f"{IN}/**/plankton_data.csv", recursive=True)]
assert len(f) == 1, f"expected exactly one plankton_data.csv, found {f}"
SRC = os.path.dirname(f[0])
df = pd.read_csv(f[0])
for c in ("label", "class", "subset", "path_orig", "path_clahe"):
    assert c in df.columns, f"plankton_data.csv lacks column {c}"
print("images", len(df), "| classes", df["label"].nunique(), "|", df["subset"].value_counts().to_dict(), flush=True)

def phash_md5_bytes(raw):   # identical to X2/X2b
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(g)[:8, :8].flatten(); bits = (low > np.median(low[1:])).astype(np.uint8)
    return int(np.packbits(bits).view(">u8")[0]), hashlib.md5(img.tobytes()).hexdigest()   # md5 of decoded PIXELS

ph, md5 = [], []
for k, p in enumerate(df["path_orig"]):
    a, b = phash_md5_bytes(open(f"{SRC}/{p}", "rb").read()); ph.append(a); md5.append(b)
    if k % 5000 == 0: print("hashed", k, flush=True)
df["phash"] = np.array(ph, dtype=np.uint64); df["md5_pix"] = md5
for c in ("path_orig", "path_clahe"):                                   # copy images (same relative paths)
    for p in df[c]:
        d = f"{OUT}/{p}"; os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copyfile(f"{SRC}/{p}", d)
print("copied", 2 * len(df), "images", flush=True)

q = df["phash"].values; n = len(q)
trval = df["subset"].isin(["train", "val"]).values
tv_idx = np.nonzero(trval)[0]
d_tv = np.full(n, 65, np.int64); nn_tv = np.full(n, -1, np.int64)
parent = np.arange(n)
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
CH = 300
for a in range(0, n, CH):
    d = np.bitwise_count(np.bitwise_xor(q[a:a + CH, None], q[None, :])).astype(np.int64)
    rows = np.arange(a, min(a + CH, n))
    d[rows - a, rows] = 99                                              # never match itself
    dt = d[:, tv_idx]; j = dt.argmin(1)
    d_tv[rows] = dt[np.arange(len(rows)), j]; nn_tv[rows] = tv_idx[j]
for col in ("md5_pix",) + (("md5",) if "md5" in df.columns else ()):     # byte-identical files
    for _, idx in df.groupby(col).indices.items():
        for j in idx[1:]:
            ri, rj = find(idx[0]), find(j)
            if ri != rj: parent[ri] = rj
df["group"] = pd.factorize(np.array([find(i) for i in range(n)]))[0]
df["d_trainval"] = d_tv; df["nn_trainval"] = nn_tv
tv_pix = set(df.loc[trval, "md5_pix"])
tv_md5 = set(df.loc[trval, "md5"]) if "md5" in df.columns else set()
same = df["md5_pix"].isin(tv_pix) | (df["md5"].isin(tv_md5) if "md5" in df.columns else False)
df["test_leak"] = (df["subset"] == "test") & same
df["phash_flag_audit"] = (df["subset"] == "test") & (df["d_trainval"] <= THR)          # v1 rule, audit only

te = df[df["subset"] == "test"]; clean = te[~te["test_leak"]]
gs = df.groupby("group").size()
print(f"\nPL_SUMMARY test {len(te)} | leaky {int(te['test_leak'].sum())} ({100*te['test_leak'].mean():.2f}%) "
      f"| clean {len(clean)} in {clean['group'].nunique()} groups "
      f"| groups total {df['group'].nunique()} | multi-image groups {int((gs > 1).sum())} "
      f"| largest group {int(gs.max())} images | images in multi-image groups {int(gs[gs > 1].sum())}", flush=True)
print("largest groups (size, n classes):", [(int(s), int(df.loc[df['group'] == g, 'label'].nunique()))
                                            for g, s in gs.sort_values(ascending=False).head(8).items()])
au = te[te["phash_flag_audit"]]
print(f"AUDIT pHash<={THR} rule (not used): flagged {len(au)} ({100*len(au)/len(te):.2f}%), different-class nearest match",
      int((au["label"].values != df.loc[au["nn_trainval"].values, "label"].values).sum()))
lk = te[te["test_leak"]]
print("exact-duplicate leaky test images with a different-class train/val copy (conflicting labels):",
      int((lk["label"].values != df.loc[lk["nn_trainval"].values, "label"].values).sum()))
print("clean-test classes:", clean["label"].nunique(), "of", df["label"].nunique())
print("d_trainval distribution (test):", pd.cut(te["d_trainval"], [-1, 0, 4, 6, 8, 10, 16, 64]).value_counts().sort_index().to_dict())

def montage(idx, fname, n=16, s=96):
    tiles = []
    for i in list(idx)[:n]:
        a = cv2.resize(cv2.imread(f"{OUT}/{df.at[i, 'path_orig']}"), (s, s))
        b = cv2.resize(cv2.imread(f"{OUT}/{df.at[nn_tv[i], 'path_orig']}"), (s, s))
        t = np.hstack([a, b]); cv2.putText(t, f"d={int(d_tv[i])}", (2, 12), 0, 0.4, (0, 0, 255), 1); tiles.append(t)
    if tiles:
        while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(f"{OUT}/{fname}", np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))
rs = np.random.RandomState(0)
for lo, hi, name in [(0, THR, "pl_pairs_d0_6.jpg"), (THR + 1, 10, "pl_pairs_d7_10.jpg")]:
    cand = np.array(te.index[(te["d_trainval"] >= lo) & (te["d_trainval"] <= hi)])
    montage(rs.permutation(cand), name)
df.assign(phash=[str(int(x)) for x in df["phash"]]).to_csv(f"{OUT}/plankton_data.csv", index=False)
print("PL_PREP_DONE", len(df))
