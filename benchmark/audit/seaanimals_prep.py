# ===== D25: SEA ANIMALS EXTERNAL TEST SET - preparation (Kaggle CPU, ~15-25 min) =====
# 1. Takes the 15 Sea Animals classes shared with AQUA20 (approved mapping; = the 9,738 images of Hossain et al. 2026).
# 2. Same pre-processing as AQUA20 (aqua20-clahe notebook): PIL RGB -> cv2.resize 256x256 INTER_AREA -> JPEG q95;
#    CLAHE on the LAB lightness channel, clip 2.0, 8x8 tiles.
# 3. Near-duplicate audit with the SAME 64-bit pHash as X2b (Hamming <= 6):
#    - vs AQUA20 train + val images  -> 'test_leak' (excluded from the clean external set, like AQUA20's clean test)
#    - vs each enhancer training collection hashed in X2b (EUVP paired / unpaired / other, LSUI) -> d_<collection>
#    - within Sea Animals: exact-MD5 or pHash <= 6 pairs are joined into groups (union-find) -> 'group' (cluster unit)
# 4. Writes seaanimals_data.csv (train.py / lp_dinov3.py layout, subset = 'test'), seaanimals_256/{orig,clahe}/,
#    mlle_inputs_seaanimals.zip (inputs for the learned enhancers), and a montage of near-duplicate pairs to inspect.
# Inputs: Kaggle dataset vencerlanz09/sea-animals-image-dataste; notebook outputs aqua20-clahe (aqua20_data.csv) and
#         x2b-overlap-per-collection (x2b_ref_hashes.csv, x2b_aqua20_hashes.csv).
import os, glob, hashlib, zipfile, re, numpy as np, pandas as pd, cv2
from PIL import Image
from multiprocessing import Pool
IN = os.environ.get("SA_INPUT_ROOT", "/kaggle/input"); OUT = os.environ.get("SA_OUT", "/kaggle/working")
SIZE, CLIP, TILE, THR = 256, 2.0, 8, 6
MAP = {"Corals": "coral", "Crabs": "crab", "Dolphin": "marinedolphin", "Eel": "eel", "Fish": "fish",
       "Jelly Fish": "jellyfish", "Nudibranchs": "seaslug", "Octopus": "octopus", "Sea Rays": "rayfish",
       "Sea Urchins": "seaurchin", "Sharks": "shark", "Shrimp": "shrimp", "Squid": "squid", "Starfish": "starfish",
       "Turtle_Tortoise": "turtle"}
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

# ---------- inputs ----------
f = glob.glob(f"{IN}/**/aqua20_data.csv", recursive=True); assert f, "attach aqua20-clahe"
aq = pd.read_csv(f[0]); cls = aq.drop_duplicates("label").set_index("label")["class"]
by_norm = {norm(c): (int(l), c) for l, c in cls.items()}
missing = [k for k, v in MAP.items() if v not in by_norm]; assert not missing, f"AQUA20 class not found for {missing}"
roots = {os.path.dirname(os.path.dirname(p)) for p in glob.glob(f"{IN}/**/Turtle_Tortoise/*", recursive=True)}
assert len(roots) == 1, f"Sea Animals root not unique: {roots}"
ROOT = roots.pop()
rows = []
for sa_cls, aq_cls in MAP.items():
    files = sorted(p for p in glob.glob(f"{ROOT}/{sa_cls}/*") if os.path.isfile(p))
    assert files, f"no images in {ROOT}/{sa_cls}"
    lab, name = by_norm[aq_cls]
    rows += [{"sa_class": sa_cls, "class": name, "label": lab, "src": p} for p in files]
df = pd.DataFrame(rows)
print("Sea Animals images in the 15 shared classes:", len(df)); print(df["sa_class"].value_counts().to_string())

# ---------- pre-processing (identical to aqua20-clahe) ----------
def clahe_lab(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB); l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=CLIP, tileGridSize=(TILE, TILE)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

def save_jpg(rgb, path):
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

def phash_md5_bytes(raw):   # identical to X2/X2b
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(g)[:8, :8].flatten(); bits = (low > np.median(low[1:])).astype(np.uint8)
    return int(np.packbits(bits).view(">u8")[0]), hashlib.md5(raw).hexdigest()

def work(args):
    i, src = args
    try:
        with Image.open(src) as im:
            rgb = np.array(im.convert("RGB"))
        img = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        ro, rc = f"seaanimals_256/orig/{i:05d}.jpg", f"seaanimals_256/clahe/{i:05d}.jpg"
        save_jpg(img, f"{OUT}/{ro}"); save_jpg(clahe_lab(img), f"{OUT}/{rc}")
        ph, md5 = phash_md5_bytes(open(f"{OUT}/{ro}", "rb").read())   # hash the stored 256-px image, like X2b
        return i, ro, rc, str(ph), md5, hashlib.md5(open(src, "rb").read()).hexdigest()   # str: no float rounding
    except Exception as e:
        print("unreadable:", src, type(e).__name__, e); return i, None, None, None, None, None

for v in ("orig", "clahe"):
    os.makedirs(f"{OUT}/seaanimals_256/{v}", exist_ok=True)
with Pool(os.cpu_count()) as pool:
    res = pool.map(work, list(enumerate(df["src"])), chunksize=32)
R = pd.DataFrame(res, columns=["i", "path_orig", "path_clahe", "phash", "md5", "md5_src"]).set_index("i")
df = df.join(R); bad = int(df["path_orig"].isna().sum())
print("unreadable images dropped:", bad); df = df.dropna(subset=["path_orig"]).reset_index(drop=True)
df["phash"] = np.array([int(x) for x in df["phash"]], dtype=np.uint64)    # exact 64-bit values (via str, never float)

# ---------- near-duplicate audit ----------
def min_hamming(q, ref, chunk=200):
    best = np.full(len(q), 65, np.int64)
    for a in range(0, len(q), chunk):
        best[a:a + chunk] = np.bitwise_count(np.bitwise_xor(q[a:a + chunk, None], ref[None, :])).min(1)
    return best

fa = glob.glob(f"{IN}/**/x2b_aqua20_hashes.csv", recursive=True); fr = glob.glob(f"{IN}/**/x2b_ref_hashes.csv", recursive=True)
assert fa and fr, "attach the x2b-overlap-per-collection notebook output"
A = pd.read_csv(fa[0], dtype={"phash": str}); A["phash"] = np.array([int(x) for x in A["phash"]], dtype=np.uint64)
Ref = pd.read_csv(fr[0], dtype={"phash": str}); Ref["phash"] = np.array([int(x) for x in Ref["phash"]], dtype=np.uint64)
q = df["phash"].values
df["d_aqua20_trainval"] = min_hamming(q, A.loc[A["subset"].isin(["train", "val"]), "phash"].values)
df["d_aqua20_test"] = min_hamming(q, A.loc[A["subset"] == "test", "phash"].values)
df["md5_in_aqua20"] = df["md5"].isin(set(A["md5"]))
for c, g in Ref.groupby("collection"):
    df["d_" + re.sub(r"[^A-Za-z0-9]+", "_", c.split(" (")[0]).strip("_")] = min_hamming(q, g["phash"].values)
df["test_leak"] = (df["d_aqua20_trainval"] <= THR) | df["md5_in_aqua20"]

# within-set near-duplicate groups (union-find over exact-MD5 and pHash <= THR pairs)
parent = np.arange(len(df))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
pairs = 0
for a in range(0, len(q), 300):
    d = np.bitwise_count(np.bitwise_xor(q[a:a + 300, None], q[None, :]))
    for i, j in zip(*np.nonzero(d <= THR)):
        i += a
        if i < j:
            ri, rj = find(i), find(j)
            if ri != rj: parent[ri] = rj; pairs += 1
for _, idx in df.groupby("md5_src").indices.items():      # byte-identical source files
    for j in idx[1:]:
        ri, rj = find(idx[0]), find(j)
        if ri != rj: parent[ri] = rj
df["group"] = pd.factorize(np.array([find(i) for i in range(len(df))]))[0]
df["subset"] = "test"

# ---------- report ----------
clean = ~df["test_leak"]
print(f"\nimages {len(df)} | near-duplicates of AQUA20 train/val (pHash<={THR} or same MD5): {int(df['test_leak'].sum())} "
      f"({df['test_leak'].mean():.1%}) -> clean external set {int(clean.sum())}")
print(f"near-duplicates of AQUA20 TEST images: {int((df['d_aqua20_test'] <= THR).sum())}")
print(f"groups {df['group'].nunique()} | images in groups of size > 1: {int(df.groupby('group')['group'].transform('size').gt(1).sum())}")
dcols = [c for c in df.columns if c.startswith("d_") and not c.startswith("d_aqua20")]
print("\nshare of CLEAN images with a near-duplicate in each enhancer training collection:")
print(df.loc[clean, dcols].le(THR).mean().round(4).to_string())
print("\nclean images per class:"); print(df.loc[clean].groupby(["sa_class", "class"]).size().to_string())

# montage of the closest AQUA20 matches (visual check of the threshold)
def montage(idx, fname, n=12, s=128):
    tiles = []
    for i in list(idx)[:n]:
        a = cv2.resize(cv2.imread(f"{OUT}/{df.at[i, 'path_orig']}"), (s, s))
        dist = int(df.at[i, "d_aqua20_trainval"]); cv2.putText(a, f"d={dist}", (4, 16), 0, 0.5, (0, 255, 255), 1)
        tiles.append(a)
    if tiles:
        while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(f"{OUT}/{fname}", np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))
montage(df.index[(df["d_aqua20_trainval"] > 0) & (df["d_aqua20_trainval"] <= THR)], "seaanimals_dups_vs_aqua20.jpg")

df.assign(phash=[str(int(x)) for x in df["phash"]]).drop(columns=["src"]).assign(src_file=df["src"].map(lambda p: os.path.relpath(p, ROOT))) \
  .to_csv(f"{OUT}/seaanimals_data.csv", index=False)
with zipfile.ZipFile(f"{OUT}/mlle_inputs_seaanimals.zip", "w", zipfile.ZIP_STORED) as z:
    for p in df["path_orig"]:
        z.write(f"{OUT}/{p}", "mlle_inputs/" + p)
print("\nSA_PREP_DONE", len(df), "images |", int(clean.sum()), "clean | csv + zip written")
