# fig_enhancers.py - qualitative figure: 4 AQUA20 clean-test images x 6 versions (raw + 5 enhancers), the exact
# 256-px images the classifiers were trained/tested on. Images are drawn at random (numpy seed 0) from four different
# classes of the clean test set - not hand-picked. Output: /kaggle/working/Fig_enhancers.png (300 dpi) + .pdf + list.
import os, glob, zipfile, io, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
IN = globals().get("INPUT_ROOT", "/kaggle/input"); W = globals().get("WORK", "/kaggle/working")
VERS = [("orig", "Raw"), ("clahe", "CLAHE"), ("mlle", "MLLE"), ("semiuir", "Semi-UIR"), ("ssuie", "SS-UIE"), ("cclnet", "CCL-Net")]
c = sorted(glob.glob(f"{IN}/**/aqua20_data.csv", recursive=True)); assert c, "aqua20_data.csv not found"
base = os.path.dirname(c[0]); df = pd.read_csv(c[0])
te = df[(df["subset"] == "test") & (~df["test_leak"].astype(str).str.lower().isin(["true", "1"]))].reset_index(drop=True)
rng = np.random.default_rng(0)
classes = rng.choice(sorted(te["class"].unique()), 4, replace=False)
pick = [te[te["class"] == k].iloc[int(rng.integers(0, (te["class"] == k).sum()))] for k in classes]

def loader(v):
    """returns f(path_orig) -> PIL image for version v (zips of notebook outputs, or unpacked dataset folders)."""
    if v in ("orig", "clahe"):
        return lambda r: Image.open(os.path.join(base, r[f"path_{v}"])).convert("RGB")
    pat = f"{v}_outputs_aqua20.zip" if v == "mlle" else f"{v}_outputs_part*.zip"
    zps = sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))
    if zps:
        idx = {}
        for zp in zps:
            z = zipfile.ZipFile(zp)
            for m in z.namelist():
                if "aqua20_256/" in m and m.lower().endswith(".jpg"): idx[m[m.index("aqua20_256/"):]] = (z, m)
        def f(r):
            z, m = idx[r["path_orig"]]; return Image.open(io.BytesIO(z.read(m))).convert("RGB")
        return f
    dirs = [d for d in glob.glob(f"{IN}/**/aqua20_256", recursive=True) if os.path.isdir(d) and f"{v}_outputs" in d]
    assert dirs, f"{v} outputs not found"
    def f(r):
        rel = r["path_orig"][len("aqua20_256/"):]
        for d in dirs:
            p = os.path.join(d, rel)
            if os.path.exists(p): return Image.open(p).convert("RGB")
        raise FileNotFoundError(rel)
    return f

L = {v: loader(v) for v, _ in VERS}
fig, ax = plt.subplots(4, 6, figsize=(7.0, 4.9), dpi=300)
for i, r in enumerate(pick):
    for j, (v, name) in enumerate(VERS):
        im = L[v](r); assert im.size == (256, 256), (v, im.size)
        a = ax[i, j]; a.imshow(np.asarray(im)); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if i == 0: a.set_title(name, fontsize=8)
        if j == 0: a.set_ylabel(str(r["class"]), fontsize=8)
plt.subplots_adjust(left=0.05, right=0.995, top=0.95, bottom=0.005, wspace=0.03, hspace=0.03)
fig.savefig(f"{W}/Fig_enhancers.png", dpi=300); fig.savefig(f"{W}/Fig_enhancers.pdf")
pd.DataFrame([{"class": r["class"], "path_orig": r["path_orig"]} for r in pick]).to_csv(f"{W}/Fig_enhancers_images.csv", index=False)
print("FIG_DONE", [str(k) for k in classes], [r["path_orig"] for r in pick], os.path.getsize(f"{W}/Fig_enhancers.png"))
