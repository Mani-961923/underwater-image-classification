# make_fig_gradcam.py - D34-B figure: Grad-CAMs (true class) for the four Fig. 3 images, raw-trained model on the raw image
# vs SS-UIE-trained model on the SS-UIE image (matched effect), for ResNet-50, ConvNeXt-S and the DINOv3 probe.
# Image tiles are cropped from Fig3.jpg (raw = column 1, SS-UIE = column 5; 256-px tiles drawn at 323 px), so the figure
# shows exactly the pixels of Fig. 3. CAMs are min-max scaled per map and bilinearly upsampled; descriptive only.
# Usage: python make_fig_gradcam.py <gradcam_dir> <Fig3.jpg> <out_prefix>
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

D, F3, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
COLS = [(105, 428), (437, 760), (770, 1093), (1102, 1425), (1434, 1757), (1767, 2090)]
ROWS = [(82, 405), (432, 754), (782, 1104), (1131, 1454)]
ORDER = ["07511", "07631", "08009", "07877"]                    # row order of Fig. 3
NAMES = ["fishInGroups", "octopus", "seaUrchin", "seaAnemone"]
f3 = Image.open(F3).convert("RGB")
tile = lambda r, c: np.asarray(f3.crop((COLS[c][0], ROWS[r][0], COLS[c][1], ROWS[r][1])).resize((224, 224), Image.BICUBIC))

def load(fam):
    z = np.load(f"{D}/cam_{fam}_fig.npz", allow_pickle=True)   # own files; ids may be object dtype
    ids = list(z["ids"]); idx = [ids.index(i) for i in ORDER]
    if fam == "dinov3lp":
        return {"raw": z["R_r"][idx], "enh": z["E_e_ssuie"][idx], "ok_raw": z["pred_R_r"][idx] == z["labels"][idx],
                "ok_enh": z["pred_E_e_ssuie"][idx] == z["labels"][idx]}
    return {"raw": z["R_r"][idx], "enh": z["E_e"][idx], "ok_raw": z["pred_R_r"][idx] == z["labels"][idx],
            "ok_enh": z["pred_E_e"][idx] == z["labels"][idx]}

def up(c):
    c = np.asarray(c, float); c = (c - c.min()) / (c.max() - c.min()) if c.max() > c.min() else np.zeros_like(c)
    return np.asarray(Image.fromarray((c * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.0

FAM = [("resnet50", "ResNet-50"), ("convnext", "ConvNeXt-S"), ("dinov3lp", "DINOv3 probe")]
C = {f: load(f) for f, _ in FAM}
fig, ax = plt.subplots(4, 8, figsize=(7.2, 3.85), dpi=300)
heads = ["Raw image", "SS-UIE image", "ResNet-50\nraw", "ResNet-50\nSS-UIE", "ConvNeXt-S\nraw", "ConvNeXt-S\nSS-UIE", "DINOv3 probe\nraw", "DINOv3 probe\nSS-UIE"]
for i in range(4):
    raw, enh = tile(i, 0), tile(i, 4)
    panels = [(raw, None, None), (enh, None, None)]
    for f, _ in FAM:
        panels += [(raw, C[f]["raw"][i], C[f]["ok_raw"][i]), (enh, C[f]["enh"][i], C[f]["ok_enh"][i])]
    for j, (im, cam, ok) in enumerate(panels):
        a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        a.imshow(im)
        if cam is not None and np.ptp(cam) == 0:
            a.text(112, 112, "no positive\nevidence", color="white", fontsize=4.5, ha="center", va="center")
        elif cam is not None:
            a.imshow(up(cam), cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            a.text(6, 20, "✓" if ok else "✗", color="white", fontsize=6, fontweight="bold")
        if i == 0: a.set_title(heads[j], fontsize=5.5)
        if j == 0: a.set_ylabel(NAMES[i], fontsize=5.5)
plt.subplots_adjust(left=0.035, right=0.998, top=0.91, bottom=0.005, wspace=0.03, hspace=0.03)
fig.savefig(f"{OUT}.png", dpi=300); fig.savefig(f"{OUT}.pdf"); print("saved", OUT)
