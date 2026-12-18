# demo_core.py - model logic of the benchmark demo (no UI code, so it can be tested without gradio).
# Live path: any uploaded image -> 256 px (INTER_AREA, as in the benchmark) -> raw and CLAHE (CIELAB L, clip 2.0, 8x8) ->
# the frozen DINOv3 ViT-B/16 with the probe fitted on that SAME version (matched protocol, as in the paper) ->
# top-5 probabilities and a Grad-CAM map for the predicted class.
# Gallery path: clean-test images with all six versions prepared offline by demo_prep.py (learned enhancers need a GPU).
import json, os
import cv2, numpy as np, torch, timm, timm.data
from PIL import Image
from torchvision import transforms as T
import gradcam_core as G


def clahe_lab(rgb, clip=2.0, tile=8):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB); l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def prepare(rgb):
    """uint8 RGB (any size; RGBA or grayscale accepted) -> (raw 256x256, CLAHE 256x256)."""
    rgb = np.asarray(rgb)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, -1)
    img = cv2.resize(np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), (256, 256), interpolation=cv2.INTER_AREA)
    return img, clahe_lab(img)


def overlay(rgb, cam, alpha=0.5):
    """Grad-CAM overlay (inferno colour map, as in the paper's Fig. 10). cam: small 2-D map, any scale."""
    rgb = np.asarray(rgb, dtype=np.uint8); h, w = rgb.shape[:2]
    c = cv2.resize(np.asarray(cam, dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    c = c - c.min(); c = c / c.max() if c.max() > 0 else c
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * c), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * rgb + alpha * heat)


class Demo:
    def __init__(self, prep_dir, pretrained=True, device=None, weights=None):
        self.dir = prep_dir
        self.info = json.load(open(f"{prep_dir}/probes.json"))
        self.gal = json.load(open(f"{prep_dir}/gallery.json"))
        self.names, self.versions, self.labels = self.gal["names"], self.gal["versions"], self.gal["labels"]
        self.cams = dict(np.load(f"{prep_dir}/gallery_cams.npz"))
        pz = np.load(f"{prep_dir}/probes.npz")
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # weights: path to a saved state_dict (no download); otherwise timm downloads the pretrained weights
        self.bb = timm.create_model(self.info["backbone"], pretrained=pretrained and not weights, num_classes=0)
        if weights:
            self.bb.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.weights_src = weights or ("download" if pretrained else "random init")
        self.bb = self.bb.to(self.dev).eval()
        for q in self.bb.parameters():
            q.requires_grad = False
        cfg = timm.data.resolve_model_data_config(self.bb)
        self.tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
        self.heads = {v: G.ProbeHead(self.bb, pz[f"{v}_mu"], pz[f"{v}_sd"], pz[f"{v}_W"], pz[f"{v}_b"]).to(self.dev)
                      for v in ("orig", "clahe")}

    def predict(self, img256, v):
        """Probe of version v on a prepared 256-px image -> (probabilities over all classes, 14x14 Grad-CAM, top index)."""
        x = self.tf(Image.fromarray(img256)).unsqueeze(0).to(self.dev)
        with torch.no_grad():
            p = torch.softmax(self.heads[v](x).float(), 1)[0].cpu().numpy()
        top = int(p.argmax())
        cam, _ = G.cam_vit_probe(self.heads[v], x.clone().requires_grad_(True), torch.tensor([top], device=self.dev))
        return p, cam[0].cpu().numpy(), top

    def prepare_file(self, path):
        return prepare(np.array(Image.open(path).convert("RGB")))[0]

    def topk(self, p, k=5):
        return {self.names[i]: float(p[i]) for i in np.argsort(-p)[:k]}

    def analyze(self, rgb):
        """Upload tab. Returns raw/CLAHE overlays, top-5 dicts and a short verdict (markdown)."""
        raw, enh = prepare(rgb)
        pr, cr, tr = self.predict(raw, "orig"); pc, cc, tc = self.predict(enh, "clahe")
        a, b = self.names[tr], self.names[tc]
        if tr == tc:
            verdict = (f"**Same answer: {a}** (raw {pr[tr]:.0%}, CLAHE {pc[tc]:.0%} confidence). "
                       "Enhancement changed the picture but not the decision, as for most test images in the benchmark.")
        else:
            verdict = (f"**Different answers:** raw says **{a}** ({pr[tr]:.0%}), CLAHE says **{b}** ({pc[tc]:.0%}). "
                       "In the benchmark such changes went both ways and cancelled out: enhancement did not improve "
                       "the classifier on average.")
        if max(pr[tr], pc[tc]) < 0.5:
            verdict += "\n\nLow confidence: this may not be one of the 20 AQUA20 classes."
        return overlay(raw, cr), overlay(enh, cc), self.topk(pr), self.topk(pc), verdict

    def gallery_choices(self):
        return [f"{k + 1:02d}. {it['true']} ({it['id']})" for k, it in enumerate(self.gal["items"])]

    def gallery_view(self, choice, show_cam=True):
        """Gallery tab. choice = one of gallery_choices(). Returns [(image, caption)] for 6 versions and a markdown table."""
        k = int(str(choice).split(".")[0]) - 1; it = self.gal["items"][k]; tiles, rows = [], []
        for v in self.versions:
            img = np.array(Image.open(f"{self.dir}/gallery/{v}/{it['id']}.jpg").convert("RGB").resize((256, 256), Image.BILINEAR))
            if show_cam:
                img = overlay(img, self.cams[f"{v}_{it['id']}"].astype(np.float32))
            r = it["versions"][v]; (n1, p1) = r["top3"][0]
            tiles.append((img, f"{self.labels[v]}: {n1} {p1:.0%} {'✓' if r['correct'] else '✗'}"))
            rows.append(f"| {self.labels[v]} | {'✓' if r['correct'] else '✗'} | "
                        + " · ".join(f"{n} {q:.0%}" for n, q in r["top3"]) + " |")
        md = (f"**True class: {it['true']}** (AQUA20 clean-test image {it['id']}). Each version is classified by the probe "
              "trained on that same version.\n\n| Version | Correct | Top-3 |\n|---|---|---|\n" + "\n".join(rows))
        return tiles, md

    def summary_md(self):
        """Probe accuracy per version on the whole clean test, refitted here (should match the paper)."""
        I = self.info["versions"]; raw = I["orig"]
        rows = [f"| {I[v]['label']} | {I[v]['clean_acc']:.1%} | {I[v]['clean_mF1']:.3f} | "
                + ("--" if v == "orig" else f"{100 * (I[v]['clean_mF1'] - raw['clean_mF1']):+.1f}") + " | "
                + ("--" if v == "orig" else f"{I[v]['fixed_vs_raw']} / {I[v]['broken_vs_raw']}") + " |" for v in self.versions]
        return ("| Version | Accuracy | Macro-F1 | Change vs raw (points) | Images fixed / broken vs raw |\n"
                "|---|---|---|---|---|\n" + "\n".join(rows)
                + f"\n\nFrozen DINOv3 probe, AQUA20 clean test ({I['orig']['n_clean']:,} images).")
