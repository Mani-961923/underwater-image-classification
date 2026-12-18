# demo_app.py - Gradio UI of the benchmark demo. Needs the output folder of demo_prep.py (probes + gallery).
import os, glob, time
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")          # Kaggle: Xet downloads can stall; use the classic HTTP download
_t0 = time.time()
def step(msg):
    print(f"[{time.time() - _t0:5.0f}s] {msg}", flush=True)
step("importing gradio ...")
import gradio as gr
from demo_core import Demo

PREP = os.environ.get("DEMO_PREP_DIR") or os.path.dirname(
    (glob.glob("/kaggle/input/**/demo/probes.json", recursive=True) or glob.glob("/kaggle/working/demo/probes.json"))[0])
_W = (glob.glob("/kaggle/input/**/dinov3_vitb16.pth", recursive=True) or [os.environ.get("DEMO_WEIGHTS", "")])[0] or None
step("loading DINOv3 backbone " + ("from the attached weights file" if _W else "(from the local cache)") + " ...")
D = Demo(PREP, pretrained=os.environ.get("TRAIN_NO_PRETRAINED") is None, weights=_W)
print("Loaded probes and gallery from", PREP, "| device", D.dev, "| backbone weights:", D.weights_src)
step("checking the live pipeline on 8 gallery images ...")
_chk = D.gal["items"][:8]
_ok = sum(D.names[D.predict(D.prepare_file(f"{PREP}/gallery/orig/{it['id']}.jpg"), "orig")[2]] == it["versions"]["orig"]["top3"][0][0]
          for it in _chk)
print(f"Live pipeline agrees with the prepared predictions on {_ok}/{len(_chk)} gallery images (expect all)")

INTRO = """# Does underwater image enhancement still help species classification?
**A leak-free, group-aware benchmark** · M. R. Kristipati, A. Kumar · NIT Agartala

We tested six enhancers (CLAHE, MLLE, Semi-UIR, SS-UIE, CCL-Net, U-shape) with six classifiers, from ResNets to the
DINOv3 foundation model, on AQUA20 and Fish4Knowledge, using leak-free test sets and statistics over photo groups and
training seeds. **No enhancer improved in-domain classification for any classifier; the only significant effects were losses.**
This demo uses the frozen DINOv3 ViT-B/16 linear probe from the paper."""

KEY = """### Key results (from the paper)
- **42 primary contrasts, 0 significant gains.** 31 of 42 point estimates are losses.
- **Significant losses:** SS-UIE on ResNet-18 (−5.2 points macro-F1, AQUA20); MLLE on the DINOv3 probe (−5.5, Fish4Knowledge).
- **The frozen foundation model lost with every enhancer** (−0.8 to −2.0 points on AQUA20).
- **Training seeds matter:** including seed variability doubled the uncertainty for the fine-tuned CNNs; gains above
  ~3 points are excluded for every backbone except ResNet-50 and EVA-02-B (up to ~4 points).
- **Protocol matters:** on video-derived Fish4Knowledge, image-level statistics turned 1 significant effect into 7.
- **Leakage:** 7.1% of AQUA20 test images have a near-copy in training; 79.1% of F4K test frames share a video track
  with training frames under a random split.
- **The one gain:** CLAHE +1.7 points when the probe is moved to a different source (Sea Animals web images).
- **Grad-CAM:** for ResNet-50, training on SS-UIE images moved the attention maps no more than retraining with another seed did.
"""

step("building the app and requesting a public gradio.live link ...")
with gr.Blocks(title="Underwater enhancement benchmark demo") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Try your own image"):
        gr.Markdown("Upload an underwater photo. The app makes the raw and CLAHE versions exactly as in the benchmark and "
                    "classifies each with the probe trained on that version. The heat map shows where the model looked.")
        with gr.Row():
            inp = gr.Image(type="numpy", label="Underwater image")
            with gr.Column():
                btn = gr.Button("Classify", variant="primary")
                verdict = gr.Markdown()
        with gr.Row():
            o_raw = gr.Image(label="Raw + Grad-CAM"); o_enh = gr.Image(label="CLAHE + Grad-CAM")
        with gr.Row():
            l_raw = gr.Label(num_top_classes=5, label="Raw: top-5"); l_enh = gr.Label(num_top_classes=5, label="CLAHE: top-5")
        btn.click(lambda im: (None, None, None, None, "Please upload an image.") if im is None else D.analyze(im),
                  inputs=inp, outputs=[o_raw, o_enh, l_raw, l_enh, verdict])
        ex = [[f"{PREP}/gallery/orig/{it['id']}.jpg"] for it in D.gal["items"][:8]]
        gr.Examples(examples=ex, inputs=inp)
    with gr.Tab("All six versions (gallery)"):
        gr.Markdown("Clean-test AQUA20 images (never seen in training) processed by all six versions. The learned "
                    "enhancers need a GPU, so these were prepared in advance with the paper's pipeline.")
        with gr.Row():
            pick = gr.Dropdown(D.gallery_choices(), value=D.gallery_choices()[0], label="Test image")
            cam = gr.Checkbox(value=True, label="Show Grad-CAM")
        gal = gr.Gallery(label="Raw and five enhanced versions", columns=3, height="auto")
        table = gr.Markdown()
        for comp in (pick, cam):
            comp.change(D.gallery_view, inputs=[pick, cam], outputs=[gal, table])
        demo.load(D.gallery_view, inputs=[pick, cam], outputs=[gal, table])
    with gr.Tab("Results"):
        gr.Markdown(KEY)
        gr.Markdown("### Reproduced live in this app\n" + D.summary_md())

if __name__ == "__main__":
    demo.launch(share=os.environ.get("DEMO_NO_SHARE") is None, debug=os.environ.get("DEMO_NO_SHARE") is None)
