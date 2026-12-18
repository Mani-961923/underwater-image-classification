# Does underwater image enhancement still help species classification? A leak-free, group-aware benchmark

Code for the benchmark study (manuscript in preparation). It tests whether underwater image enhancement used as pre-processing improves species classification. Six enhancers are crossed with six backbone conditions, from ResNets to a frozen and a LoRA-adapted DINOv3 model, under a leak-free, group-aware evaluation protocol.

## The six enhancers

| # | Enhancer | Used on |
|---|---|---|
| 1 | CLAHE (on the lightness channel of CIELAB, as in the original project) | AQUA20, F4K |
| 2 | MLLE | AQUA20, F4K |
| 3 | Semi-UIR | AQUA20, F4K |
| 4 | SS-UIE | AQUA20, F4K |
| 5 | CCL-Net | AQUA20, F4K |
| 6 | U-shape Transformer | F4K only |

Each is compared with the raw (unenhanced) images.

![Raw image and five enhanced versions for four AQUA20 test images](images/six_versions.jpg)
*Four clean-test AQUA20 images as the classifiers see them: raw and enhanced by CLAHE, MLLE, Semi-UIR, SS-UIE and CCL-Net (U-shape Transformer was run on F4K only).*

## What is compared

| | |
|---|---|
| **Datasets** | AQUA20 (20 classes), Fish4Knowledge (23 species); Sea Animals web images (external test, 15 shared classes); PlanktonSet (grayscale supplement) |
| **Image versions** | raw, CLAHE, MLLE, Semi-UIR, SS-UIE, CCL-Net; U-shape Transformer on F4K only |
| **Backbones** | ResNet-18, ResNet-50, ConvNeXt-S, EVA-02-B, DINOv3 ViT-B/16 (frozen linear probe and LoRA) |
| **Protocol** | near-duplicate / trajectory groups, clean test sets, 5 seeds (AQUA20) or 3 seeds (F4K), cluster bootstrap CIs, cluster permutation tests, Holm correction |

## Main findings

- None of the 42 primary contrasts (30 on AQUA20, 12 on F4K) was a significant gain. The only significant effects were losses: SS-UIE on ResNet-18 (AQUA20, −5.2 macro-F1 points) and MLLE on the DINOv3 probe (F4K, −5.5 points).
- The frozen DINOv3 probe lost with every enhancer on both datasets.
- Removing colour jitter, using enhanced images as training views, testing only on images the enhancers had not seen, and choosing the best version per image did not reveal a hidden benefit.
- CLAHE gave a small gain (+1.7 points) when the AQUA20 probe was applied to Sea Animals web images.
- On F4K, image-level statistics turned 1 significant contrast into 7; group-aware inference is necessary for video-derived data.
- Including training-seed variability doubled the uncertainty for the fine-tuned CNNs; gains above about 3 points are excluded for every backbone except ResNet-50 and EVA-02-B (up to about 4 points).
- Grad-CAM: for ResNet-50, training on SS-UIE images moved the attention maps no more than retraining with another seed did.

## Figures

![Change in AQUA20 macro-F1 for each enhancer and backbone](images/aqua20_effects.png)
*AQUA20: change in clean-test macro-F1 (points) versus raw images, with 95% cluster-bootstrap confidence intervals. Filled marker = significant after Holm correction (only SS-UIE on ResNet-18, a loss).*

![Number of significant contrasts under four test protocols](images/protocol_effects.png)
*Test protocol matters: on video-derived F4K, image-level statistics (P2, P3) turn 1 significant contrast into 7.*

![Grad-CAM for raw and SS-UIE models](images/gradcam.jpg)
*Grad-CAM for the true class: raw-trained model on the raw image versus SS-UIE-trained model on the SS-UIE image, for ResNet-50, ConvNeXt-S and the DINOv3 probe (✓ correct, ✗ wrong).*

## Layout

| Folder | Contents |
|---|---|
| `enhance/` | Batch enhancement for all methods (`enhance_all.py`, Kaggle wrapper), MLLE Python port used for checks, output verification, and the equivalence check for the Semi-UIR deformable-convolution replacement. Tests: `test_enhance_all.py` |
| `audit/` | Overlap audit against enhancer training collections (EUVP, LSUI), within-class degradation scores, Sea Animals and PlanktonSet preparation (de-duplication, grouping, splits) |
| `train/` | Fine-tuning script for all backbones, including LoRA, the EIA-LoRA pilot and the no-colour-jitter ablation (`train.py`); DINOv3 linear probe (`lp_dinov3.py`) |
| `analysis/` | Primary analysis (`analysis_d23.py`), rare-species track, protocol and severity/oracle analyses, EIA pilot, colour-jitter ablation, external test, metric tables. Tests: `test_*.py` |
| `analysis/` (seeds) | Two-level (image group × training seed) bootstrap and permutation analysis (`analysis_seed.py`, driver `analysis_seed_run.py`), seed-variance summary, coverage simulation. Test: `test_analysis_seed.py` |
| `gradcam/` | Grad-CAM for the fine-tuned CNNs and the DINOv3 probe (`gradcam_core.py`), seed-reference maps, attention-shift figure. Test: `test_gradcam.py` |
| `figures/` | Forest plot of the primary AQUA20 effects; example images for all enhancers (`fig_enhancers.py`) |
| `demo/` | Interactive demo (Gradio): upload an image to compare the raw and CLAHE DINOv3 probes with Grad-CAM, plus a gallery of all six versions. `demo_prep.py` refits the probes and builds the gallery; `make_demo_cells.py` builds the Kaggle cells; run the app notebook with *Save Version → Save & Run All*, and the `gradio.live` link appears in the log |

## Macro-F1 definition

Macro-F1 averages per-class F1 over the classes present in the true labels of the evaluated set, also inside every bootstrap or permutation resample. Set `MACRO_LEGACY=1` to reproduce the earlier definition (classes in the labels or the predictions); `analysis/test_d30_macro.py` shows why it was replaced.

## Running the tests

```bash
cd benchmark/analysis
python test_analysis_d23.py && python test_analysis_rare.py && python test_analysis_rq34.py && python test_analysis_jitter.py && python test_d30_macro.py && python test_analysis_seed.py
cd ../gradcam && python test_gradcam.py
cd ../enhance && python test_enhance_all.py
```

The tests use synthetic runs with planted effects and check that the analyses find them and produce no false positives under the null.

## Reproducing the experiments

All experiments ran as Kaggle notebooks (2× NVIDIA T4; Python 3.13, PyTorch 2.11, timm 1.0.30). Images are not redistributed: download AQUA20, Fish4Knowledge, Sea Animals and PlanktonSet from their original publishers. Enhancer checkpoints come from the authors' official releases; MLLE uses the authors' MATLAB release.

## Licence

MIT (see `LICENSE` in the repository root). Third-party enhancers and datasets keep their own licences.
