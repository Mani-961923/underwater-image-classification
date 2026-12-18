# verify_enhanced.py - check the learned-enhancer outputs (Kaggle notebooks enh-<enh>-p<k>) against mlle-inputs-zip.
# For each enhancer: every expected input image has exactly one output (no missing / extra / duplicated across parts),
# every output decodes as 256x256x3, outputs differ from the inputs (mean |orig - enh| > 1 grey level), and a montage.
# Usage (Kaggle CPU; attach mlle-inputs-zip + the enh-* notebooks):  ENHS = ['semiuir', ...]; exec(this file)
# Local test: ROOT = '/tmp/fake_kaggle_input'; WORK = '/tmp/x'; ENHS = [...]; exec(this file)
import os, glob, zipfile, numpy as np, cv2
ROOT = globals().get('ROOT', '/kaggle/input'); W = globals().get('WORK', '/kaggle/working'); os.makedirs(W, exist_ok=True)
ENHS = globals().get('ENHS', ['semiuir', 'cclnet', 'ushape', 'ssuie'])
EXPECT = {'ushape': ('f4k_256',)}                  # D17: U-shape on F4K only
zips = sorted(glob.glob(os.path.join(ROOT, '**', '*.zip'), recursive=True))
inputs = {}                                        # 'aqua20_256/orig/00000.jpg' -> (zip, member)
for zp in [z for z in zips if os.path.basename(z).startswith('mlle_inputs_')]:
    for n in zipfile.ZipFile(zp).namelist():
        if n.lower().endswith('.jpg'):
            inputs[n.split('/', 1)[1] if n.startswith('mlle_inputs/') else n] = (zp, n)
print('inputs:', len(inputs), {d: sum(k.startswith(d) for k in inputs) for d in ('aqua20_256', 'f4k_256')}, flush=True)
assert inputs, 'mlle_inputs zips not found'
_zc = {}
def rd(ref):
    z = _zc.setdefault(ref[0], zipfile.ZipFile(ref[0]))
    return cv2.imdecode(np.frombuffer(z.read(ref[1]), np.uint8), cv2.IMREAD_COLOR)
summary = {}
for enh in ENHS:
    parts = [z for z in zips if os.path.basename(z).startswith(f'{enh}_outputs_part')]
    outs, dup = {}, 0
    for zp in parts:
        for n in zipfile.ZipFile(zp).namelist():
            if n.lower().endswith('.jpg'):
                rel = n.split('/', 1)[1]
                dup += rel in outs
                outs[rel] = (zp, n)
    exp = {k for k in inputs if k.startswith(EXPECT.get(enh, ('aqua20_256', 'f4k_256')))}
    missing, extra = sorted(exp - set(outs)), sorted(set(outs) - exp)
    bad, diffs = 0, []
    for i, k in enumerate(sorted(outs)):
        b = rd(outs[k])
        if b is None or b.shape != (256, 256, 3):
            bad += 1; continue
        if i % 20 == 0 and k in inputs:            # pixel-difference sanity on a 5% sample
            diffs.append(np.abs(rd(inputs[k]).astype(np.float32) - b.astype(np.float32)).mean())
    ok = bool(parts) and not missing and not extra and dup == 0 and bad == 0 and diffs and min(diffs) > 1
    summary[enh] = 'OK' if ok else 'PROBLEM'
    print(f'{enh}: parts {len(parts)} | expected {len(exp)} outputs {len(outs)} missing {len(missing)} extra {len(extra)} '
          f'duplicates {dup} | undecodable/wrong-shape {bad} of {len(outs)} | mean |orig-enh| (5% sample) '
          f'{np.mean(diffs) if diffs else float("nan"):.1f} (min {min(diffs) if diffs else float("nan"):.1f}) -> {summary[enh]}',
          missing[:3], extra[:3], flush=True)
    keys = sorted(outs)
    if keys:
        pick = [keys[j] for j in np.linspace(0, len(keys) - 1, 4).astype(int)]
        cv2.imwrite(os.path.join(W, f'check_{enh}.jpg'), np.hstack([np.vstack([rd(inputs[k]), rd(outs[k])]) for k in pick if k in inputs]))
print('ENHANCED_CHECK', summary, flush=True)
