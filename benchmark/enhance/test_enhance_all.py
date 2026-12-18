# test_enhance_all.py - local tests for enhance_all.py (run before any Kaggle use).
# 1) Semi-UIR and CCL-Net: enhance_all output (saved like the official scripts, PIL JPEG default quality 75) must be
#    pixel-identical to the output of the authors' own, unmodified test scripts on the same images.
# 2) zip input layout, folder input, --part/--nparts split covers every image exactly once, resume skips, error capture
#    (corrupt + grayscale input), --zip_result.  3) U-shape: pipeline mechanics with random weights.
import os, sys, subprocess, zipfile, shutil, glob, numpy as np, cv2
from PIL import Image
PY = sys.executable; E = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'enhance_all.py')
T = '/tmp/te'; shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name, flush=True)
def run(*args):
    r = subprocess.run([PY, E, *args], capture_output=True, text=True)
    last = [l for l in r.stdout.splitlines() if l.startswith('ENHANCE_RESULT')]
    if r.returncode: print(r.stdout[-1500:], r.stderr[-1500:])
    return r.returncode, (last[-1] if last else ''), r.stdout

# fake mlle_inputs zip with the 3 bench images (same names as the official-run folders) + 1 grayscale + 1 corrupt
zp = f'{T}/mlle_inputs_test.zip'
with zipfile.ZipFile(zp, 'w') as z:
    for f in sorted(os.listdir('/tmp/bench256')):
        z.write(f'/tmp/bench256/{f}', f'mlle_inputs/aqua20_256/orig/{f}')
    g = cv2.cvtColor(cv2.imread('/tmp/bench256/u1.jpg'), cv2.COLOR_BGR2GRAY)
    z.writestr('mlle_inputs/f4k_256/orig/gray.jpg', cv2.imencode('.jpg', g)[1].tobytes())
    z.writestr('mlle_inputs/f4k_256/orig/corrupt.jpg', b'not a jpeg')

def same_as_official(enh, off_dir):
    diffs = []
    for f in sorted(os.listdir(off_dir)):
        a = np.asarray(Image.open(f'{T}/{enh}/{enh}_outputs/aqua20_256/orig/{f}').convert('RGB')).astype(int)
        b = np.asarray(Image.open(f'{off_dir}/{f}').convert('RGB')).astype(int)
        diffs.append(np.abs(a - b).max())
    print(f'   {enh}: max abs pixel difference vs official per image = {diffs}')
    return all(d == 0 for d in diffs)

# --- 1) Semi-UIR vs official test.py output (/tmp/semi_work/Semi-UIR/result/benchmarkA) ---
rc, last, _ = run('--enhancer', 'semiuir', '--repo', '/tmp/semi_work/Semi-UIR', '--inputs', zp, '--out', f'{T}/semiuir', '--quality', '75')
print('  ', last)
check('semiuir runs, 4 written, 1 error (corrupt)', rc == 0 and 'written 4 ' in last and 'errors 1 ' in last)
check('semiuir identical to official test.py', same_as_official('semiuir', '/tmp/semi_work/Semi-UIR/result/benchmarkA'))
check('semiuir grayscale input -> RGB 256x256 output', np.asarray(Image.open(f'{T}/semiuir/semiuir_outputs/f4k_256/orig/gray.jpg')).shape == (256, 256, 3))

# --- 1b) CCL-Net vs official test.py output (/tmp/ccl_off_out) ---
rc, last, _ = run('--enhancer', 'cclnet', '--repo', '/tmp/cclnet_full', '--inputs', zp, '--out', f'{T}/cclnet', '--quality', '75')
print('  ', last)
check('cclnet runs, 4 written, 1 error (corrupt)', rc == 0 and 'written 4 ' in last and 'errors 1 ' in last)
check('cclnet identical to official test.py', same_as_official('cclnet', '/tmp/ccl_off_out'))

# --- 2) split / resume / folder input / zip ---
outs = []
for p in range(2):
    rc, last, _ = run('--enhancer', 'cclnet', '--repo', '/tmp/cclnet_full', '--inputs', zp, '--out', f'{T}/split', '--part', str(p), '--nparts', '2', '--zip_result')
    outs.append(last)
names = set()
for p in range(2):
    names |= {n for n in zipfile.ZipFile(f'{T}/split/cclnet_outputs_part{p}.zip').namelist()}
check('2 parts together cover all 4 valid images exactly once', len(names) == 4 and sum(len(zipfile.ZipFile(f'{T}/split/cclnet_outputs_part{p}.zip').namelist()) for p in range(2)) == 4)
check('zip paths keep dataset/variant layout', all(n.startswith('cclnet_outputs/') and ('/aqua20_256/orig/' in n or '/f4k_256/orig/' in n) for n in names))
rc, last, _ = run('--enhancer', 'cclnet', '--repo', '/tmp/cclnet_full', '--inputs', zp, '--out', f'{T}/cclnet', '--quality', '75')
check('resume: second run skips the 4 existing outputs', 'written 0 ' in last and 'skipped 4 ' in last)
os.makedirs(f'{T}/folder/aqua20_256/orig', exist_ok=True)
for f in os.listdir('/tmp/bench256'): shutil.copy(f'/tmp/bench256/{f}', f'{T}/folder/aqua20_256/orig/{f}')
rc, last, _ = run('--enhancer', 'cclnet', '--repo', '/tmp/cclnet_full', '--inputs', f'{T}/folder/aqua20_256', '--out', f'{T}/fold')
check('folder input works and keeps relative layout', rc == 0 and len(glob.glob(f'{T}/fold/cclnet_outputs/aqua20_256/orig/*.jpg')) == 3)

# --- 3) U-shape mechanics (random weights; real checkpoint is on Google Drive, not reachable here) ---
rc, last, out = run('--enhancer', 'ushape', '--repo', '/tmp/ushape_repo', '--inputs', zp, '--out', f'{T}/ushape', '--limit', '2')
check('ushape pipeline runs (random weights), 256x256x3 uint8 outputs', rc == 0 and 'written 2 ' in last and
      all(np.asarray(Image.open(p)).shape == (256, 256, 3) for p in glob.glob(f'{T}/ushape/ushape_outputs/**/*.jpg', recursive=True)))

# --- 4) SS-UIE (CPU, pure-PyTorch reference scan): identical to the official test.ipynb procedure with the same
#        random weights (ssuie_official_ref.py writes ck.pth + official outputs to /tmp/ssu_eq/off) ---
subprocess.run([PY, os.path.join(os.path.dirname(E), 'ssuie_official_ref.py')], capture_output=True)
shutil.rmtree('/tmp/ssu_eq/ours', ignore_errors=True)
rc, last, out = run('--enhancer', 'ssuie', '--repo', '/tmp/ssuie_repo', '--inputs', '/tmp/ssu_eq/in', '--out', '/tmp/ssu_eq/ours',
                    '--ckpt', '/tmp/ssu_eq/ck.pth', '--quality', '75')
same = [open(f'/tmp/ssu_eq/ours/ssuie_outputs/in/{f}', 'rb').read() == open(f'/tmp/ssu_eq/off/{f}', 'rb').read() for f in sorted(os.listdir('/tmp/ssu_eq/off'))]
check('ssuie (ref scan) byte-identical to official test.ipynb procedure', rc == 0 and len(same) == 2 and all(same))
rc, last, out = run('--enhancer', 'ssuie', '--repo', '/tmp/ssuie_repo', '--inputs', '/tmp/ssu_eq/in', '--out', '/tmp/ssu_eq/rk', '--require_kernel')
check('ssuie --require_kernel stops on CPU (no silent slow fallback)', rc != 0)
print('ALL_TESTS_PASSED' if ok else 'SOME_TESTS_FAILED')
