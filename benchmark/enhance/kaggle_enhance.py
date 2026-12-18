# kaggle_enhance.py - Kaggle wrapper around enhance_all.py (CPU session, no GPU quota; SS-UIE needs a GPU session).
# Set before exec:  ENH = 'semiuir' | 'cclnet' | 'ushape' | 'ssuie' (ssuie: GPU session);  PART, NPARTS (int);  optional LIMIT (int, tests only).
# Inputs: notebook output "mlle-inputs-zip" (mlle_inputs_aqua20.zip, mlle_inputs_f4k.zip). U-shape: F4K only (D17).
# Writes /kaggle/working/<ENH>_outputs_part<PART>.zip (+ the loose files are deleted to keep the output small).
import os, sys, glob, subprocess, shutil, zipfile
W = globals().get('WORK', '/kaggle/working'); IN = globals().get('INPUT_ROOT', '/kaggle/input')
ENH = globals()['ENH']; PART = int(globals().get('PART', 0)); NPARTS = int(globals().get('NPARTS', 1)); LIMIT = int(globals().get('LIMIT', 0))
REPOS = {'semiuir': 'https://github.com/Huang-ShiRui/Semi-UIR.git',
         'cclnet': 'https://github.com/lewis081/CCL-Net.git',
         'ushape': 'https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement.git',
         'ssuie': 'https://github.com/LintaoPeng/SS-UIE.git'}
repo = os.path.join(W, 'repo_' + ENH)
if not os.path.isdir(repo):
    subprocess.run(['git', 'clone', '-q', REPOS[ENH], repo], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'einops', 'adamp', 'gdown'], check=False)
zips = sorted(glob.glob(os.path.join(IN, '**', 'mlle_inputs_*.zip'), recursive=True))
WANT = globals().get('ZIP_NAMES') or (('mlle_inputs_f4k.zip',) if ENH == 'ushape' else ('mlle_inputs_aqua20.zip', 'mlle_inputs_f4k.zip'))
zips = [z for z in zips if os.path.basename(z) in WANT]       # ZIP_NAMES e.g. ('mlle_inputs_seaanimals.zip',) for D25
assert zips, 'mlle_inputs zips not found - attach the mlle-inputs-zip notebook output'
print('inputs:', zips, flush=True)
args = [sys.executable, os.path.join(W, 'enhance_all.py'), '--enhancer', ENH, '--repo', repo, '--inputs', *zips,
        '--out', W, '--part', str(PART), '--nparts', str(NPARTS), '--zip_result']
if LIMIT:
    args += ['--limit', str(LIMIT)]
if ENH == 'ushape':
    ck = os.path.join(W, 'ushape_ckpt')
    if not glob.glob(os.path.join(ck, '**', 'generator_795.pth'), recursive=True):
        os.makedirs(ck, exist_ok=True)
        subprocess.run(['gdown', '19a_kDJTT5S96kzwQntEMhSxAPYw4xY2P', '-O', os.path.join(ck, 'dl.zip')], check=True)
        zipfile.ZipFile(os.path.join(ck, 'dl.zip')).extractall(ck)
    args += ['--ckpt', glob.glob(os.path.join(ck, '**', 'generator_795.pth'), recursive=True)[0]]
if ENH == 'ssuie':
    import torch
    assert torch.cuda.is_available(), 'SS-UIE needs a GPU session'
    if subprocess.run([sys.executable, '-c', 'import torch, selective_scan_cuda'], capture_output=True).returncode:
        URL = 'https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/'
        py = f'cp{sys.version_info.major}{sys.version_info.minor}'
        v = torch.__version__.split('+')[0].split('.'); cu = torch.version.cuda.split('.')[0]
        abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
        whl = f'mamba_ssm-2.3.2.post1+cu{cu}torch{v[0]}.{v[1]}cxx11abi{abi}-{py}-{py}-linux_x86_64.whl'
        print('trying prebuilt', whl, flush=True)
        r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', URL + whl])
        if r.returncode:  # no wheel for this torch (prebuilt wheels: torch 2.6-2.10) -> torch 2.10.0 (PyPI, CUDA 12.8)
            print('no prebuilt wheel for torch', torch.__version__, '-> installing torch 2.10.0 + torchvision 0.25.0', flush=True)
            r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch==2.10.0', 'torchvision==0.25.0'])
            assert r.returncode == 0, 'torch 2.10.0 install failed'
            whl = f'mamba_ssm-2.3.2.post1+cu12torch2.10cxx11abiTRUE-{py}-{py}-linux_x86_64.whl'
            r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', URL + whl])
            assert r.returncode == 0, 'no prebuilt mamba_ssm wheel for torch 2.10 / ' + py
        chk = subprocess.run([sys.executable, '-c', 'import torch, selective_scan_cuda; print(torch.__version__, torch.version.cuda)'],
                             capture_output=True, text=True)
        print('kernel import check:', chk.stdout.strip(), chk.stderr.strip()[-300:], flush=True)
        assert chk.returncode == 0, 'selective_scan_cuda does not import'
    ck = os.path.join(W, 'ssuie_ckpt'); f = os.path.join(ck, 'SS_UIE.pth')
    if not os.path.exists(f):
        os.makedirs(ck, exist_ok=True)
        subprocess.run(['gdown', '1YxyagMCbApON8dRdiQTaQG65g3tnZkPt', '-O', f], check=True)   # README checkpoint
    args += ['--ckpt', f, '--device', 'cuda', '--require_kernel']
r = subprocess.run(args)
assert r.returncode == 0, 'enhance_all.py failed'
shutil.rmtree(os.path.join(W, f'{ENH}_outputs'), ignore_errors=True)
for d in (repo, os.path.join(W, 'ushape_ckpt'), os.path.join(W, 'ssuie_ckpt')):
    shutil.rmtree(d, ignore_errors=True)
zp = os.path.join(W, f'{ENH}_outputs_part{PART}.zip')
print('KAGGLE_ENHANCE_DONE', ENH, PART, NPARTS, 'zip entries', len(zipfile.ZipFile(zp).namelist()), round(os.path.getsize(zp) / 1e6, 1), 'MB')
