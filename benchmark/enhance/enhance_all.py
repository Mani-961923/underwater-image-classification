# enhance_all.py - produce enhanced copies of our 256-px images with an official learned enhancer.
# Enhancers: semiuir (Huang et al., CVPR 2023), cclnet (Liu et al., IEEE TMM 2024), ushape (Peng et al., IEEE TIP 2023),
#            ssuie (Peng & Bian, AAAI 2025; GPU with mamba_ssm CUDA kernels, else mamba_ssm's pure-PyTorch reference).
# Each enhancer reproduces its authors' own test pipeline step by step (verified against their test scripts by
# test_enhance_all.py). Output: every image saved as JPEG quality 95 (same as the MLLE arm) under
#   <out_dir>/<enhancer>_outputs/<relative path of the input>,  e.g. semiuir_outputs/aqua20_256/orig/00000.jpg
# Resumable (existing outputs are skipped) and splittable across sessions (--part i --nparts n).
# Usage: python enhance_all.py --enhancer semiuir --repo /path/Semi-UIR --inputs ZIP_OR_DIR [...] --out OUT
#        [--ckpt FILE] [--part 0 --nparts 1] [--limit N] [--device cpu|cuda]
import os, sys, io, time, glob, zipfile, argparse, types, numpy as np, cv2, torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--enhancer', required=True, choices=['semiuir', 'cclnet', 'ushape', 'ssuie'])
ap.add_argument('--repo', required=True)
ap.add_argument('--inputs', nargs='+', required=True, help='zips (mlle_inputs_*.zip) or folders of .jpg')
ap.add_argument('--out', required=True)
ap.add_argument('--ckpt', default=None, help='ushape: generator .pth; ssuie: SS_UIE.pth (Google Drive checkpoints)')
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--device', default='cpu')
ap.add_argument('--quality', type=int, default=95, help='JPEG quality of outputs (95 = MLLE arm)')
ap.add_argument('--zip_result', action='store_true', help='also write <out>/<enhancer>_outputs_partK.zip')
ap.add_argument('--require_kernel', action='store_true', help='ssuie: stop if the mamba_ssm CUDA kernel is unavailable')
a = ap.parse_args()
dev = torch.device(a.device); torch.set_num_threads(os.cpu_count())
R = os.path.abspath(a.repo); sys.path.insert(0, R)

# ---------------- input listing: (relative path, loader) ----------------
items = []
for src in a.inputs:
    if src.endswith('.zip'):
        z = zipfile.ZipFile(src)
        for n in z.namelist():
            if n.lower().endswith('.jpg'):
                rel = n.split('/', 1)[1] if n.startswith('mlle_inputs/') else n
                items.append((rel, ('zip', src, n)))
    else:
        for p in glob.glob(os.path.join(src, '**', '*.jpg'), recursive=True):
            items.append((os.path.relpath(p, os.path.dirname(os.path.abspath(src).rstrip('/'))), ('file', p)))
items.sort(key=lambda t: t[0])
items = items[a.part::a.nparts]
if a.limit:
    items = items[:a.limit]
_zc = {}
def read_bytes(ref):
    if ref[0] == 'file':
        return open(ref[1], 'rb').read()
    return _zc.setdefault(ref[1], zipfile.ZipFile(ref[1])).read(ref[2])

OUTROOT = os.path.join(a.out, f'{a.enhancer}_outputs')
print(f'{a.enhancer}: {len(items)} images in part {a.part}/{a.nparts} -> {OUTROOT}', flush=True)

# ---------------- enhancers: each returns an RGB uint8 array ----------------
if a.enhancer == 'semiuir':
    import torchvision, ast
    def _mdc(inp, offset, mask, weight, bias, stride, padding, dilation, groups, deform_groups):  # mmcv DCNv2 -> torchvision
        return torchvision.ops.deform_conv2d(inp, offset, weight, bias, stride=stride, padding=padding, dilation=dilation, mask=mask)
    _m = types.ModuleType('mmcv'); _o = types.ModuleType('mmcv.ops'); _o.modulated_deform_conv2d = _mdc; _m.ops = _o
    sys.modules.setdefault('mmcv', _m); sys.modules.setdefault('mmcv.ops', _o)
    tree = ast.parse(open(os.path.join(R, 'estimate_illumination.py')).read())
    ns = {}; exec(compile(ast.Module([n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))], []), 'ei', 'exec'), ns)
    luminance_estimation = ns['luminance_estimation']
    cwd = os.getcwd(); os.chdir(R); from model import AIMnet; os.chdir(cwd)
    net = AIMnet()
    ck = torch.load(os.path.join(R, 'pretrained', 'model.pth'), map_location='cpu', weights_only=False)['state_dict']
    net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in ck.items()}, strict=True)
    net.to(dev).eval()
    def enhance(jpg_bytes):
        img = Image.open(io.BytesIO(jpg_bytes))                                  # estimate_illumination.py: PIL open
        la = Image.fromarray(luminance_estimation(img))
        buf = io.BytesIO(); la.save(buf, format='JPEG'); la = Image.open(buf)     # LA map saved as .jpg by PIL defaults
        T = torchvision.transforms.ToTensor()                                     # dataset_all.TestData
        x = T(img.convert('RGB'))[None].to(dev); c = T(la.convert('RGB'))[None].to(dev)
        torch.manual_seed(0)  # AIMnet's sparse attention draws random LSH rotations each forward pass -> fix per image
        with torch.no_grad():
            result, _ = net(x, c)                                                 # test.py
        r = np.transpose(result[0].cpu().numpy(), (1, 2, 0)); r[r > 1] = 1; r[r < 0] = 0
        return (r * 255).astype(np.uint8)

elif a.enhancer == 'cclnet':
    if not torch.cuda.is_available():
        class _Ev:
            def __init__(self, **k): pass
        torch.cuda.Event = _Ev
    cwd = os.getcwd(); os.chdir(R)
    from options.test_options import TestOptions
    from models import create_model
    from util.util import tensor2im
    import datasets.CC_dataset as ccd
    import torchvision.transforms as transforms
    import torch.nn.functional as F
    if not os.path.isdir(os.path.join(R, 'checkpoints')):
        import shutil; shutil.copytree(os.path.join(R, 'pre-trained'), os.path.join(R, 'checkpoints'))
    sys.argv = ['test.py', '--dataroot', '.', '--model', 'HRNet', '--gpu_ids', '0' if a.device == 'cuda' else '-1']
    opt = TestOptions().parse(); opt.num_threads = 0; opt.batch_size = 1; opt.serial_batches = True; opt.no_flip = True
    model = create_model(opt); model.setup(opt); os.chdir(cwd)
    lab_norm = ccd.CCDataset._CCDataset__imreadCvtLabNorm                         # the dataset's own Lab normalisation
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    tmp = os.path.join(a.out, '_ccl_tmp.jpg'); os.makedirs(a.out, exist_ok=True)
    def enhance(jpg_bytes):
        open(tmp, 'wb').write(jpg_bytes)                                          # dataset reads with cv2.imread(path)
        raw = tf(lab_norm(None, tmp))[None]
        h, w = raw.shape[-2:]; ph, pw = (-h) % 8, (-w) % 8                        # pad only if not a multiple of 8
        if ph or pw:
            raw = F.pad(raw, (0, pw, 0, ph), mode='reflect')
        model.set_input({'raw': raw, 'raw_paths': [tmp]}); model.test()
        out = model.pred_hr[..., :h, :w]
        return tensor2im(out)

elif a.enhancer == 'ushape':
    from torchvision.utils import make_grid
    cwd = os.getcwd(); os.chdir(R); from net.Ushape_Trans import Generator; os.chdir(cwd)
    g = Generator()
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location='cpu', weights_only=False)
        g.load_state_dict(sd.get('state_dict', sd) if isinstance(sd, dict) and 'state_dict' in sd else sd, strict=True)
    else:
        print('WARNING: no --ckpt given, random weights (pipeline test only)', flush=True)
    g.to(dev).eval()
    def enhance(jpg_bytes):                                                       # test.ipynb
        x = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
        x = cv2.cvtColor(cv2.resize(x, (256, 256)), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None].to(dev) / 255.0
        with torch.no_grad():
            out = g(x)[3].data
        grid = make_grid(out.cpu(), nrow=5, normalize=True)                       # = save_image(normalize=True)
        return grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()

elif a.enhancer == 'ssuie':
    import torch.nn.functional as F
    from torchvision.utils import make_grid
    SCAN = None
    if dev.type == 'cuda':                                                        # official CUDA kernel (GPU only)
        try:
            import importlib.util
            _spec = importlib.util.find_spec('mamba_ssm')                         # locate without running its __init__
            assert _spec is not None, 'mamba_ssm not installed'
            _pkg = types.ModuleType('mamba_ssm'); _pkg.__path__ = list(_spec.submodule_search_locations)
            _pkg.Mamba = object                                                   # imported but unused by SS-UIE
            sys.modules['mamba_ssm'] = _pkg                                       # (its __init__ pulls Mamba2/3 deps)
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _ssf, selective_scan_ref as _ssr
            _g = torch.Generator(device='cpu').manual_seed(0)                     # kernel vs mamba's own reference
            _d, _n, _L = 8, 16, 512
            _u, _dt = torch.randn(2, _d, _L, generator=_g), torch.rand(2, _d, _L, generator=_g)
            _A, _B, _C = -torch.rand(_d, _n, generator=_g), torch.randn(2, 1, _n, _L, generator=_g), torch.randn(2, 1, _n, _L, generator=_g)
            _D, _z = torch.randn(_d, generator=_g), torch.randn(2, _d, _L, generator=_g)
            _args = [t.to(dev) for t in (_u, _dt, _A, _B, _C, _D, _z)]
            _err = (_ssf(*_args, delta_softplus=True) - _ssr(*_args, delta_softplus=True)).abs().max().item()
            print(f'ssuie kernel check: max |kernel - reference| = {_err:.2e}', flush=True)
            assert _err < 1e-3, 'kernel disagrees with reference'
            SCAN = 'mamba_ssm CUDA kernel'
        except Exception as e:
            print('ssuie: CUDA kernel unavailable ->', type(e).__name__, e, flush=True)
            for k in [k for k in sys.modules if k.startswith('mamba_ssm')]:
                del sys.modules[k]
    if SCAN is None:                                                              # same recurrence, pure PyTorch (slow)
        def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False, return_last_state=False):
            dtype_in = u.dtype; u = u.float(); delta = delta.float()
            if delta_bias is not None:
                delta = delta + delta_bias[..., None].float()
            if delta_softplus:
                delta = F.softplus(delta)
            batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
            B = B.float(); C = C.float()
            if B.dim() == 4:
                B = B.repeat_interleave(dim // B.shape[1], dim=1)
            if C.dim() == 4:
                C = C.repeat_interleave(dim // C.shape[1], dim=1)
            deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
            deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
            x = A.new_zeros((batch, dim, dstate)); ys = []
            for i in range(u.shape[2]):
                x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
                ys.append(torch.einsum('bdn,bdn->bd', x, C[:, :, :, i]))
            y = torch.stack(ys, dim=2)
            out = y if D is None else y + u * D[:, None]
            if z is not None:
                out = out * F.silu(z)
            out = out.to(dtype_in)
            return (out, x) if return_last_state else out
        _m = types.ModuleType('mamba_ssm'); _m.Mamba = object
        _o = types.ModuleType('mamba_ssm.ops'); _s = types.ModuleType('mamba_ssm.ops.selective_scan_interface')
        _s.selective_scan_fn = selective_scan_ref; _s.selective_scan_ref = selective_scan_ref
        for k in [k for k in sys.modules if k.startswith('mamba_ssm')]:
            del sys.modules[k]
        sys.modules.update({'mamba_ssm': _m, 'mamba_ssm.ops': _o, 'mamba_ssm.ops.selective_scan_interface': _s})
        SCAN = 'pure-PyTorch reference scan'
    print('ssuie selective scan:', SCAN, flush=True)
    assert SCAN == 'mamba_ssm CUDA kernel' or not a.require_kernel, 'CUDA kernel required (--require_kernel)'
    cwd = os.getcwd(); os.chdir(R); from net.model import SS_UIE_model; os.chdir(cwd)
    net = SS_UIE_model(in_channels=3, channels=16, num_resblock=4, num_memblock=4)  # exactly as test.ipynb
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location='cpu', weights_only=False)
        sd = sd.get('state_dict', sd)
        net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}, strict=True)
    else:
        print('WARNING: no --ckpt given, random weights (pipeline test only)', flush=True)
    net.to(dev).eval()
    def enhance(jpg_bytes):                                                       # test.ipynb
        x = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
        x = cv2.cvtColor(cv2.resize(x, (256, 256)), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None].to(dev) / 255.0
        with torch.no_grad():
            out = net(x)
        grid = make_grid(out.cpu(), nrow=5, normalize=True)                       # = save_image(normalize=True)
        return grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()

# ---------------- main loop ----------------
done = skipped = 0; errs = []; t0 = time.time()
for i, (rel, ref) in enumerate(items):
    dst = os.path.join(OUTROOT, rel)
    if os.path.exists(dst):
        skipped += 1; continue
    try:
        rgb = enhance(read_bytes(ref))
        assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, rgb.shape
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        Image.fromarray(rgb).save(dst, format='JPEG', quality=a.quality)
        done += 1
    except Exception as e:
        errs.append(f'{rel} | {type(e).__name__}: {e}')
    if (i + 1) % 200 == 0:
        el = time.time() - t0; print(f'  {i+1}/{len(items)} | {el/60:.1f} min | {el/max(done,1):.2f} s/img', flush=True)
n_out = len([1 for rel, _ in items if os.path.exists(os.path.join(OUTROOT, rel))])
print(f'ENHANCE_RESULT {a.enhancer} part {a.part}/{a.nparts}: items {len(items)} written {done} skipped {skipped} '
      f'errors {len(errs)} outputs_present {n_out} | {(time.time()-t0)/60:.1f} min', flush=True)
for e in errs[:10]:
    print('  ERR', e)
if a.zip_result:
    zp = os.path.join(a.out, f'{a.enhancer}_outputs_part{a.part}.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_STORED) as z:
        for rel, _ in items:
            p = os.path.join(OUTROOT, rel)
            if os.path.exists(p):
                z.write(p, f'{a.enhancer}_outputs/{rel}')
    print('zip:', zp, round(os.path.getsize(zp) / 1e6, 1), 'MB')
