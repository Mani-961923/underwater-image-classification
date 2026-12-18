# ssuie_official_ref.py - test helper: official SS-UIE test.ipynb procedure (save_image) on CPU with fixed random weights.
# Official SS-UIE test.ipynb procedure (CPU, ref scan stub), fixed random weights saved as a checkpoint.
import os, sys, types, numpy as np, cv2, torch, zipfile, importlib.util
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'enhance_all.py')).read()   # reference scan, as in enhance_all.py
_b = _s[_s.index("        def selective_scan_ref"):_s.index("        SCAN = 'pure-PyTorch reference scan'")]
os.makedirs('/tmp/ssu_eq', exist_ok=True)
open('/tmp/ssu_eq/stub.py', 'w').write('import sys, types, torch\nimport torch.nn.functional as F\n' + '\n'.join(l[8:] for l in _b.splitlines()) + '\n')
spec = importlib.util.spec_from_file_location('sm', '/tmp/ssu_eq/stub.py'); sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
R = '/tmp/ssuie_repo'; sys.path.insert(0, R); os.chdir(R)
from net.model import SS_UIE_model
from torchvision.utils import save_image
from torch.autograd import Variable
torch.manual_seed(123)
net = SS_UIE_model(in_channels=3, channels=16, num_resblock=4, num_memblock=4)
for p in net.parameters():
    p.data.add_(torch.randn_like(p) * 0.02)
torch.save({'module.' + k: v for k, v in net.state_dict().items()}, '/tmp/ssu_eq/ck.pth')  # DataParallel-style keys
net.eval()
z = zipfile.ZipFile('/tmp/te/mlle_inputs_test.zip'); os.makedirs('/tmp/ssu_eq/in', exist_ok=True); os.makedirs('/tmp/ssu_eq/off', exist_ok=True)
names = sorted(n for n in z.namelist() if n.endswith('.jpg') and 'aqua20' in n)[:2]
for n in names:
    p = '/tmp/ssu_eq/in/' + os.path.basename(n); open(p, 'wb').write(z.read(n))
    imgx = cv2.imread(p); imgx = cv2.resize(imgx, (256, 256)); imgx = cv2.cvtColor(imgx, cv2.COLOR_BGR2RGB)
    imgx = np.array(imgx).astype('float32'); imgx = torch.from_numpy(imgx).permute(2, 0, 1).unsqueeze(0) / 255.0
    with torch.no_grad():  # official omits no_grad; values identical, needed to fit 7 GB RAM
        out = net(Variable(imgx))
    save_image(out, '/tmp/ssu_eq/off/' + os.path.basename(n), nrow=5, normalize=True)
print('official done', names)
