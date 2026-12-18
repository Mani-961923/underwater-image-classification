# Check torchvision.ops.deform_conv2d semantics used to replace mmcv.ops.modulated_deform_conv2d (DCNv2).
# mmcv layout: offset channel 2k = dy, 2k+1 = dx for kernel point k (row-major); mask in [0,1] per point.
import torch, torchvision
torch.manual_seed(0)
x = torch.randn(1, 4, 12, 12); w = torch.randn(6, 4, 3, 3); b = torch.randn(6)
conv = torch.nn.functional.conv2d(x, w, b, padding=1)
off0 = torch.zeros(1, 18, 12, 12); m1 = torch.ones(1, 9, 12, 12)
y0 = torchvision.ops.deform_conv2d(x, off0, w, b, padding=1, mask=m1)
print('zero offset, mask 1 == conv:', torch.allclose(y0, conv, atol=1e-5))
# shift every sampling point by +1 row (dy=1): equals conv on input shifted up by one row
off_y = off0.clone(); off_y[:, 0::2] = 1.0
xs = torch.zeros_like(x); xs[:, :, :-1] = x[:, :, 1:]
ref_y = torch.nn.functional.conv2d(xs, w, b, padding=1)
inner = lambda a, c: torch.allclose(a[..., 2:-2, 2:-2], c[..., 2:-2, 2:-2], atol=1e-5)  # borders differ by padding only
print('dy in even channels:', inner(torchvision.ops.deform_conv2d(x, off_y, w, b, padding=1, mask=m1), ref_y))
off_x = off0.clone(); off_x[:, 1::2] = 1.0
xs2 = torch.zeros_like(x); xs2[:, :, :, :-1] = x[:, :, :, 1:]
ref_x = torch.nn.functional.conv2d(xs2, w, b, padding=1)
print('dx in odd channels:', inner(torchvision.ops.deform_conv2d(x, off_x, w, b, padding=1, mask=m1), ref_x))
# mask scales each kernel point's contribution: mask 0.5 everywhere == 0.5*conv(no bias) + bias
y_half = torchvision.ops.deform_conv2d(x, off0, w, b, padding=1, mask=0.5 * m1)
print('mask scales contributions:', torch.allclose(y_half, 0.5 * (conv - b[None, :, None, None]) + b[None, :, None, None], atol=1e-5))
# mask point order: zero only kernel point k=0 (top-left) == conv with w[..., 0, 0] zeroed
mk = m1.clone(); mk[:, 0] = 0; w0 = w.clone(); w0[..., 0, 0] = 0
print('mask point 0 = top-left tap:', torch.allclose(torchvision.ops.deform_conv2d(x, off0, w, b, padding=1, mask=mk), torch.nn.functional.conv2d(x, w0, b, padding=1), atol=1e-5))
