# MLLE (Zhang et al., IEEE TIP 2022) — Python re-implementation for our benchmark (decision D15 A).
# The official code ships its core (LACC.p, LACE.p) only as protected MATLAB P-code, so this port follows the
# paper's description; structure cross-read from the MIT-licensed third-party port (nomi30701, 2023), with two
# bug fixes: (1) no uint8 overflow in the a/b colour balance, (2) explicit float handling throughout.
# Validated against the only official output (Image/317.jpg -> 317_MLLE.jpg) in mlle_validate.py.
import numpy as np, cv2

def lacc(img):
    """Locally adaptive colour correction. img: float32 BGR in [0, 1]."""
    means = [float(img[..., c].mean()) for c in range(3)]
    order = np.argsort(means)                       # small, medium, large mean channel
    s, m, l = (img[..., c].astype(np.float64).copy() for c in order)
    max_att = (1.0 - s ** 1.2)[..., None]           # maximum attenuation map
    detail = img - cv2.GaussianBlur(img, (7, 7), 0)  # detail layer
    l = (l - l.min()) / max(l.max() - l.min(), 1e-6)  # stretch the best-preserved channel
    lm = l.mean()
    for _ in range(50):                             # minimal-colour-loss transfer: pull weaker channels to its mean
        m = m + (lm - m.mean()) * l
        s = s + (lm - s.mean()) * l
        if abs(lm - m.mean()) + abs(lm - s.mean()) < 1e-2: break
    corr = np.empty_like(img, dtype=np.float64)
    for ch, c in zip((s, m, l), order): corr[..., c] = ch
    return np.clip(detail + max_att * corr + (1 - max_att) * img, 0, 1).astype(np.float32)

def lace(img01, beta=1.5, block=25, step=20, radius=10, eps=0.01):
    """Locally adaptive contrast enhancement on L (integral maps) + a/b colour balance. img01: float BGR [0,1]."""
    lab = cv2.cvtColor((img01 * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float64)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    gvar = L.var(); H, W = L.shape
    S, SQ = cv2.integral2(L)
    out = np.zeros_like(L); wsum = np.zeros_like(L)
    for i in range(0, H, step):
        for j in range(0, W, step):
            i2, j2 = min(i + block, H), min(j + block, W); n = (i2 - i) * (j2 - j)
            mu = (S[i2, j2] - S[i, j2] - S[i2, j] + S[i, j]) / n
            var = (SQ[i2, j2] - SQ[i, j2] - SQ[i2, j] + SQ[i, j]) / n - mu * mu
            a = min(gvar / max(var, 1e-6), beta)
            out[i:i2, j:j2] += mu + a * (L[i:i2, j:j2] - mu); wsum[i:i2, j:j2] += 1
    Lp = np.clip(out / wsum, 0, 255).astype(np.uint8)
    if hasattr(cv2, "ximgproc"):
        Lp = cv2.ximgproc.guidedFilter(L.astype(np.uint8), Lp, radius, eps)
    am, bm = A.mean(), B.mean()
    if am > bm: B = B + B * (am - bm) / (am + bm)
    else:       A = A + A * (bm - am) / (am + bm)
    res = np.dstack([Lp.astype(np.float64), A, B]).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(res, cv2.COLOR_LAB2BGR)

def mlle(bgr_uint8, beta=1.5):
    return lace(lacc(bgr_uint8.astype(np.float32) / 255.0), beta=beta)
