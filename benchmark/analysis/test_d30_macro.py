# D30 regression test: spurious predicted-only classes must not distort macro-F1 effects or their bootstrap CIs.
import os, sys, numpy as np
os.environ["MACRO_LEGACY"] = "0"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_d23 as A
from sklearn.metrics import f1_score
r = np.random.default_rng(1); N = 4000; K = 20; y = r.integers(0, 15, N); g = np.arange(N)
def arm(rate):
    p = np.where(r.random(N) < .75, y, r.integers(0, 15, N)); m = r.random(N) < rate; p[m] = r.integers(15, 20, m.sum()); return p
pr, pe = arm(0.002), arm(0.002)
obs, lo, hi, p = A.effect(y, g, K, [pe], [pr], 1000, 500, 0)
assert abs(obs) < 0.015 and lo < obs < hi and abs((hi - obs) - (obs - lo)) < 0.006, (obs, lo, hi)
assert abs(A.macro_f1(y, pe, K) - f1_score(y, pe, labels=np.unique(y), average="macro", zero_division=0)) < 1e-12
print(f"D30 TEST PASSED: null effect {obs:+.4f} CI [{lo:+.4f}, {hi:+.4f}] p {p:.3f}")
