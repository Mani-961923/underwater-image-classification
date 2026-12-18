import os
# D32 calibration: coverage of nominal 95% intervals for a zero mean effect with training-seed noise
import sys, numpy as np, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import analysis_d23 as A, analysis_seed as Z
ns = {"A": A, "np": np}; src = open("test_analysis_d23.py").read(); exec(src[src.index("def world"):src.index("def write_world")], ns)
y, g, diff, K = ns["world"](seed=3); predict = ns["predict"]
for S in (5, 3):
  for sd in (0.35, 0.0):
    c = {"group": 0, "2level": 0, "t": 0}; R = 200
    for rep in range(R):
        rr = np.random.default_rng(1000 * S + rep + int(sd * 100))
        sh = rr.normal(0, sd, S)
        Pe = [predict(y, diff, K, sh[s], rr) for s in range(S)]; Pr = [predict(y, diff, K, 0.0, rr) for s in range(S)]
        o = Z.two_level(Z.diff_stat(y, K, Pe, Pr, A.macro_f1), S, g, B=300, seed=rep)
        c["group"] += o["group_only_lo"] <= 0 <= o["group_only_hi"]; c["2level"] += o["ci2_lo"] <= 0 <= o["ci2_hi"]; c["t"] += o["t_lo"] <= 0 <= o["t_hi"]
    print(f"S={S} seed-noise sd={sd}: coverage of 0 over {R} reps:", {k: f"{v/R:.3f}" for k, v in c.items()}, flush=True)
