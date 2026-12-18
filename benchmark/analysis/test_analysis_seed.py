import os
import sys, os, json, shutil, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_d23 as A, analysis_seed as Z, analysis_seed_run as R
from scipy import stats as st
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_analysis_d23.py")).read(); ns = {"A": A, "np": np, "pd": pd, "os": os, "json": json, "shutil": shutil}
exec(src[src.index("def world"):src.index("# 3. full")], ns)
world, predict = ns["world"], ns["predict"]

y, g, diff, K = world(seed=3); r = np.random.default_rng(9); N = len(y)
# 1. zero seed variance (identical copies): group-only part equals analysis_d23.effect's bootstrap CI exactly
pe = predict(y, diff, K, -0.2, r); pr = predict(y, diff, K, 0.0, r)
Pe, Pr = [pe] * 3, [pr] * 3
o = Z.two_level(Z.diff_stat(y, K, Pe, Pr, A.macro_f1), 3, g, B=500, seed=0)
obs, lo, hi, _ = A.effect(y, g, K, Pe, Pr, 500, 10, 0)
assert abs(o["delta"] - obs) < 1e-12 and abs(o["group_only_lo"] - lo) < 1e-12 and abs(o["group_only_hi"] - hi) < 1e-12
assert abs(o["ci2_lo"] - lo) < 1e-12 and abs(o["ci2_hi"] - hi) < 1e-12 and o["seed_sd"] == 0     # copies: seed draw changes nothing
print("1 ok: identical seeds -> two-level CI == group bootstrap CI", round(lo, 4), round(hi, 4))

# 2. strong seed noise, no true effect: group-only CI too narrow, two-level CI wider and covers 0 more often
cover_g = cover_2 = cover_t = 0; widths = []
for rep in range(40):
    rr = np.random.default_rng(100 + rep)
    shifts = rr.normal(0, 0.35, 5)                       # per-seed random training effect on the enhanced arm, mean 0
    Pe = [predict(y, diff, K, shifts[s], rr) for s in range(5)]; Pr = [predict(y, diff, K, 0.0, rr) for s in range(5)]
    o = Z.two_level(Z.diff_stat(y, K, Pe, Pr, A.macro_f1), 5, g, B=300, seed=rep)
    cover_g += o["group_only_lo"] <= 0 <= o["group_only_hi"]; cover_2 += o["ci2_lo"] <= 0 <= o["ci2_hi"]
    cover_t += o["t_lo"] <= 0 <= o["t_hi"]
    widths.append((o["ci2_hi"] - o["ci2_lo"]) / (o["group_only_hi"] - o["group_only_lo"]))
print(f"2 coverage of true 0 over 40 reps: group-only {cover_g}/40, two-level {cover_2}/40, seed-t {cover_t}/40, median width ratio {np.median(widths):.2f}")
assert cover_2 > cover_g and np.median(widths) > 1.3 and cover_2 >= 30

# 3. t-interval arithmetic
ps = np.array([A.macro_f1(y, Pe[s], K) - A.macro_f1(y, Pr[s], K) for s in range(5)])
h = st.t.ppf(.975, 4) * ps.std(ddof=1) / np.sqrt(5)
assert abs(o["t_lo"] - (ps.mean() - h)) < 1e-12 and abs(o["delta"] - ps.mean()) < 1e-12
print("3 ok: t-interval")

# 4. consistent real effect across seeds stays significant
rr = np.random.default_rng(55)
Pe = [predict(y, diff, K, -0.6, rr) for s in range(5)]; Pr = [predict(y, diff, K, 0.0, rr) for s in range(5)]
o = Z.two_level(Z.diff_stat(y, K, Pe, Pr, A.macro_f1), 5, g, B=1000, seed=1)
print("4 consistent loss:", round(o["delta"], 4), [round(o["ci2_lo"], 4), round(o["ci2_hi"], 4)], o["p_2level"])
assert o["ci2_hi"] < 0 and o["p_2level"] < 0.01

# 5. S=1 reduces to the group bootstrap
o1 = Z.two_level(Z.diff_stat(y, K, [pe], [pr], A.macro_f1), 1, g, B=500, seed=0)
obs1, lo1, hi1, _ = A.effect(y, g, K, [pe], [pr], 500, 10, 0)
assert abs(o1["ci2_lo"] - lo1) < 1e-12 and abs(o1["ci2_hi"] - hi1) < 1e-12 and np.isnan(o1["seed_sd"])
print("5 ok: S=1 == group bootstrap")

# 6. driver on a full synthetic world (30 tests, LP single fit), point estimates equal analysis_d23
root = ns["write_world"]("/tmp/d32/w1", {("convnext", "mlle"): 0.5})
runs = A.load_runs(f"{root}/runs/*", "aqua20")
t, miss = R.primary("aqua20", runs, f"{root}/aqua20_data.csv", B=200)
t0, _, _ = A.analyse("aqua20", runs, f"{root}/aqua20_data.csv", *A.DESIGN["aqua20"], 50, 20)
assert not miss and len(t) == 30 and np.allclose(t.delta.values, t0.delta_mF1.values)
assert (t[t.backbone == "dinov3lp"].n_seeds == 1).all() and (t[t.backbone != "dinov3lp"].n_seeds == 5).all()
assert "p_2level_holm" in t and "p_t_holm" in t
print("6 ok: driver primary, deltas == analysis_d23; planted:", t.set_index(["backbone", "version"]).loc[("convnext", "mlle"), ["delta", "ci2_lo", "ci2_hi", "p_2level_holm"]].round(4).to_dict())

# 7. EIA driver
for v in ("eia", "enhaug"):
    for s in (42, 1, 2, 3, 4):
        d = f"{root}/runs/dinov3_lora_{v}_s{s}"; os.makedirs(d); p = predict(*world(seed=0)[:2][:1], world(seed=0)[2], K, 0.0, rr) if False else None
        yy, gg, dd, _ = world(seed=0); p = predict(yy, dd, K, 0.0, rr)
        np.save(f"{d}/test_logits.npy", np.eye(K)[p]); np.save(f"{d}/test_labels.npy", yy)
        json.dump({"dataset": "aqua20", "model": "dinov3_lora", "variant": v, "seed": s, "recipe": "improved", "loss": "ce", "sampler": "none"}, open(f"{d}/metrics.json", "w"))
runs = A.load_runs(f"{root}/runs/*", "aqua20")
te, me = R.eia(runs, f"{root}/aqua20_data.csv", B=200)
assert not me and len(te) == 2 and (te.n_seeds == 5).all(); print("7 ok: EIA driver", te[["contrast", "delta", "ci2_lo", "ci2_hi"]].round(4).values.tolist())

# 8. jitter driver on the D28 fixture (planted benefit only without jitter for resnet50/clahe)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_analysis_jitter.py")).read().split("runs = J.load_all")[0])
import analysis_jitter as J
jr = J.load_all("/tmp/d28/runs/*")
tj, mj = R.jitter(jr, "/tmp/d28/aqua20_data.csv", B=300)
tj0, _ = J.analyse_jitter(jr, "/tmp/d28/aqua20_data.csv", B=50)
assert not mj and len(tj) == 10 and np.allclose(tj.delta.values, tj0.interaction.values)
top = tj.set_index(["backbone", "version"]).loc[("resnet50", "clahe")]
print("8 ok: jitter driver, interactions == analysis_jitter; planted:", round(top.delta, 4), round(top.ci2_lo, 4), round(top.ci2_hi, 4))
assert top.ci2_lo > 0
print("ALL D32 SEED-ANALYSIS TESTS PASSED")
