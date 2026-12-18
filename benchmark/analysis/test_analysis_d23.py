import sys, os, json, shutil, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import analysis_d23 as A
from sklearn.metrics import f1_score
rng = np.random.default_rng(1)
# 1. macro_f1 vs sklearn
for _ in range(200):
    K = 20; y = rng.integers(0, K, 300); p = np.where(rng.random(300) < .6, y, rng.integers(0, K, 300))
    assert abs(A.macro_f1(y, p, K) - f1_score(y, p, average="macro")) < 1e-12
# 2. holm vs statsmodels
def holm_ref(p):   # textbook definition: adj_(i) = max_{j<=i} min(1, (m-j+1) p_(j))
    m = len(p); o = np.argsort(p); a = np.minimum(1, (m - np.arange(m)) * p[o]); a = np.maximum.accumulate(a); out = np.empty(m); out[o] = a; return out
for _ in range(200):
    p = rng.random(30) ** 3; assert np.allclose(A.holm(p), holm_ref(p))
assert np.allclose(A.holm(np.array([.01,.04,.03,.005])), [.03,.06,.06,.02])   # hand-computed
print("macro_f1 matches sklearn; holm matches textbook + hand example")

# synthetic world: groups share a latent difficulty, so images in a group are correlated
def world(N=1612, G=520, K=20, seed=0):
    r = np.random.default_rng(seed); g = np.sort(r.integers(0, G, N)); y = r.integers(0, K, N)
    y[:K * 3] = np.repeat(np.arange(K), 3)
    diff = r.normal(0, 1.2, G)[g]
    return y, g, diff, K
def predict(y, diff, K, shift, r):
    pc = 1 / (1 + np.exp(-(0.8 + shift - diff + r.normal(0, .5, len(y)))))
    return np.where(r.random(len(y)) < pc, y, r.integers(0, K, len(y)))
def write_world(root, effects, seeds=(42, 1, 2, 3, 4), seed=0):
    shutil.rmtree(root, ignore_errors=True); os.makedirs(root)
    y, g, diff, K = world(seed=seed); N = len(y); r = np.random.default_rng(seed + 100)
    leak = r.random(N) < .05
    pd.DataFrame({"label": np.r_[y, r.integers(0, K, 50)], "subset": ["test"] * N + ["train"] * 50,
                  "group": np.r_[g, np.arange(50) + 10**6], "test_leak": np.r_[leak, np.zeros(50, bool)]}).to_csv(f"{root}/aqua20_data.csv", index=False)
    cond, vers = A.DESIGN["aqua20"]
    for b in cond:
        for v in ["orig"] + vers:
            for s in ((0,) if b == "dinov3lp" else seeds):
                d = f"{root}/runs/{b}_{v}_s{s}"; os.makedirs(d)
                p = predict(y, diff, K, effects.get((b, v), 0.0), r)
                lg = np.eye(K)[p] + r.normal(0, .01, (N, K))
                np.save(f"{d}/test_logits.npy", lg); np.save(f"{d}/test_labels.npy", y)
                json.dump({"dataset": "aqua20", "model": b, "variant": v, "seed": s, "recipe": "lp" if b == "dinov3lp" else "improved",
                           "loss": "ce", "sampler": "none", "smoke": False}, open(f"{d}/metrics.json", "w"))
    return root
# 3. full 30-test family with one real effect
root = write_world("/tmp/d23/w1", {("convnext", "mlle"): 0.5, ("resnet18", "clahe"): -0.35})
runs = A.load_runs(f"{root}/runs/*", "aqua20"); print("runs loaded", len(runs))
t, miss, info = A.analyse("aqua20", runs, f"{root}/aqua20_data.csv", *A.DESIGN["aqua20"], B_boot=500, B_perm=1000)
print(info, "missing", miss)
print(t.round(4).to_string())
assert len(t) == 30 and not miss
sig = set(map(tuple, t[t.sig_primary][["backbone", "version"]].values)); print("significant:", sig)
assert ("convnext", "mlle") in sig and ("resnet18", "clahe") in sig
assert (t.loc[(t.backbone == "convnext") & (t.version == "mlle"), "delta_mF1"] > 0).all()
assert (t.loc[(t.backbone == "resnet18") & (t.version == "clahe"), "delta_mF1"] < 0).all()
assert (t.ci95_lo <= t.delta_mF1).all() and (t.delta_mF1 <= t.ci95_hi).all()
assert (t.p_holm_primary >= t.p_holm_per_backbone - 1e-12).all()
assert (t[t.backbone == "dinov3lp"].n_seeds == 1).all() and (t[t.backbone != "dinov3lp"].n_seeds == 5).all()
# 4. failure modes
d = f"{root}/runs/eva02_mlle_s42"; shutil.copytree(d, d + "_dup")
try: A.load_runs(f"{root}/runs/*", "aqua20"); raise SystemExit("dup not caught")
except AssertionError as e: print("duplicate caught:", str(e)[:60])
shutil.rmtree(d + "_dup")
np.save(f"{d}/test_labels.npy", np.load(f"{d}/test_labels.npy")[::-1].copy())
try: A.analyse("aqua20", A.load_runs(f"{root}/runs/*", "aqua20"), f"{root}/aqua20_data.csv", ["eva02"], ["mlle"], 50, 50); raise SystemExit("order not caught")
except AssertionError as e: print("order mismatch caught:", str(e)[:50])
shutil.rmtree(f"{root}/runs/eva02_ssuie_s42")
t2, miss2, _ = A.analyse("aqua20", A.load_runs(f"{root}/runs/*", "aqua20"), f"{root}/aqua20_data.csv", ["eva02"], ["ssuie", "cclnet"], 50, 50)
print("seed dropped ->", t2[["version", "n_seeds"]].values.tolist())
assert t2.set_index("version").n_seeds["ssuie"] == 4
print("ALL FUNCTIONAL TESTS PASSED")
