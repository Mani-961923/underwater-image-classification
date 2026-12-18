import sys, os, json, shutil, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import analysis_jitter as J, analysis_d23 as A
root = "/tmp/d28"; shutil.rmtree(root, ignore_errors=True); os.makedirs(root)
r = np.random.default_rng(5); K = 20; N = 1500; G = 900
g = np.sort(r.integers(0, G, N)); y = r.integers(0, K, N); y[:K * 3] = np.repeat(np.arange(K), 3)
diff = r.normal(0, 1.0, G)[g]; leak = r.random(N) < .05
pd.DataFrame({"label": y, "subset": "test", "group": g, "test_leak": leak}).to_csv(f"{root}/aqua20_data.csv", index=False)
def write(b, v, s, nj, shift):
    d = f"{root}/runs/{b}_{v}_s{s}{'_nojit' if nj else ''}"; os.makedirs(d)
    pc = 1 / (1 + np.exp(-(1.0 + shift - diff + r.normal(0, .6, N))))
    p = np.where(r.random(N) < pc, y, r.integers(0, K, N))
    np.save(f"{d}/test_logits.npy", np.eye(K)[p] + r.normal(0, .01, (N, K))); np.save(f"{d}/test_labels.npy", y)
    json.dump({"dataset": "aqua20", "model": b, "variant": v, "seed": s, "recipe": "improved", "loss": "ce", "sampler": "none",
               "smoke": False, "no_jitter": nj}, open(f"{d}/metrics.json", "w"))
for b in J.BACKBONES:
    for v in ["orig"] + J.ENH:
        for s in [42, 1, 2, 3, 4]:
            write(b, v, s, False, 0.0)
        for s in J.SEEDS:
            write(b, v, s, True, 0.6 if (b, v) == ("resnet50", "clahe") else 0.0)   # planted: benefit only without jitter
runs = J.load_all(f"{root}/runs/*")
assert len(runs) == 2 * 6 * 5 + 2 * 6 * 3
# primary loader must ignore the no-jitter runs (no duplicate-key error, only 5-seed jitter runs)
prim = A.load_runs(f"{root}/runs/*", "aqua20"); assert len(prim) == 60 and all("_nojit" not in v for v in prim.values())
t, miss = J.analyse_jitter(runs, f"{root}/aqua20_data.csv", B=400)
print(t[["backbone", "version", "delta_jitter", "delta_nojitter", "interaction", "int_ci95_lo", "int_ci95_hi", "p_boot_normal", "p_holm_jitter"]].round(4).to_string())
assert not miss and len(t) == 10
sig = set(map(tuple, t[t.sig_jitter][["backbone", "version"]].values)); print("significant:", sig)
assert ("resnet50", "clahe") in sig and len(sig) <= 2
assert (t.int_ci95_lo <= t.interaction).all() and (t.interaction <= t.int_ci95_hi).all()
# identity check: interaction == delta_nojitter - delta_jitter, and delta_jitter uses only seeds 42/1/2
assert np.allclose(t.interaction, t.delta_nojitter - t.delta_jitter)
y_c = y[~leak]
def mf(b, v, s, nj): return A.macro_f1(y_c, np.load(runs[(b, v, s, nj)] + "/test_logits.npy").argmax(1)[~leak], K)
dj = np.mean([mf("convnext", "mlle", s, False) - mf("convnext", "orig", s, False) for s in J.SEEDS])
assert abs(dj - t.set_index(["backbone", "version"]).loc[("convnext", "mlle"), "delta_jitter"]) < 1e-12
print("ALL JITTER-ABLATION TESTS PASSED")
