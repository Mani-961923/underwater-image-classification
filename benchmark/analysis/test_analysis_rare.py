import sys, os, json, shutil, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import analysis_d23 as A, analysis_rare as R
from sklearn.metrics import f1_score
rng = np.random.default_rng(3)
# 1. subset_f1 vs sklearn (labels restricted to rare classes present in y or pred)
for _ in range(300):
    K = 20; y = rng.integers(0, K, 200); p = np.where(rng.random(200) < .6, y, rng.integers(0, K, 200))
    cls = rng.choice(K, rng.integers(1, 8), replace=False)
    lab = [c for c in cls if (y == c).any() or (p == c).any()]
    ref = f1_score(y, p, labels=lab, average="macro", zero_division=0) if lab else 0.0
    assert abs(R.subset_f1(y, p, K, cls) - ref) < 1e-12
    assert abs(R.subset_f1(y, p, K, np.arange(K)) - A.macro_f1(y, p, K)) < 1e-12      # all classes == primary metric
print("subset_f1 matches sklearn; all-class subset == macro_f1")

# 2. effect_metric with metric = macro_f1 reproduces analysis_d23.effect exactly (same RNG stream)
y = rng.integers(0, 10, 400); g = np.sort(rng.integers(0, 150, 400)); g = pd.factorize(g)[0]
Pe = [np.where(rng.random(400) < .7, y, rng.integers(0, 10, 400)) for _ in range(3)]
Pr = [np.where(rng.random(400) < .6, y, rng.integers(0, 10, 400)) for _ in range(3)]
a = A.effect(y, g, 10, Pe, Pr, 300, 400, 7); b = R.effect_metric(y, g, Pe, Pr, lambda yy, pp: A.macro_f1(yy, pp, 10), 300, 400, 7)
assert np.allclose(a, b, atol=0, rtol=0), (a, b); print("effect_metric == analysis_d23.effect:", np.round(a, 4))

# 3. synthetic world: 20 classes, classes 0-4 rare in train (<50), effect only on rare-class images for (convnext, mlle)
def build(root, seeds=(42, 1, 2, 3, 4)):
    shutil.rmtree(root, ignore_errors=True); os.makedirs(root)
    r = np.random.default_rng(11); K = 20; N = 1600; G = 520
    g = np.sort(r.integers(0, G, N)); y = r.integers(0, K, N); y[:K * 3] = np.repeat(np.arange(K), 3)
    diff = r.normal(0, 1.2, G)[g]; leak = r.random(N) < .05
    ntr = np.r_[[10, 20, 30, 40, 49], np.full(15, 120)]          # classes 0-4 rare (<50); class with 50 would NOT be
    tr_lab = np.repeat(np.arange(K), ntr)
    pd.DataFrame({"label": np.r_[y, tr_lab], "subset": ["test"] * N + ["train"] * len(tr_lab),
                  "group": np.r_[g, np.arange(len(tr_lab)) + 10**6], "test_leak": np.r_[leak, np.zeros(len(tr_lab), bool)]}).to_csv(f"{root}/aqua20_data.csv", index=False)
    rare = y < 5
    for b in A.DESIGN["aqua20"][0]:
        for v in ["orig"] + A.DESIGN["aqua20"][1]:
            for s in ((0,) if b == "dinov3lp" else seeds):
                d = f"{root}/runs/{b}_{v}_s{s}"; os.makedirs(d)
                shift = np.where(rare, 0.9, 0.0) if (b, v) == ("convnext", "mlle") else 0.0
                pc = 1 / (1 + np.exp(-(0.8 + shift - diff + r.normal(0, .5, N))))
                p = np.where(r.random(N) < pc, y, r.integers(0, K, N))
                np.save(f"{d}/test_logits.npy", np.eye(K)[p] + r.normal(0, .01, (N, K))); np.save(f"{d}/test_labels.npy", y)
                yv = np.r_[np.arange(K).repeat(3), r.integers(0, K, 340)]; pv = np.where(r.random(400) < .6, yv, r.integers(0, K, 400))
                np.save(f"{d}/val_logits.npy", np.eye(K)[pv]); np.save(f"{d}/val_labels.npy", yv)
                json.dump({"dataset": "aqua20", "model": b, "variant": v, "seed": s, "recipe": "lp" if b == "dinov3lp" else "improved",
                           "loss": "ce", "sampler": "none", "smoke": False}, open(f"{d}/metrics.json", "w"))
    return root
root = build("/tmp/d26/w1")
runs = A.load_runs(f"{root}/runs/*", "aqua20")
t, miss, info = R.analyse_rare("aqua20", runs, f"{root}/aqua20_data.csv", *A.DESIGN["aqua20"], B_boot=400, B_perm=800)
print({k: info[k] for k in ("rare_classes", "rare_in_clean_test", "rare_test_images", "rare_train_counts")})
assert info["rare_classes"] == [0, 1, 2, 3, 4] and not miss and len(t) == 30
print(t[["backbone", "version", "n_seeds", "raw_rare_mF1", "delta_rare_mF1", "ci95_lo", "ci95_hi", "p_perm", "p_holm_rare", "delta_bottom5_F1_descriptive"]].round(4).to_string())
sig = set(map(tuple, t[t.sig_rare][["backbone", "version"]].values)); print("significant:", sig)
assert ("convnext", "mlle") in sig, "planted rare-class effect not detected"
assert len(sig) <= 2, "too many false positives"
assert (t.ci95_lo <= t.delta_rare_mF1).all() and (t.delta_rare_mF1 <= t.ci95_hi).all()
assert (t.p_holm_rare >= t.p_perm - 1e-12).all()
# primary family on the same world: the rare-only effect is diluted across 20 classes (sanity: smaller delta)
tp, _, _ = A.analyse("aqua20", runs, f"{root}/aqua20_data.csv", ["convnext"], ["mlle"], 200, 200)
d_rare = t.set_index(["backbone", "version"]).loc[("convnext", "mlle"), "delta_rare_mF1"]
print("convnext/mlle delta: rare", round(d_rare, 4), "| all-class", round(tp.delta_mF1.iloc[0], 4))
assert d_rare > tp.delta_mF1.iloc[0] > 0
# bottom-5 (fewest training images = classes 0-4 here, all rare): unbiased under the null, picks up the planted effect
nul = t[~((t.backbone == "convnext") & (t.version == "mlle")) & (t.n_seeds == 5)]["delta_bottom5_F1_descriptive"]
print("null bottom-5 deltas: mean", round(nul.mean(), 4), "max |.|", round(nul.abs().max(), 4))
assert abs(nul.mean()) < 0.01, "bottom-5 biased under the null"
assert (t.bottom5_classes == "0 1 2 3 4").all()
assert t.set_index(["backbone", "version"]).loc[("convnext", "mlle"), "delta_bottom5_F1_descriptive"] > 0.05
# 4. rare definition: threshold strictly < 50; changing rare_max changes the set
assert R.rare_classes(pd.read_csv(f"{root}/aqua20_data.csv"), 20, 30)[0].tolist() == [0, 1]
# 5. no rare class in clean test -> empty table, no crash
_, n = R.rare_classes(pd.read_csv(f"{root}/aqua20_data.csv"), 20); assert n[4] == 49
t0, _, i0 = R.analyse_rare("aqua20", runs, f"{root}/aqua20_data.csv", ["eva02"], ["mlle"], 20, 20, rare_max=5)
assert len(t0) == 0 and i0["rare_classes"] == []
print("ALL RARE-TRACK TESTS PASSED")
