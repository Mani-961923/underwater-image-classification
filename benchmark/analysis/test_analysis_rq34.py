import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import analysis_d23 as A, analysis_rq34 as Q
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_analysis_d23.py")).read(); import shutil; ns = {"np": np, "A": A, "pd": pd, "os": os, "json": json, "shutil": shutil}
exec(src[src.index("def world"):src.index("# 3. full")], ns)
root = ns["write_world"]("/tmp/d23/w34", {("convnext", "mlle"): 0.5, ("resnet18", "semiuir"): -0.4})
d = pd.read_csv(f"{root}/aqua20_data.csv"); d["path_orig"] = [f"aqua20_256/orig/{i:05d}.jpg" for i in range(len(d))]
d.to_csv(f"{root}/aqua20_data.csv", index=False)
te = d[d.subset == "test"].reset_index(drop=True); rng = np.random.default_rng(0)
# distances: first 30% of test images "exposed" to EUVP_unpaired (d=2), rest far (d=20)
dist = np.where(np.arange(len(d)) < int(0.3 * len(te)), 2, 20)
pd.DataFrame({"path": "/x/" + d.path_orig, "d_EUVP_unpaired (Semi-UIR unlabeled source)": dist, "d_LSUI_input (raw)": 30}).to_csv(f"{root}/dist.csv", index=False)
pd.DataFrame({"path_orig": d.path_orig, "degradation_score": rng.normal(size=len(d)), "subset": d.subset, "label": d.label}).to_csv(f"{root}/deg.csv", index=False)
class Args: pass
a = Args(); a.dataset = "aqua20"; a.runs = f"{root}/runs/*"; a.data_csv = f"{root}/aqua20_data.csv"; a.distances = f"{root}/dist.csv"
a.degradation = f"{root}/deg.csv"; a.out = f"{root}/out"; a.B_boot = 200; a.B_perm = 300; a.B_boot_oracle = 100; a.seed = 0
a.conditions = ["resnet18", "convnext", "dinov3lp"]; a.versions = ["mlle", "semiuir", "clahe"]
R3, R4s, R4o = Q.main(a)
print(R3[R3.protocol.isin(["P0_primary", "P2_image_unit", "P4_unexposed", "P4b_exposed"])][["backbone", "version", "protocol", "n_images", "n_units", "delta_mF1", "p", "sig"]].round(4).to_string())
print(R4s.round(4).to_string()); print(R4o.round(4).to_string())
# checks
p0 = R3[R3.protocol == "P0_primary"].set_index(["backbone", "version"])
assert p0.loc[("convnext", "mlle"), "sig"] and p0.loc[("convnext", "mlle"), "delta_mF1"] > 0
assert p0.loc[("resnet18", "semiuir"), "delta_mF1"] < 0
# P0 must equal analysis_d23 primary exactly (same function, same seed)
t, _, _ = A.analyse("aqua20", A.load_runs(a.runs, "aqua20"), a.data_csv, a.conditions, a.versions, 200, 300, 0)
m = t.set_index(["backbone", "version"])
assert np.allclose(p0.loc[m.index, "delta_mF1"], m["delta_mF1"]) and np.allclose(p0.loc[m.index, "p"], m["p_perm"])
# image unit uses as many units as images; group unit fewer
p2 = R3[R3.protocol == "P2_image_unit"].iloc[0]; assert p2.n_units == p2.n_images and p0.iloc[0].n_units < p0.iloc[0].n_images
# exposure only for learned enhancer semiuir, and exposed + unexposed = clean
e = R3[(R3.backbone == "resnet18") & (R3.version == "semiuir") & R3.protocol.str.startswith("P4")]; assert set(e.protocol) == {"P4_unexposed", "P4b_exposed"}
assert e.n_images.sum() == p0.loc[("resnet18", "semiuir"), "n_images"]
assert not R3[(R3.version != "semiuir") & R3.protocol.str.startswith("P4")].shape[0]
# oracle: LP has one seed -> no noise control; fine-tuned has noise control and attributable = gain - noise
assert R4o.set_index(["backbone", "version"]).loc[("dinov3lp", "mlle"), "seed_noise_gain_mF1"] != R4o.set_index(["backbone", "version"]).loc[("dinov3lp", "mlle"), "seed_noise_gain_mF1"]
r = R4o.set_index(["backbone", "version"]).loc[("convnext", "clahe")]; assert abs(r.attributable_mF1 - (r.oracle_gain_mF1 - r.seed_noise_gain_mF1)) < 1e-12
# null versions: oracle gain should be close to seed noise (no real effect) -> attributable near 0 relative to gain
print("null attributable (convnext/clahe):", round(r.attributable_mF1, 4), "gain", round(r.oracle_gain_mF1, 4))
assert "ols_p" in R4s and R4s.ols_p.between(0, 1).all()
print("ALL RQ3/RQ4 TESTS PASSED")
