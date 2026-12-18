# D32 driver: seed-aware (two-level) sensitivity for the AQUA20/F4K primary families, D28 jitter and D24 EIA.
import numpy as np, pandas as pd
import analysis_d23 as A
import analysis_seed as Z

def _test(data_csv):
    d = pd.read_csv(data_csv); te = d[d["subset"] == "test"].reset_index(drop=True)
    K = int(d["label"].max()) + 1
    clean = ~te["test_leak"].astype(str).str.lower().isin(["true", "1"]).values
    y_all = te["label"].values; y = y_all[clean]; g = pd.factorize(pd.factorize(te["group"])[0][clean])[0]
    def P(r):
        lab = np.load(f"{r}/test_labels.npy"); assert (lab == y_all).all(), f"test order mismatch in {r}"
        return np.load(f"{r}/test_logits.npy").argmax(1)[clean]
    return y, g, K, P

def _holm(t, col, fam=None):
    if not len(t): return t
    if col == "p_t":   # single-fit conditions (S=1) have no seed t-test: use their group-bootstrap p, keep the full family size
        t["p_t"] = t["p_t"].where(t["n_seeds"] > 1, t["p_2level"])
    t[f"{col}_holm"] = A.holm(t[col].values) if fam is None else t.groupby(fam)[col].transform(lambda s: A.holm(s.values))
    return t

def primary(ds, runs, data_csv, B=5000, seed=0):
    y, g, K, P = _test(data_csv); cond, vers = A.DESIGN[ds]; rows, missing = [], []
    for b in cond:
        for v in vers:
            ss = sorted(s for (m, vv, s) in runs if m == b and vv == v and (m, "orig", s) in runs)
            if not ss: missing.append(f"{b}/{v}"); continue
            Pe = [P(runs[(b, v, s)]) for s in ss]; Pr = [P(runs[(b, "orig", s)]) for s in ss]
            r = Z.two_level(Z.diff_stat(y, K, Pe, Pr, A.macro_f1), len(ss), g, B, seed)
            rows.append({"dataset": ds, "backbone": b, "version": v, "seeds": " ".join(map(str, ss)), **r})
    t = pd.DataFrame(rows); t = _holm(t, "p_2level"); t = _holm(t, "p_t")
    if len(t): t["sig_2level"] = t["p_2level_holm"] < 0.05
    return t, missing

def jitter(jruns, data_csv, B=5000, seed=0, backbones=("resnet50", "convnext"),
           enh=("clahe", "mlle", "semiuir", "ssuie", "cclnet"), seeds=(42, 1, 2)):
    y, g, K, P = _test(data_csv); rows, missing = [], []
    for b in backbones:
        for v in enh:
            ss = [s for s in seeds if all((b, vv, s, nj) in jruns for vv in ("orig", v) for nj in (False, True))]
            if not ss: missing.append(f"{b}/{v}"); continue
            L = lambda vv, nj: [P(jruns[(b, vv, s, nj)]) for s in ss]
            r = Z.two_level(Z.interaction_stat(y, K, L(v, True), L("orig", True), L(v, False), L("orig", False), A.macro_f1),
                            len(ss), g, B, seed)
            rows.append({"backbone": b, "version": v, "seeds": " ".join(map(str, ss)), **r})
    t = pd.DataFrame(rows); t = _holm(t, "p_2level"); t = _holm(t, "p_t")
    if len(t): t["sig_2level"] = t["p_2level_holm"] < 0.05
    return t, missing

def eia(runs, data_csv, B=5000, seed=0, model="dinov3_lora", seeds=(42, 1, 2, 3, 4)):
    y, g, K, P = _test(data_csv); rows, missing = [], []
    for a, b in [("eia", "enhaug"), ("enhaug", "orig")]:
        ss = [s for s in seeds if (model, a, s) in runs and (model, b, s) in runs]
        if not ss: missing.append(f"{a}-{b}"); continue
        r = Z.two_level(Z.diff_stat(y, K, [P(runs[(model, a, s)]) for s in ss], [P(runs[(model, b, s)]) for s in ss], A.macro_f1),
                        len(ss), g, B, seed)
        rows.append({"contrast": f"{a} - {b}", "seeds": " ".join(map(str, ss)), **r})
    t = pd.DataFrame(rows); t = _holm(t, "p_2level"); t = _holm(t, "p_t")
    return t, missing
