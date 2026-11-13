"""Structure of the fitted PoE functions on real rows: linearity (R^2 of a linear fit of f_j(x) over training rows),
per-evidence cancellation between its z/fgap/pct reads, and fold stability. Reads contrib_*.npy (poe_read.py)."""
import json

import numpy as np
import polars as pl

from scripts.weight_space.poe_read import PoERanker, feature_frame
from scripts.weight_space.poe_read import ARTIFACTS, OUT, SHORT

t = pl.read_parquet(SHORT).sort("qid", "ik14")
qid = t["qid"].to_numpy()
starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
res = {}
for tag, path in ARTIFACTS.items():
    r = PoERanker.load(path)
    C = np.load(OUT / f"contrib_{tag}.npy")
    feats = feature_frame(t, r.continuous, r.flags, r.evidence, r.kinds)
    rng = np.random.default_rng(0)
    sub = rng.choice(t.height, 200_000, replace=False)
    lin = {}
    for j, name in enumerate(r.continuous):
        x = feats[name].cast(pl.Float64).fill_nan(None).to_numpy()[sub]
        y = C[sub, j].astype(np.float64)
        ok = np.isfinite(x)
        if ok.sum() < 100 or y[ok].std() == 0:
            continue
        A = np.c_[x[ok], np.ones(ok.sum())]
        beta, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        resid = y[ok] - A @ beta
        lin[name] = {"r2_linear": float(1 - resid.var() / y[ok].var()), "row_sd": float(y.std())}
    # Within-query demeaned contributions, per evidence: SD of the sum of its reads vs sum of SDs.
    Cd = C - np.repeat(np.add.reduceat(C, starts, 0) / np.diff(np.r_[starts, len(C)])[:, None],
                       np.diff(np.r_[starts, len(C)]), 0)
    canc = {}
    for e in r.evidence:
        js = [i for i, n in enumerate(r.continuous) if n.split(".")[0] == e]
        sds = Cd[:, js].std(0)
        canc[e] = {"sum_of_sd": float(sds.sum()), "sd_of_sum": float(Cd[:, js].sum(1).std()),
                   "reads": {r.continuous[i]: float(s) for i, s in zip(js, sds, strict=True)}}
        canc[e]["cancellation"] = 1 - canc[e]["sd_of_sum"] / canc[e]["sum_of_sd"]
    # Fold stability: per feature, SD across folds of knot values over interior knots, relative to swing.
    from scripts.weight_space.poe_read import KNOTS
    F = len(r.continuous)
    stab = {}
    for j, name in enumerate(r.continuous):
        V = np.array([th[j * KNOTS:(j + 1) * KNOTS] for _, th in r.models])
        V = V - V[:, KNOTS // 2:KNOTS // 2 + 1]
        inner = V[:, 4:13]
        stab[name] = {"fold_sd": float(inner.std(0).mean()), "swing": float(np.abs(inner.mean(0)).max())}
    res[tag] = {"linearity": lin, "cancellation": canc, "fold_stability": stab}
    w = np.array([v["row_sd"] for v in lin.values()])
    r2 = np.array([v["r2_linear"] for v in lin.values()])
    print(tag, "row-SD-weighted mean linear R2", float((w * r2).sum() / w.sum()), "min", min(lin.items(), key=lambda kv: kv[1]["r2_linear"]))
    for e, v in sorted(canc.items(), key=lambda kv: -kv[1]["cancellation"])[:8]:
        print(f"  {e:14s} cancellation {v['cancellation']:.2f} sum_sd {v['sum_of_sd']:.2f} sd_sum {v['sd_of_sum']:.2f}")
(OUT / "poe_structure.json").write_text(json.dumps(res, indent=1))
