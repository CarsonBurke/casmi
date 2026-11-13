"""Compare an LB-weighted PoE refit with the served recipe: key weights, paired OOF RR (LB mix) with a
(pool, cls)-stratified bootstrap, and top-1 provenance shares. Usage: poe_refit_compare.py TAG BASE_TAG"""
import json
import sys

import numpy as np
import polars as pl

from casmi.studies import poe
from scripts.weight_space.poe_read import OUT, ROOT

tag, base = sys.argv[1], sys.argv[2]
REF = OUT / "refit"
base_dir = ROOT / "data/tmp/poe_20261105"
meta_new = json.loads((REF / f"{tag}.json").read_text())
meta_old = json.loads((base_dir / f"{base}.json").read_text())
cont, flags = meta_new["continuous"], meta_new["flags"]
assert cont == meta_old["continuous"] and flags == meta_old["flags"]
K = poe.KNOTS
th_new = np.array([np.load(REF / f"{tag}_theta_0.03_f{k}.npy") for k in range(5)])
th_old = np.array([np.load(base_dir / f"{base}_theta_0.03_f{k}.npy") for k in range(5)])
F = len(cont)
out = {"flags": {}, "slopes": {}}
for b, n in enumerate(flags):
    out["flags"][n] = [float(th_old[:, F * K + b].mean()), float(th_new[:, F * K + b].mean())]
for j, n in enumerate(cont):
    # mean slope over the interior knots (z in [-1.25, 1.25]) in nats per SD
    sl = lambda th: float(((th[:, j * K + 10] - th[:, j * K + 6]) / (4 * 0.625)).mean())
    out["slopes"][n] = [sl(th_old), sl(th_new)]
q = (pl.read_parquet(poe.QUERIES).with_columns(pl.col("wh").fill_null(0.0))
     .join(pl.read_parquet(poe.FOLDS), on="qid").sort("qid"))
rr_new, rr_old = np.load(REF / f"{tag}_oof_0.03.npy"), np.load(base_dir / f"{base}_oof_0.03.npy")
res = poe.readout(q, rr_new, rr_old)
out["paired_vs_base"] = {k: res[k] for k in ("headline", "ref_headline", "delta", "delta_ci90", "p_gt0")}
out["paired_vs_base"]["lb_mix"] = {k: res["lb_mix"][k] for k in ("headline", "ref_headline", "delta", "delta_ci90", "p_gt0")}
out["paired_vs_base"]["cells"] = res["cells"]
(OUT / f"refit_compare_{tag}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["paired_vs_base"], indent=1)[:2500])
for n in ("in_pubchem", "in_coconut", "in_lotus", "in_library", "generated", "guided", "guided_kind=move", "guided_kind=redox",
          "guided_kind=attach", "edit_kind=move"):
    if n in out["flags"]:
        print(f"{n:22s} {out['flags'][n][0]:+.3f} -> {out['flags'][n][1]:+.3f}")
for n in ("guided_routes.log", "n_routes.log", "guided_sim", "pc_n_cids.log", "pc_synonyms.log", "pc_patents.log", "np_likeness",
          "joint_max.z", "fwd_ll.z", "fwd_ll.fgap", "fwd_readout.z", "coconut_organisms.log"):
    if n in out["slopes"]:
        print(f"{n:22s} slope/SD {out['slopes'][n][0]:+.3f} -> {out['slopes'][n][1]:+.3f}")
