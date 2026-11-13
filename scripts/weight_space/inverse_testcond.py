"""Inverse val under test conditioning (lib_unknown) with and without the timstof domain-row swap, split by library:
enveda-180 (the only trained timstof library) vs the rest. Paired per-spectrum RR deltas, structure bootstrap 95% CI.
Reads eval_<ckpt>_testcond.npz from inverse_eval.py (arms baseline, lib_unknown, lib_unknown&dom_timstof_as_*).

    uv run python -m scripts.weight_space.inverse_testcond
"""
import json

import numpy as np

from casmi.spectra import LIB_INDEX, SpectrumStore
from scripts.weight_space.poe_read import ROOT

OUT = ROOT / "data/tmp/weight_space_20261108/inverse"


def boot(delta, groups, rng, n=4000):
    """Mean paired delta with a bootstrap over structures (spectra of one structure resampled together)."""
    u, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, delta, len(u)), np.bincount(inv, minlength=len(u))
    draw = rng.integers(0, len(u), (n, len(u)))
    reps = s[draw].sum(1) / c[draw].sum(1)
    return {"delta": float(delta.mean()), "ci95": [float(np.quantile(reps, .025)), float(np.quantile(reps, .975))],
            "n_spectra": int(len(delta)), "n_structures": int(len(u))}


def main():
    lib = np.asarray(SpectrumStore().lib_id)
    rng = np.random.default_rng(0)
    res = {}
    for ck in ("frag", "mined8x"):
        z = np.load(OUT / f"eval_{ck}_testcond.npz")
        e180 = lib[z["specs"]] == LIB_INDEX["enveda-180"]
        arms = sorted({k.split("|")[0] for k in z.files if k.count("|") == 2})
        r = {}
        for subset, m in (("enveda-180", e180), ("other", ~e180), ("all", np.ones_like(e180))):
            for kind in ("isomer", "cross", "sum"):
                base = {"own_library": z[f"baseline|val|{kind}"], "test_conditioned": z[f"lib_unknown|val|{kind}"]}
                r[f"{subset}|{kind}|mrr"] = {k: float(v[m].mean()) for k, v in base.items()}
                r[f"{subset}|{kind}|test_cond_vs_own"] = boot((base["test_conditioned"] - base["own_library"])[m],
                                                               z["spec_mol"][m], rng)
                for a in arms:
                    if a.startswith("lib_unknown&"):
                        d = z[f"{a}|val|{kind}"] - base["test_conditioned"]
                        r[f"{subset}|{kind}|{a.split('&')[1]}"] = boot(d[m], z["spec_mol"][m], rng)
        res[ck] = r
        for k, v in r.items():
            if "|sum|" in k or "|isomer|dom" in k:
                print(ck, k, json.dumps(v))
    (OUT / "testcond.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
