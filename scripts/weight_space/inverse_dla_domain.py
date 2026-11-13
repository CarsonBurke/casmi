"""Direct (LN-linearised) contribution of each condition component to the owner-minus-mean-same-formula-decoy
retrieval logit margin, split by e180 / non-e180 spectra, with structure-cluster bootstrap CIs.
Reads OUT/eval_<ckpt>[_npx].npz and OUT/dla_<ckpt>[_npx].npz; writes OUT/dla_condition_margins.json.

    uv run python scripts/weight_space/inverse_dla_domain.py
"""

from __future__ import annotations

import json

import numpy as np

from inverse_common import OUT

DECOY = 1


def margins(ck: str, pop: str, lib: np.ndarray, rng) -> dict:
    z, d = np.load(OUT / f"eval_{ck}{pop}.npz"), np.load(OUT / f"dla_{ck}{pop}.npz")
    cs, src = z["cand_spec"], z["cand_src"]
    nC = np.bincount(cs)
    first = np.r_[0, np.cumsum(nC)[:-1]]
    dest = d["dest"]
    complete = np.bincount(cs[dest], minlength=len(nC)) == nC
    sel = complete[cs] & (src == DECOY)
    nd = np.bincount(cs[sel], minlength=len(nC))
    ks = np.flatnonzero(complete & (nd > 0))
    out = {}
    for comp in ("S:domain", "S:lib", "S:adduct", "S:cond_mlp", "bi"):
        full = np.full(len(cs), np.nan)
        full[dest] = d[comp]
        mean = np.bincount(cs[sel], weights=full[sel], minlength=len(nC)) / np.maximum(1, nd)
        m = full[first[ks]] - mean[ks]
        lb, mol = lib[z["specs"][ks]], z["spec_mol"][ks]
        res = {}
        for name, mask in (("all", np.ones(len(ks), bool)), ("e180", lb == 0), ("non_e180", lb != 0)):
            if mask.sum() < 5:
                continue
            u, inv = np.unique(mol[mask], return_inverse=True)
            s, n = np.bincount(inv, weights=m[mask]), np.bincount(inv).astype(float)
            idx = rng.integers(0, len(u), (2000, len(u)))
            b = s[idx].sum(1) / n[idx].sum(1)
            res[name] = {"margin": float(m[mask].mean()), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                         "n_spectra": int(mask.sum())}
        out[comp] = res
    return out


def main():
    from casmi.spectra import SpectrumStore
    lib = np.asarray(SpectrumStore().lib_id)
    rng = np.random.default_rng(0)
    res = {f"{ck}{pop or '_val'}": margins(ck, pop, lib, rng) for ck in ("frag", "mined8x") for pop in ("", "_npx")}
    (OUT / "dla_condition_margins.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, {c: {s: round(x["margin"], 3) for s, x in r.items()} for c, r in v.items() if c != "bi"})


if __name__ == "__main__":
    main()
