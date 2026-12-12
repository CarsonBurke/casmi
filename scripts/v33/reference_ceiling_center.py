"""Estimate analogue-specific match baselines from library pseudo-queries only."""

from __future__ import annotations

import json

import numpy as np
from numba import config, set_num_threads

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.retrieval import reflib_v2 as ref
from casmi.usage import process
from scripts.v33 import reference_ceiling_inventory as index
from scripts.v33 import reference_ceiling_pairs as assay
from scripts.v33 import reference_ceiling_transfer as model
from scripts.v33 import response_source as source
from scripts.v33.response_judge import component_draws

MIXED = "c7d075e95d6ead1e009f61351753059db751b25c286bc5cb65d52b2e7ef346cc"


def centered(tan, scores, reference):
    """Compare evidence over each donor's baseline at the query's match scale."""
    if len(scores) < 2:
        return 0.0
    require(tan.shape == (2, len(scores)) and scores.shape == reference.shape, "unaligned donor score")
    expected = reference.sum()
    denom = (tan**4).sum(1)
    if expected <= 0 or not denom.min():
        return model.transfer(tan, scores)
    signal = np.square(scores)
    excess = signal - reference * (signal.sum() / expected)
    a, b = (tan**4 @ excess) / denom
    return float(a - b)


def centre_reference(inv, refs, adduct, energy):
    """Treat each unique donor as an unlabelled measurement of the neighbourhood.

    One representative per key, chosen without salience or similarity scores.
    Self-comparisons are excluded from every baseline.
    """
    lib = inv.lib
    dd = np.abs(lib.spec_ce[refs] - energy)
    distant = np.where(np.isfinite(dd) & (lib.spec_ce[refs] > 0), dd, np.inf)
    different = lib.adduct_names[lib.spec_adduct[refs]] != adduct
    ids, g = np.unique(lib.spec_mol[refs], return_inverse=True)
    order = np.lexsort((refs, distant, different, g))
    ix = np.r_[0, np.flatnonzero(np.diff(g[order])) + 1]
    representative = refs[order[ix]]
    require(len(np.unique(lib.mol_mk[ids])) == len(ids), "same identity in two drawings")
    expected = np.zeros(len(ids))
    for i, r in enumerate(representative):
        raw = ref.Scan(*lib.ref_peaks(r), lib.precursor_mz[r], bool(lib.is_neg[r]))
        eligible = g != i
        _, score = inv.score_rows([raw], ref.prepare([raw]), refs[eligible])
        expected[np.arange(len(ids)) != i] += score**2
    return expected / max(1, len(ids) - 1)


def contrast(groups, values, reference):
    """Pair-weighted accuracy gain. Components are the resampling unit."""
    outcome = lambda m: (m > 1e-10).astype(float) + 0.5 * (abs(m) <= 1e-10)  # noqa: E731
    d = outcome(values * [1, -1]) - outcome(reference * [1, -1])
    ix, counts = component_draws(groups, 4096)
    draw = (counts @ np.bincount(ix, weights=d.mean(1))) / (counts @ np.bincount(ix))
    return dict(
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        mean=float(d.mean()),
        ci95=np.quantile(draw, [0.025, 0.975]).tolist(),
    )


def evaluate(inv, scans, modes, adducts, energy, bits, keys):
    """The cache depends only on donor identities and observed chemical conditions."""
    chosen, _ = inv.nearest(bits, modes, np.repeat(keys, 2, axis=0))
    raw_vote = np.zeros(len(scans))
    correction = np.zeros_like(raw_vote)
    n = 0
    for i, pair in enumerate(keys):
        section = slice(2 * i, 2 * i + 2)
        cache = {}
        for j in range(2 * i, 2 * i + 2):
            x = [scans[j]]
            q = ref.prepare(x)
            refs = inv.donor_rows(q, chosen[section], pair)
            mols, score = inv.score_rows(x, q, refs)
            if len(mols) < 2:
                continue
            tan = model.tanimoto(bits[section], inv.fp[mols])
            signature = (refs.tobytes(), adducts[j], energy[j])
            if signature not in cache:
                cache[signature] = centre_reference(inv, refs, adducts[j], energy[j])
                n += 1
            raw_vote[j] = model.transfer(tan, score)
            correction[j] = centered(tan, score, cache[signature])
    return raw_vote.reshape(-1, 2), correction.reshape(-1, 2), n


def main():
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    lib, masks, scope, scans, bits, keys, groups, near = assay.cohort()
    adducts = scope["adduct"].to_numpy()
    ce = np.load(index.STORE / "ce.npy", mmap_mode="r")[scope["scan_id"].to_numpy()]
    ce = ce.reshape(len(scans), -1)
    energy = np.nanmean(np.where(ce > 0, ce, np.nan), axis=1)
    require(np.isfinite(energy).all(), "missing collision energies")
    modes = [1 << int(s.is_neg) for s in scans]
    prior = json.loads((index.ROOT / "pairs.json").read_bytes())
    result = {}
    with np.load(checked(source.FIT_OUTPUT / "predictions.npz", MIXED), allow_pickle=False) as pred:
        mixed = pred["mixed"][near]
    require(mixed.shape == (len(keys), 2), "different external cohort")
    for name, mask in masks.items():
        raw, correction, n = evaluate(
            model.Inventory.make(lib, mask), scans, modes, adducts, energy, bits, keys
        )
        require(assay.measure(raw, groups) == prior[name]["typed"], "changed reference-only baseline")
        result[name] = dict(
            neighbourhoods=n,
            centered=assay.measure(correction, groups),
            vs_plain=contrast(groups, correction, raw),
            vs_mixed=contrast(groups, correction, mixed),
            plain_vs_mixed=contrast(groups, raw, mixed),
        )
        print(name, result[name], process(), flush=True)
    result["usage"] = process()
    (index.ROOT / "center.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
