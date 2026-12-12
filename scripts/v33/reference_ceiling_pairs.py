"""Measure genuinely analogue-only reference decisions on the 239 near local timsTOF pairs."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.retrieval import reflib_v2 as ref
from casmi.usage import process
from scripts.discovery.lineage import cached_bits
from scripts.v33 import reference_ceiling_inventory as index
from scripts.v33 import reference_ceiling_transfer as model
from scripts.v33 import response_checks_run as signed
from scripts.v33 import response_source as source
from scripts.v33.reference_ceiling_windows import clean_source
from scripts.v33.response_judge import component_draws


def measure(scores, groups):
    """Each score is an independent observed scan's preference for the left candidate."""
    require(scores.shape == (len(groups), 2) and np.isfinite(scores).all(), "incomplete pair")
    success = scores * np.array([1.0, -1.0])
    vote = lambda x: (x > 1e-10) + 0.5 * (abs(x) <= 1e-10)  # noqa: E731
    single = vote(success).mean(axis=1)
    swap = vote(success.sum(axis=1))
    ix, counts = component_draws(groups, 4096)
    den = counts @ np.bincount(ix)

    def interval(metric):
        return np.quantile(counts @ np.bincount(ix, weights=metric) / den, [0.025, 0.975]).tolist()

    return dict(
        n=len(scores),
        components=counts.shape[1],
        single=float(single.mean()),
        single_ci95=interval(single),
        both=float((success > 1e-10).all(axis=1).mean()),
        assignment=float(swap.mean()),
        assignment_ci95=interval(swap),
        tied_slots=int((np.abs(success) <= 1e-10).sum()),
        constant=int(
            (
                (scores[:, 0] > 1e-10) & (scores[:, 1] > 1e-10)
                | (scores[:, 0] < -1e-10) & (scores[:, 1] < -1e-10)
            ).sum()
        ),
    )


def inventory(lib, held):
    """No held identity, alias, raw row, embargo or suppressed public-control reference."""
    alias = (
        held.select(pl.concat_list("key", "train_ik14s").list.drop_nulls().alias("key"))
        .explode("key", empty_as_null=False)["key"]
        .unique()
        .to_numpy()
        .astype("S14")
    )
    require(len(alias) >= len(held), "unresolved held alias")
    deny = np.isin(lib.mol_metric_key, alias) | np.isin(lib.mol_ik14, alias)
    permitted = ~deny[lib.spec_mol] & ~lib.mk_embargo[lib.spec_mk]
    _, blocked = index.inputs()
    permitted[blocked] = False
    require(
        not np.isin(lib.spec_orig_row[permitted], held["scan_id"].to_numpy()).any(), "raw acquisition leaked"
    )
    return permitted


def arms(lib, allowed, scans, bits, keys, groups):
    # Keep one nomination set shared by both scans of a pair. The query-side
    # entropy scorer and copy screen only see the individual incoming scan.
    inv = model.Inventory.make(lib, allowed)
    modes = [1 << int(s.is_neg) for s in scans]
    require(np.array_equal(modes[::2], modes[1::2]), "wrong pair polarity")
    nominated, sim = inv.nearest(bits, modes, np.repeat(keys, 2, axis=0))
    blocked = np.flatnonzero(~allowed)
    votes = {name: np.zeros(len(scans)) for name in ("spectrum", "typed", "density")}
    for j, raw in enumerate(scans):
        i = j // 2
        section = slice(2 * i, 2 * i + 2)
        _, pool = ref.search_references(lib, [raw], R=None, exclude=blocked)
        hits = pool.select(8, filter_query_copies=True)
        require(all(allowed[h["spec"]] for h in hits), "blocked hit")
        votes["spectrum"][j] = model.query_vote(lib, hits, keys[i], bits[section])
        evidence = model.contrast(inv, [raw], nominated[section], keys[i], bits[section])
        for name in ("typed", "density"):
            votes[name][j] = evidence[name]
    close = sim[:, 0].reshape(-1, 2) >= 0.50
    return dict(
        spectra=int(allowed.sum()),
        any_close=int(close.any(1).sum()),
        both_close=int(close.all(1).sum()),
        **{k: measure(v.reshape(-1, 2), groups) for k, v in votes.items()},
    )


def cohort():
    pairs, rows, _ = signed.load()
    assigned = source.roles(pairs)
    near = assigned.target & (pairs["similarity"].to_numpy() >= 0.50)
    require(near.sum() == 239, "wrong cohort")
    lib = index.library()
    allowed = inventory(lib, rows.filter(np.repeat(assigned.diagnose, 2)))
    scope = rows.filter(np.repeat(near, 2))
    bank = index.physical_scans()
    scans = [
        index.as_scan(bank, row, mode == "negative")
        for row, mode in scope.select("scan_id", "mode").iter_rows()
    ]
    keys = scope["key"].to_numpy().reshape(-1, 2)
    groups = pairs["component"].to_numpy()[near]
    bits = cached_bits(scope["smiles"])
    score = np.array([model.tanimoto(q[:1], q[1:])[0, 0] for q in bits.reshape(-1, 2, 32)])
    require(np.array_equal(score, pairs["similarity"].to_numpy()[near]), "different structural neighbours")
    masks = dict(key_disjoint=allowed, non_enveda=allowed & clean_source(lib))
    return lib, masks, scope, scans, bits, keys, groups, near[assigned.diagnose]


def main():
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    lib, masks, _, scans, bits, keys, groups, _ = cohort()
    result = {}
    for name, mask in masks.items():
        result[name] = arms(lib, mask, scans, bits, keys, groups)
        print(name, result[name], process(), flush=True)
    result["usage"] = process()
    result["allow_promotion"] = False
    index.ROOT.mkdir(exist_ok=True)
    (index.ROOT / "pairs.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
