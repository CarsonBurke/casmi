"""Restrict topology probes to signed fit rows or matched acquisition variants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.isoformer.library_data import _lookup
from scripts.iso_rag.topology_wide import midpoint_bags, select_pairs

FIT_GROUPS = 768
FIT_UPDATES = 2400
FIT_ORDER_OFFSET = 13  # Stage 3's seed-zero first epoch shuffle.


def realized_fit_rows(plan: Path, stage3_bags: int, blocked_bags: np.ndarray) -> np.ndarray:
    """Project the first registered fit updates to native bag and graph row pairs."""
    fit, val = torch.load(plan, map_location="cpu", weights_only=False)
    if len(fit.rs.ends) < FIT_UPDATES or fit.n_bags != stage3_bags:
        raise ValueError("signed Stage 3 fit plan differs from the registered first-epoch geometry")
    batches = np.random.default_rng(FIT_ORDER_OFFSET).permutation(len(fit.rs.ends))[:FIT_UPDATES]
    units = np.concatenate([np.arange(*fit.rs.batch(int(i)), dtype=np.int64) for i in batches])
    unit_bags = fit.query_to_bag[fit.rs.u_query[units]]
    if np.isin(unit_bags, np.concatenate((val.query_to_bag, blocked_bags))).any():
        raise ValueError("topology fit geometry crosses a blocked or inherited-validation bag")
    items = np.concatenate([np.arange(*fit.rs.u_off[i:i + 2], dtype=np.int64) for i in units])
    keys = np.column_stack((np.repeat(unit_bags, np.diff(fit.rs.u_off)[units]), fit.rs.row[items]))
    return np.unique(keys, axis=0).astype(np.int64, copy=False)


def fit_candidate_mask(candidate_keys: np.ndarray, realized: np.ndarray) -> np.ndarray:
    hit, _ = _lookup(candidate_keys, realized, required="realized topology fit candidate")
    keep = np.zeros(len(candidate_keys), dtype=bool)
    keep[hit] = True
    return keep


def acquisition_groups(bags: pl.DataFrame, fit: np.ndarray | None) -> list[np.ndarray]:
    """Keep native variants of a measured acquisition group in the same feature arm."""
    pool = bags if fit is None else bags.filter(pl.col("bag_id").is_in(pl.Series(np.unique(fit[:, 0])).implode()))
    groups = pool.group_by("spectra", maintain_order=True).agg("bag_id")["bag_id"].to_list()
    indices = np.arange(len(groups)) if fit is None else midpoint_bags(len(groups), FIT_GROUPS)
    return [np.asarray(groups[i], dtype=np.int64) for i in indices]


def nominate_groups(
    groups: list[np.ndarray], bag_ids: np.ndarray, candidate_keys: np.ndarray, ok: np.ndarray,
    pair: np.ndarray, flash: np.ndarray, present: np.ndarray, literal: np.ndarray,
    donor_rows: np.ndarray, *, stratum_offset: int = 0,
) -> tuple[np.ndarray, dict]:
    """Nominate from each acquisition's candidate union, then replay shared rows into each variant."""
    native_bags = candidate_keys[:, 0]
    wanted = []
    cells_read = eligible_pairs = eligible_candidates = probes = 0
    for stratum, group in enumerate(groups, start=stratum_offset):
        bag_index, _ = _lookup(bag_ids.reshape(-1, 1), group[:, None], required="topology acquisition bag")
        lo = np.searchsorted(native_bags, group, side="left")
        hi = np.searchsorted(native_bags, group, side="right")
        cells_read += int((hi - lo).sum())
        slates = [np.arange(a, b, dtype=np.int64)[ok[a:b]] for a, b in zip(lo, hi, strict=True)]
        active = bag_index[[len(slate) > 0 for slate in slates]]
        if not len(active):
            continue
        first = active[0]
        # The base deliberately clears donor evidence on candidate-empty twins.
        if (not (donor_rows[bag_index] == donor_rows[first]).all()
                or not (flash[active] == flash[first]).all()
                or not (present[active] == present[first]).all()):
            raise ValueError("matched acquisitions disagree on the signed physical donor roster")
        cells = np.concatenate(slates)
        _, at, inverse = np.unique(candidate_keys[cells, 1], return_index=True, return_inverse=True)
        rep = cells[at]
        if (not np.array_equal(pair[cells, :, 0], pair[rep[inverse], :, 0])
                or not np.array_equal(literal[cells], literal[rep[inverse]])):
            raise ValueError("matched acquisitions disagree on a shared candidate and donor pair")
        pick, eligible = select_pairs(
            pair[rep, :, 0], flash[first], present[first], literal[rep], ok[rep], stratum,
        )
        eligible_pairs += int(eligible.sum())
        eligible_candidates += int(eligible.any(axis=1).sum())
        probes += len(pick)
        if len(pick):
            by_row = np.zeros_like(eligible)
            by_row[pick[:, 0], pick[:, 1]] = True
            local, slots = np.nonzero(by_row[inverse])
            wanted.append(np.column_stack((cells[local], slots)))

    selected = np.concatenate(wanted) if wanted else np.empty((0, 2), dtype=np.int64)
    selected = np.ascontiguousarray(selected[np.lexsort((selected[:, 1], selected[:, 0]))])
    return selected, {
        "sampled_acquisitions": len(groups),
        "sampled_bags": sum(map(len, groups)),
        "sampled_native_candidates": int(cells_read),
        "eligible_graph_donor_pairs": eligible_pairs,
        "eligible_graph_candidates": eligible_candidates,
        "probe_count": probes,
        "projected_probe_count": len(selected),
        "probed_candidate_count": len(np.unique(selected[:, 0])),
        "probes_by_rank": np.bincount(selected[:, 1], minlength=flash.shape[1]).tolist(),
    }
