"""Opt-in scoring of supplied Direct rosters with a wide cutoff tie.

Construct WideLiveReader in place of LiveReader for score or score_packed.
The original live_roster builder separately limits its input to 42 keys.
"""

from __future__ import annotations

import numpy as np
import torch

from casmi.v34 import serving
from casmi.v35 import grid, ranking
from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v35 import live_model, live_reader, wide_plan

# A full ordinary block has at most this many unordered physical edges.
DEFAULT_EXTRA_EDGES = serving.BLOCK_LIMIT * (wide_plan.SIGNED_WIDTH - 1) // 2


def _wide_layout(groups, owner, rows, allowance):
    """Price the additional V34 pairs on distinct, supported drawings only."""
    if owner.shape != rows.shape:
        raise ValueError("Unaligned slots and owners")
    counts = np.bincount(owner, minlength=len(groups))
    cap = wide_plan.SIGNED_WIDTH
    possible = np.flatnonzero(counts > cap)
    if not len(possible):
        return None
    slots = np.argsort(owner, kind="stable")
    start = np.r_[0, counts.cumsum()]
    wide = np.zeros(len(groups), dtype=bool)
    extra = 0
    for q in possible:
        n = len(groups[q])
        if not n:
            continue
        k = len(np.unique(rows[slots[start[q] : start[q + 1]]]))
        if k <= cap:
            continue
        if k > wide_plan.DEFAULT_BUDGET:
            raise ValueError(f"Scan width {k} exceeds the {wide_plan.DEFAULT_BUDGET} slot budget")
        if n * int(counts[q]) > serving.BLOCK_LIMIT:
            raise ValueError("Wide owner's slot-acquisitions exceed the Forward block budget")
        extra += n * (k - cap) * (k + cap - 1) // 2
        wide[q] = True
    if extra > allowance:
        raise ValueError(f"Need {extra} extra physical edges, allowed {allowance}")
    return (start, slots, wide) if extra else None


def _incumbent(start, slots, rows, keys, direct, limit):
    if keys is None and direct is None:
        return None
    keys, direct = np.asarray(keys, dtype=object), np.asarray(direct)
    if keys.shape != slots.shape or direct.shape != slots.shape:
        raise ValueError("Expected one key and Direct score per slot")
    incumbent = ranking.validate(start, keys[slots], direct[slots], limit)
    # ranking.validate guarantees distinct keys within an owner. Store rows
    # reused by different owners must also agree on identity.
    _, first, inverse = np.unique(rows, return_index=True, return_inverse=True)
    if not np.array_equal(keys[first][inverse], keys):
        raise ValueError("Conflicting canonical keys for one drawing row")
    return incumbent


@torch.no_grad()
def _predict(models, data, device):
    """Score complete padded scans and invert the batch order in one transfer."""
    live_model._check(data)
    if tuple(models) != ARMS or not all(
        isinstance(m, PeakCompetition) and m.arm == name and not m.training for name, m in models.items()
    ):
        raise ValueError("Invalid V35 model roster")
    indices, predictions = [], []
    for batch in wide_plan.prepare(data, device):
        x, g, w, valid = batch.inputs()
        inputs = (x.double(), g.double(), w.double(), valid)
        logits = torch.stack([m(*inputs) for m in models.values()], dim=-1)
        predictions.append(logits.reshape(-1, len(ARMS)))
        indices.append(batch.slots.ravel())
    slots = np.concatenate(indices)
    n = len(data["global"])
    live = slots != -1
    if live.sum() != n or (slots < -1).any() or (slots >= n).any():
        raise ValueError("Invalid V35 prediction addresses")
    # A duplicate assignment necessarily leaves a NaN in another position.
    values = torch.cat(predictions).cpu().numpy()
    ordered = np.full((n, len(ARMS)), np.nan)
    ordered[slots[live]] = values[live]
    if not np.isfinite(ordered).all() or not np.isneginf(values[~live]).all():
        raise ValueError("Missing or invalid V35 predictions")
    return dict(zip(ARMS, ordered.T, strict=True))


class WideLiveReader(live_reader.LiveReader):
    """Score all rivals of each active scan, rejecting over-budget calls whole.

    max_extra_edges applies per call, beyond 42 distinct store rows per scan.
    It does not raise either the 2,048-drawing V35 limit or the wide-owner
    Forward block limit. With zero scans there is no charge or reader vote.
    """

    def __init__(self, raw, weights_bytes: bytes, sha256: str, *, max_extra_edges=DEFAULT_EXTRA_EDGES):
        if type(max_extra_edges) is not int or max_extra_edges < 0:
            raise ValueError("Expected a nonnegative integer extra edge allowance")
        super().__init__(raw, weights_bytes, sha256)
        self.max_extra_edges = max_extra_edges

    def _wide_block(self, out, block, store, spectra):
        raw = self.raw
        forward = raw._score_unique(
            raw.model,
            store,
            spectra,
            block.ids,
            block.rows,
            raw.device,
            graph_first=True,
            fragments=131071,
            instances=511,
        )
        physical = live_reader._host(forward)
        del forward
        stride = len(spectra.kept)
        block.write(out, physical, stride, raw.issuer, raw._projection)
        data, order = grid.project(block, physical, stride)
        del physical
        votes = grid.means(_predict(self.models, data, raw.device), block.off, order)
        for name in ARMS:
            out[name][block.slots] = votes[name]

    def score_packed(
        self,
        store,
        spectra,
        scan_groups,
        slot_owner,
        slot_rows,
        *,
        keys=None,
        direct=None,
        challenger="full",
        limit=25,
    ) -> live_reader.Result:
        # Price the same validated scan IDs that the Forward scheduler sees.
        groups = tuple(serving.indices(g, len(spectra.kept)) for g in scan_groups)
        owner = serving.indices(slot_owner, len(groups))
        rows = serving.indices(slot_rows, len(store))
        layout = _wide_layout(groups, owner, rows, self.max_extra_edges)
        if layout is None:
            return super().score_packed(
                store,
                spectra,
                groups,
                owner,
                rows,
                keys=keys,
                direct=direct,
                challenger=challenger,
                limit=limit,
            )
        start, slots, wide = layout
        out, blocks = serving.plan(store, spectra, groups, owner, rows)
        if challenger not in ARMS + serving.SCORES:
            raise ValueError("Unknown challenger arm")
        incumbent = _incumbent(start, slots, rows, keys, direct, limit)
        for arm in ARMS:
            out[arm] = np.full(len(owner), np.nan)
        for block in blocks:
            if len(block.ids):
                method = self._wide_block if wide[owner[block.slots]].any() else self._score_block
                method(out, block, store, spectra)
        result = None
        if incumbent is not None:
            result = live_reader._rank(incumbent, slots, out[challenger], out["n_scans"] > 0)
        return live_reader.Result(out, result)
