"""Measured-ion evidence shared across comparisons of one acquisition.

One grid refers to one molecule store, packed spectra and Forward evaluation.
No weights, alternative spectra or candidate priors enter a pair lookup.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from casmi.v34.response import Response, ResponseReader

MAX_PEAKS = 48
OBS_CHANNELS = (
    "matched",
    "posterior",
    "llr",
    "peak_ll",
    "p_pred",
    "log_p_pred",
    "missing",
    "w_safe",
    "ll_norm",
    "intensity_residual",
    "water",
    "nl64",
    "cut_depth",
    "edge_entropy",
    "ll_obs",
    "ll_fwd",
)
GLOBAL_CHANNELS = ("ll_fwd", "ll_obs", "unmatched_mass", "smooth_log_m")


def _ints(values, name, ndim=1):
    a = np.asarray(values)
    if (
        a.ndim != ndim
        or a.dtype.kind not in "iu"
        or (a.size and (a.min() < 0 or a.max() > np.iinfo(np.int64).max))
    ):
        raise ValueError(f"Expected nonnegative integer {name}")
    return np.asarray(a, np.int64)


def _offsets(off, n, size):
    off = _ints(off, "offsets")
    if (
        len(off) != n + 1
        or off[0] != 0
        or off[-1] != size
        or np.any((np.diff(off) < 0) | (np.diff(off) > MAX_PEAKS))
    ):
        raise ValueError("Invalid measured peak offsets")
    return off


def _key(ids, rows):
    if ids.shape != rows.shape:
        raise ValueError("Molecule and scan axes differ")
    # Structured keys work even when either integer exceeds 32 bits.
    k = np.empty(len(ids), dtype=[("scan", "i8"), ("row", "i8")])
    k["scan"], k["row"] = ids, rows
    return k


def _votes(ids, rows):
    ids = _ints(ids, "scan ids")
    rows = _ints(rows, "candidate pairs", 2)
    if rows.shape != (len(ids), 2):
        raise ValueError("Expected two candidate rows for each scan")
    return ids, rows


def unique_instances(ids, rows):
    """Canonical (scan, graph) working set, with no duplicate tail at odd widths."""
    ids = _ints(ids, "scan ids")
    if np.ndim(rows) == 2:
        ids, rows = _votes(ids, rows)
        ids = np.repeat(ids, 2)
        rows = rows.ravel()
    else:
        rows = _ints(rows, "rows")
    keys = np.unique(_key(ids, rows))
    return keys["scan"].copy(), keys["row"].copy()


def _index(values, device):
    return torch.from_numpy(np.ascontiguousarray(values)).to(device, non_blocking=True)


def _expand(off):
    owner = np.repeat(np.arange(len(off) - 1), np.diff(off))
    return owner, np.arange(len(owner)) - off[owner]


def extract_forward(result, meta, *, scan_ids, rows, off, slots):
    """Gather one real block from score_bag_candidates_differentiable on its own device.

    Bind the molecule axis via HostPackedInstances, or attach inst_mc_rows
    to the packer's metadata. The latter alone carries only acquisition ids.
    slots gives original measured centroid ordinals, with offsets per instance.
    """
    if hasattr(meta, "inst_to_mol"):
        packed_rows = meta.mols[meta.inst_to_mol]
        meta = meta.meta
    else:
        packed_rows = meta.get("inst_mc_rows")
    if not np.array_equal(packed_rows, rows):
        raise ValueError("Molecule order differs from the packed instances")
    n = len(scan_ids)
    if n != meta["n_inst"] or not np.array_equal(meta["unique_sids"][meta["inst_to_uspec"]], scan_ids):
        raise ValueError("Acquisition order differs from the packed instances")
    slots = _ints(slots, "measured slots")
    off = _offsets(off, n, len(slots))
    owner, local = _expand(off)
    counts = _ints(meta["inst_peak_counts"], "packed peak counts")
    starts = _ints(meta["inst_peak_starts"], "packed peak starts")
    if len(counts) != n or not np.array_equal(starts, counts.cumsum() - counts):
        raise ValueError("Unexpected packed peak boundaries")
    if np.any(slots >= counts[owner]) or np.any((local[1:] != 0) & (np.diff(slots) <= 0)):
        raise ValueError("Measured peak ordinals are invalid or reordered")
    obs_names = (
        "obs_peak_matched",
        "obs_peak_explained",
        "obs_peak_llr",
        "obs_peak_ll",
        "obs_p_pred",
        "obs_w_safe",
    )
    if any(result[key].ndim != 1 or len(result[key]) < n for key in GLOBAL_CHANNELS):
        raise ValueError("Truncated per-instance scores")
    q = len(result["obs_peak_matched"])
    if (
        q < counts.sum()
        or any(result[key].shape != (q,) for key in obs_names)
        or result["obs_attrib_6"].shape != (q, 6)
    ):
        raise ValueError("Truncated or misaligned Forward observation tensors")
    g = torch.stack([result[key][:n].float() for key in GLOBAL_CHANNELS], -1)
    ix = _index(starts[owner] + slots, g.device)
    matched, posterior, llr, ll, p, w = (result[name].index_select(0, ix).float() for name in obs_names)
    missing = p == 0
    logp = torch.where(missing, 0.0, p.clamp_min(1e-18).log())
    raw = torch.stack((matched, posterior, llr, ll, p, logp, missing.float(), w), -1)
    attrib = result["obs_attrib_6"].index_select(0, ix).float()
    broadcast = g[:, :2].flip(-1).index_select(0, _index(owner, g.device))
    return torch.cat((raw, attrib, broadcast), -1), g


@dataclass(frozen=True)
class PhysicalGrid:
    """Unpadded rows indexed by exact scan and store ids, in any input order."""

    scan_ids: np.ndarray
    rows: np.ndarray
    off: np.ndarray
    obs: Tensor
    global_scores: Tensor
    _keys: np.ndarray = field(init=False, repr=False)
    _positions: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        ids, rows = _ints(self.scan_ids, "scan ids"), _ints(self.rows, "rows")
        keys, positions = np.unique(_key(ids, rows), return_index=True)
        if len(keys) != len(ids):
            raise ValueError("Repeated scan and molecule in the physical grid")
        off = _offsets(self.off, len(ids), len(self.obs))
        lengths = np.diff(off)[positions]
        if np.any((np.diff(keys["scan"]) == 0) & (np.diff(lengths) != 0)):
            raise ValueError("The same acquisition has different observed peak counts")
        if self.obs.shape != (off[-1], 16) or self.global_scores.shape != (len(ids), 4):
            raise ValueError("Invalid observed or global axes")
        if (
            self.obs.dtype != torch.float32
            or self.global_scores.dtype != torch.float32
            or self.obs.device != self.global_scores.device
        ):
            raise ValueError("Expected colocated float32 tensors")
        owner = _index(np.repeat(np.arange(len(ids)), np.diff(off)), self.obs.device)
        checks = (
            torch.isfinite(self.obs).all()
            & torch.isfinite(self.global_scores).all()
            & (self.obs[:, 6] == (self.obs[:, 4] == 0)).all()
            & (self.obs[:, -2:] == self.global_scores[:, :2].flip(1).index_select(0, owner)).all()
        )
        if not checks:
            raise ValueError("Nonfinite or inconsistent physical evidence")
        # Prevent caller mutations of the indexing arrays from misdirecting a later vote.
        for name, array in (
            ("scan_ids", ids.copy()),
            ("rows", rows.copy()),
            ("off", off.copy()),
            ("_keys", keys),
            ("_positions", positions),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @classmethod
    def from_forward(cls, result, meta, *, scan_ids, rows, off, slots):
        obs, g = extract_forward(result, meta, scan_ids=scan_ids, rows=rows, off=off, slots=slots)
        return cls(scan_ids, rows, off, obs, g)

    @classmethod
    def from_pairs(cls, ids, rows, off, obs, global_scores):
        """Recover a grid from a validated transfer tape. Reject inconsistent duplicates."""
        ids, rows = _votes(ids, rows)
        off = _offsets(off, len(ids), len(obs))
        if obs.shape != (off[-1], 2, 16) or global_scores.shape != (len(ids), 2, 4):
            raise ValueError("Expected the paired observation and global axes")
        obs, g = torch.as_tensor(obs), torch.as_tensor(global_scores)
        keys, first, back = np.unique(
            _key(np.repeat(ids, 2), rows.ravel()), return_index=True, return_inverse=True
        )
        length = np.diff(off)[first // 2]
        if not np.array_equal(length[back], np.repeat(np.diff(off), 2)):
            raise ValueError("Different peak counts for a repeated graph")
        packed = np.r_[0, length.cumsum()]
        owner, ordinal = _expand(packed)
        source = first[owner]
        selected = 2 * (off[source // 2] + ordinal) + source % 2
        flat = obs.reshape(-1, 16).index_select(0, _index(selected, obs.device))
        scores = g.reshape(-1, 4).index_select(0, _index(first, g.device))
        repeat = np.flatnonzero(first[back] != np.arange(len(back)))
        if len(repeat):
            group, ordinal = _expand(np.r_[0, length[back[repeat]].cumsum()])
            source = repeat[group]
            old = 2 * (off[source // 2] + ordinal) + source % 2
            new = packed[back[source]] + ordinal
            if not torch.equal(
                g.reshape(-1, 4)[_index(repeat, g.device)], scores[_index(back[repeat], g.device)]
            ) or not torch.equal(
                obs.reshape(-1, 16)[_index(old, obs.device)], flat[_index(new, flat.device)]
            ):
                raise ValueError("Conflicting evidence for a repeated scan and graph")
        return cls(keys["scan"], keys["row"], packed, flat, scores)

    def _lookup(self, ids, rows):
        ids, rows = _votes(ids, rows)
        keys = _key(np.repeat(ids, 2), rows.ravel())
        pos = np.searchsorted(self._keys, keys)
        if np.any(pos >= len(self._keys)) or not np.array_equal(self._keys[pos], keys):
            raise ValueError("Missing scan and molecule key")
        return self._positions[pos].reshape(-1, 2)

    def pair_offsets(self, ids, rows):
        selected = self._lookup(ids, rows)
        return np.r_[0, np.diff(self.off)[selected[:, 0]].cumsum()]

    def pairs(self, ids, rows, *, return_off=False):
        """Rebuild the paired interface without another model or peak match."""
        selected = self._lookup(ids, rows)
        off = np.r_[0, np.diff(self.off)[selected[:, 0]].cumsum()]
        owner, ordinal = _expand(off)
        indices = self.off[selected[owner]] + ordinal[:, None]
        device = self.obs.device
        result = self.obs[_index(indices, device)], self.global_scores[_index(selected, device)]
        return (*result, off) if return_off else result


def within_formula_pairs(scan_ids, rows, formula, *, max_votes=8192):
    """Yield all candidate combinations from the caller's eligible rows, in input orientation.

    Rows with a shared (scan, graph) key enter only once. Group descriptors
    are linear in candidate count. Triangle indices are built one tile at a time.
    """
    ids, rows = _ints(scan_ids, "scan ids"), _ints(rows, "rows")
    formula = np.asarray(formula)
    if max_votes < 1 or formula.shape != ids.shape or formula.dtype.kind not in "iuUS":
        raise ValueError("Expected a formula id for each eligible row and a positive vote block size")
    if (
        formula.dtype.kind in "iu"
        and (formula < 0).any()
        or formula.dtype.kind in "US"
        and not np.all(formula != np.zeros((), formula.dtype))
    ):
        raise ValueError("Missing formula")
    _, first, back = np.unique(_key(ids, rows), return_index=True, return_inverse=True)
    if not np.array_equal(formula[first[back]], formula):
        raise ValueError("A graph appears with two different formulas on one scan")
    if not len(first):
        return
    order = first[np.lexsort((first, formula[first], ids[first]))]
    scans, mols, group = ids[order], rows[order], formula[order]
    boundary = np.r_[0, 1 + np.flatnonzero((scans[1:] != scans[:-1]) | (group[1:] != group[:-1])), len(order)]
    count = np.repeat(boundary[1:], np.diff(boundary)) - np.arange(len(order)) - 1
    start = np.r_[0, count.cumsum()]
    for lo in range(0, start[-1], max_votes):
        edge = np.arange(lo, min(lo + max_votes, start[-1]))
        left = np.searchsorted(start, edge, side="right") - 1
        right = left + 1 + (edge - start[left])
        yield scans[left], np.column_stack((mols[left], mols[right]))


class PhysicalResponse:
    """Frozen V34 physics arm sharing standardized observations and signed pair calls.

    Context is the eight-channel query-only projection in the same selected
    centroid order as the grid. Supply one row per acquisition or the original
    repeated vote layout. Repeated context rows must agree exactly.
    """

    @torch.no_grad()
    def __init__(
        self,
        grid: PhysicalGrid,
        model: ResponseReader,
        normalization,
        scan_ids,
        off,
        context,
        *,
        amp_dtype=torch.bfloat16,
        batch_size=512,
    ):
        if batch_size < 1 or model.training or amp_dtype not in (None, torch.bfloat16):
            raise ValueError("Expected frozen FP32 or BF16 reader and positive batch size")
        device = grid.obs.device
        if next(model.parameters()).device != device or model.embed[0].in_features != 40:
            raise ValueError("Expected a colocated physics-only reader")
        ids = _ints(scan_ids, "query scan ids")
        off = _offsets(off, len(ids), len(context))
        context = torch.as_tensor(context, device=device)
        if (
            context.dtype != torch.float32
            or context.shape != (off[-1], 8)
            or not torch.isfinite(context).all()
        ):
            raise ValueError("Invalid query context")
        keys, first, back = np.unique(ids, return_index=True, return_inverse=True)
        position = np.searchsorted(keys, grid.scan_ids)
        if np.any(position >= len(keys)) or not np.array_equal(keys[position], grid.scan_ids):
            raise ValueError("Missing acquisition context")
        take = first[position]
        lengths = np.diff(off)
        if not np.array_equal(lengths[first[back]], lengths) or not np.array_equal(
            lengths[take], np.diff(grid.off)
        ):
            raise ValueError("Observed and context lengths differ")
        if len(first) < len(ids):
            owner, ordinal = _expand(off)
            restored = off[first[back[owner]]] + ordinal
            if not torch.equal(context, context.index_select(0, _index(restored, device))):
                raise ValueError("Conflicting context for one acquisition")
            compact_off = np.r_[0, lengths[first].cumsum()]
            owner, ordinal = _expand(compact_off)
            context = context.index_select(0, _index(off[first[owner]] + ordinal, device))
            base = compact_off[position]
        else:
            base = off[take]
        mean, scale = (v.to(device) for v in normalization)
        if (
            mean.shape != (16,)
            or scale.shape != (16,)
            or mean.dtype != torch.float32
            or scale.dtype != torch.float32
            or not (torch.isfinite(mean).all() & torch.isfinite(scale).all() & (scale > 0).all())
        ):
            raise ValueError("Unexpected physics normalization")
        dtype = torch.float32 if amp_dtype is None else amp_dtype
        with torch.autocast(device.type, enabled=False):
            features = torch.asinh((torch.asinh(grid.obs) - mean) / scale).to(dtype)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite standardized evidence")
        self.grid = grid
        self.model = model
        self.amp_dtype = amp_dtype
        self.batch_size = batch_size
        self.features = features if len(features) else features.new_zeros((1, 16))
        self.context = context.to(dtype) if len(context) else features.new_zeros((1, 8))
        self.start = _index(grid.off[:-1].copy(), device)
        self.n = _index(np.diff(grid.off), device)
        self.base = _index(base, device)
        self.axis = torch.arange(MAX_PEAKS, device=device)

    @torch.no_grad()
    def score(self, ids, rows) -> Response:
        """Score each unique unordered competition once. Restore requested signs for every head."""
        if self.model.training:
            raise ValueError("Reader left eval mode")
        selected = self.grid._lookup(ids, rows)
        device = self.features.device
        if not len(selected):
            blank = self.features.new_empty((0, MAX_PEAKS), dtype=torch.float32)
            return Response(blank[:, 0], blank, blank, blank)
        reverse = selected[:, 0] > selected[:, 1]
        selected[reverse] = selected[reverse, ::-1]
        keys, back = np.unique(_key(*selected.T), return_inverse=True)
        unique = _index(keys.view(np.int64).reshape(-1, 2), device)
        predictions = []
        with torch.autocast(device.type, enabled=self.amp_dtype is not None, dtype=self.amp_dtype):
            for key in unique.split(self.batch_size):
                n = len(key)
                if n < self.batch_size:
                    key = torch.cat((key, key[:1].expand(self.batch_size - n, -1)))
                left = key[:, 0]
                valid = self.axis < self.n[left, None]
                src = self.start[key][:, None, :] + self.axis[None, :, None]
                query = self.base[left, None] + self.axis
                obs = self.features[src.masked_fill(~valid[..., None], 0)]
                q = self.context[query.masked_fill(~valid, 0)]
                out = self.model(obs, q, valid)
                predictions.append(tuple(t[:n] for t in out))
        order = _index(back, device)
        sign = 1.0 - 2.0 * _index(reverse, device).float()
        margin, *ions = (torch.cat(group).index_select(0, order) for group in zip(*predictions, strict=True))
        return Response(margin * sign, *(t * sign[:, None] for t in ions))

    def within_formula(self, formula, *, max_votes=8192):
        """Stream every unique match on an already selected grid with full attribution."""
        for ids, rows in within_formula_pairs(
            self.grid.scan_ids, self.grid.rows, formula, max_votes=max_votes
        ):
            yield ids, rows, self.score(ids, rows)
