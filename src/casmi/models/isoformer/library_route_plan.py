"""CPU-staged library support, bound to native edges at contraction time."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from numba import njit

from casmi.chem import ELEMENT_MASSES
from casmi.isoformer.library_topology import aligned_site_weights
from casmi.kernels.gather import segment_pool
from casmi.omni.contracts import units

if TYPE_CHECKING:
    from casmi.isoformer.data import PrecomputedBagCPU
    from casmi.isoformer.library import LibraryEvidence
    from casmi.omni.contracts import OmniShape

_ELEMENT_MASS = torch.tensor(ELEMENT_MASSES, dtype=torch.float32)


class NativeRoutePlan(NamedTuple):
    """Retained-peak keys and formula CSR for a single finalized native batch.

    Each supported peak owns an instance peak ID and references its candidate's
    CSR span. Each formula row owns its contiguous drawn fragment slots, in
    native fragment order. All emitted columns and isotopes of a formula share
    those slots. Lattice rows and unsupported peaks carry no route evidence.
    """

    selected: torch.Tensor   # flattened retained (bag, candidate, peak) positions
    peak: torch.Tensor       # corresponding native instance peak IDs
    candidate: torch.Tensor  # batch molecule IDs, for checking collated candidate order
    start: torch.Tensor      # start and end of each selected peak's formula span
    end: torch.Tensor
    formula: torch.Tensor    # sorted, global native formula indices within each span
    frag_off: torch.Tensor   # row to drawn fragment span
    frag_slot: torch.Tensor  # physical fragment slots in the expanded graph layout
    fraction: torch.Tensor   # complete core and modified route-event fractions
    invariant: torch.Tensor  # guarded fixed spectral weights per selected peak and signed site
    displaced: torch.Tensor

    @property
    def active_count(self) -> int:
        return self.selected.numel()

    def to(self, device: torch.device) -> NativeRoutePlan:
        if not self.active_count:
            return self
        # The learned-route extension can request the signed fragment CSR.
        # Uniform-route contraction only needs the pre-averaged fractions.
        return NativeRoutePlan(*(
            t if name in ("frag_off", "frag_slot") else t.to(device, non_blocking=True)
            for name, t in zip(self._fields, self, strict=True)
        ))

    def pin_memory(self) -> NativeRoutePlan:
        return NativeRoutePlan(*(
            t if name in ("frag_off", "frag_slot") else t.pin_memory()
            for name, t in zip(self._fields, self, strict=True)
        )) if self.active_count else self


def _prefix(count: np.ndarray) -> np.ndarray:
    return np.r_[0, count.cumsum(dtype=np.int64)]


@njit(cache=True, nogil=True)
def _pack_formula_routes(
    molecules, bags, candidates, f_start, u_start, slot0, local_formula, lo, hi,
    site_core, site_modified, site_valid,
):
    """Count and stably group native fragment slots using one molecule's scratch."""
    width = site_valid.shape[-1]
    n_molecules = len(f_start) - 1
    max_formulas = 0
    n_fragments = 0
    for m in molecules:
        if not 0 <= m < n_molecules:
            raise ValueError("signed route candidate is outside the native molecule buffer")
        a, z = f_start[m], f_start[m + 1]
        if not 0 <= a <= z <= min(len(local_formula), len(lo), len(hi)):
            raise ValueError("drawn fragment span is outside its native molecule buffer")
        n_fragments += z - a
        max_formulas = max(max_formulas, u_start[m + 1] - u_start[m])

    # Size the result by the supported formulas, including none for an empty draw.
    starts = np.zeros(len(molecules) + 1, np.int64)
    seen = np.full(max_formulas, -1, np.int64)
    for i, m in enumerate(molecules):
        n_local = u_start[m + 1] - u_start[m]
        a, z = f_start[m], f_start[m + 1]
        supported = 0
        for f in range(a, z):
            form = local_formula[f]
            if not 0 <= form < n_local:
                raise ValueError("drawn fragment references a formula outside its native molecule")
            if seen[form] != i:
                seen[form] = i
                supported += 1
        starts[i + 1] = starts[i] + supported

    formulas = np.empty(starts[-1], np.int64)
    fractions = np.empty((starts[-1], 2 * width), np.float32)
    frag_off = np.zeros(starts[-1] + 1, np.int64)
    slots = np.empty(n_fragments, np.int64)
    counts = np.empty(max_formulas, np.int32)
    cursor = np.empty(max_formulas, np.int64)
    hits = np.empty((max_formulas, 2 * width), np.int32)
    valid_slots = np.empty(width, np.int64)
    for i, m in enumerate(molecules):
        if starts[i] == starts[i + 1]:
            continue
        a, z = f_start[m], f_start[m + 1]
        n_local = u_start[m + 1] - u_start[m]
        counts[:n_local] = 0
        hits[:n_local] = 0
        q, k = bags[i], candidates[i]
        n_valid = 0
        for s in range(width):
            if site_valid[q, k, s]:
                valid_slots[n_valid] = s
                n_valid += 1
        for f in range(a, z):
            form = local_formula[f]
            counts[form] += 1
            word0, word1 = lo[f], hi[f]
            if word0 == 0 and word1 == 0:
                continue
            for active in range(n_valid):
                s = valid_slots[active]
                core = site_core[q, k, s]
                modified = site_modified[q, k, s]
                hits[form, s] += (word0 & ~core[0]) == 0 and (word1 & ~core[1]) == 0
                hits[form, width + s] += (word0 & modified[0]) != 0 or (word1 & modified[1]) != 0

        row = starts[i]
        for form in range(n_local):
            count = counts[form]
            if count:
                formulas[row] = u_start[m] + form
                cursor[form] = frag_off[row]
                frag_off[row + 1] = frag_off[row] + count
                for s in range(2 * width):
                    fractions[row, s] = np.float32(hits[form, s]) / np.float32(count)
                row += 1
        for f in range(a, z):
            form = local_formula[f]
            slots[cursor[form]] = slot0[m] + f - a
            cursor[form] += 1
    return starts, formulas, frag_off, slots, fractions


@torch.no_grad()
def stage_native_routes(
    v: dict[str, torch.Tensor], shape: OmniShape, pre: PrecomputedBagCPU, evidence: LibraryEvidence,
    *, instance_edges: np.ndarray | None = None,
) -> NativeRoutePlan:
    """Stage the signed route relation from this batch's final augmented peak layout."""
    valid = evidence.mcs_valid
    if valid is None:
        raise ValueError("native library route staging requires signed site masks")
    width = valid.shape[-1]
    empty = torch.empty(0, dtype=torch.int64)
    zero = torch.empty((0, width), dtype=torch.float32)
    no_fractions = torch.empty((0, 2 * width), dtype=torch.float32)
    empty_plan = NativeRoutePlan(empty, empty, empty, empty, empty, empty, empty, empty, no_fractions, zero, zero)
    if not bool(valid.any()):
        return empty_plan
    if not pre.n_inst:
        return empty_plan
    if instance_edges is not None:
        if instance_edges.shape != (pre.n_inst,):
            raise ValueError("counted native edges do not cover the collated instances")
        if not instance_edges.any():
            return empty_plan

    u = units(v, shape)
    b, c = valid.shape[:2]
    p = pre.bag_valid.shape[-1]
    keep = u.live.reshape(b, c)
    aligned = aligned_site_weights(evidence, pre.bag_valid, keep, _ELEMENT_MASS)
    measured = ((aligned.invariant > 0) | (aligned.displaced > 0)).any(-1).numpy()
    query, candidate, retained = np.nonzero(measured)
    if not len(query):
        return empty_plan

    cell = query * c + candidate
    scan = pre.scan_slot.gather(1, pre.bag_scan_idx).numpy()[query, retained]
    if pre.cell_slot_inst is not None:
        instance = pre.cell_slot_inst.numpy()[cell, scan]
    else:
        # This is the same cell/spectrum join as build_peak_bag, including its
        # last-write rule. The index scales with live instances.
        i_cell = v["i_cell"][:pre.n_inst].numpy().astype(np.int64)
        i_scan = v["i_spec"][:pre.n_inst].numpy()
        packed = i_cell * shape.uspectra + i_scan
        order = np.argsort(packed, kind="stable")
        requested = cell * shape.uspectra + scan
        sorted_pair = packed[order]
        found = np.searchsorted(sorted_pair, requested, side="right") - 1
        instance = np.where((found >= 0) & (sorted_pair[found] == requested), order[found], -1)

    has_instance = instance >= 0
    if instance_edges is not None:
        has_instance &= instance_edges[instance] > 0
    if not has_instance.any():
        return empty_plan
    query, candidate, retained, cell, instance = (
        field[has_instance] for field in (query, candidate, retained, cell, instance)
    )
    scan_count = v["s_peaks"].numpy()[v["i_spec"][:pre.n_inst].numpy()]
    local = pre.bag_local_pos.numpy()[query, retained]
    if ((local < 0) | (local >= scan_count[instance])).any():
        raise ValueError("signed route peak is outside its retained native spectrum")
    peak = _prefix(scan_count)[instance] + local
    if len(np.unique(peak)) != len(peak):
        raise ValueError("signed route peaks must own distinct native instances and peak positions")

    mol = u.mol[:, None, :].expand(u.live.shape).reshape(b, c).numpy()[query, candidate]
    if (mol != v["i_mol"].numpy()[instance]).any():
        raise ValueError("signed route candidate disagrees with its native scan instance")
    f_start = _prefix(v["m_frags"].numpy()[:int(v["n"][0])])
    u_start = _prefix(v["m_formulas"].numpy()[:int(v["n"][0])])
    _, first, owner = np.unique(cell, return_index=True, return_inverse=True)
    starts, formulas, frag_off, slots, fractions = _pack_formula_routes(
        mol[first], query[first], candidate[first], f_start, u_start, v["m_slot0"].numpy(),
        v["frag_formula"].numpy(), v["frag_lo"].numpy(), v["frag_hi"].numpy(),
        aligned.core.numpy(), aligned.modified.numpy(), aligned.pair_valid.numpy(),
    )
    support = starts[owner] < starts[owner + 1]
    if not support.any():
        return empty_plan
    q, k, pos = query[support], candidate[support], retained[support]
    return NativeRoutePlan(
        torch.from_numpy(cell[support] * p + pos),
        torch.from_numpy(peak[support]),
        torch.from_numpy(mol[support]),
        torch.from_numpy(starts[owner[support]]),
        torch.from_numpy(starts[owner[support] + 1]),
        torch.from_numpy(formulas),
        torch.from_numpy(frag_off),
        torch.from_numpy(slots),
        torch.from_numpy(fractions),
        aligned.invariant[q, k, pos],
        aligned.displaced[q, k, pos],
    )



def assert_route_layout(
    plan: NativeRoutePlan, inst_peak: torch.Tensor, cand_mol: torch.Tensor,
    peak_valid: torch.Tensor, cand_valid: torch.Tensor,
) -> None:
    """Reject use against a different retained/candidate layout before contraction."""
    if not plan.active_count:
        return
    _, c, p = inst_peak.shape
    position = plan.selected
    cell = position // p
    valid = peak_valid.flatten()[(cell // c) * p + position % p] & cand_valid.flatten()[cell]
    peaks = inst_peak.flatten()[position] == plan.peak
    molecules = cand_mol.flatten()[cell] == plan.candidate
    torch._assert_async((valid & peaks & molecules).all(), "stale signed library route layout")


def _contract_cpu(
    dead: torch.Tensor, table_row: torch.Tensor, pi: torch.Tensor, plan: NativeRoutePlan,
) -> torch.Tensor:
    """Sequential reference for the independent native edge spans."""
    outputs = []
    for p, a, z in zip(plan.peak, plan.start, plan.end, strict=True):
        left = torch.searchsorted(dead, p)
        right = torch.searchsorted(dead, p, right=True)
        keys = plan.formula[a:z]
        row = table_row[left:right]
        found = torch.searchsorted(keys, row).clamp_max(len(keys) - 1)
        fraction = plan.fraction[a + found] * (keys[found] == row)[:, None]
        outputs.append((pi[left:right, None] * fraction).sum(0))
    return torch.stack(outputs)


def staged_site_features(
    dead: torch.Tensor, table_row: torch.Tensor, pi: torch.Tensor, plan: NativeRoutePlan,
    *, bags: int, candidates: int, peaks: int, live_pi: bool,
) -> torch.Tensor:
    """Use fixed CPU spans and exact emitted keys, with live item probabilities."""
    if not plan.active_count:
        return pi.new_zeros((bags, candidates, 4))
    p = pi.float() if live_pi else pi.detach().float()
    if p.is_cuda:
        from casmi.isoformer.route_kernel import contract_routes
        summed = contract_routes(dead, table_row, p, plan.peak, plan.start, plan.end, plan.formula, plan.fraction)
    else:
        summed = _contract_cpu(dead, table_row, p, plan)
    core, modified = summed.chunk(2, dim=-1)
    features = torch.stack((
        (plan.invariant * core).sum(-1),
        (plan.invariant * modified).sum(-1),
        (plan.displaced * modified).sum(-1),
        (plan.displaced * core).sum(-1),
    ), dim=-1)
    return segment_pool(features, plan.selected // peaks, bags * candidates, presorted=True).reshape(
        bags, candidates, 4,
    )
