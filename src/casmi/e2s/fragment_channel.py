"""Sparse, mass-aligned peak-to-fragment attention for the shared listwise judge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numba import njit
from torch import nn

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.e2s.explain import PEAK_WIDTH
from casmi.e2s.kpack import ranges
from casmi.forward.data import I_H, I_O, ITEMS, MATCH_ABS, MATCH_PPM, N_CARRIER, N_LOSS, item_table, match_peaks

ATOM_TYPES = len(ELEMENTS)
FRAGMENT_WIDTH = 3 * ATOM_TYPES + 5
ION_WIDTH = 4
H = ELEMENT_INDEX["H"]
STREAMS = {
    "edge_peak": (np.uint16, ()),
    "edge_fragment": (np.int32, ()),
    "ion": (np.float16, (ION_WIDTH,)),
    "fragment": (np.float16, (FRAGMENT_WIDTH,)),
}


@njit(cache=True)
def _in_fragment(lo, hi, atom):
    word = lo if atom < 64 else hi
    return (word >> np.uint64(atom % 64)) & np.uint64(1) != 0


@njit(cache=True)
def fragment_features(formulas, masses, frag_formula, low, high, cuts, cut_bonds, bonds, bond_feat, atoms):
    """Encode retained composition and the endpoints/bond types at the actual cuts."""
    out = np.zeros((len(frag_formula), FRAGMENT_WIDTH), np.float32)
    for f, formula in enumerate(frag_formula):
        composition = formulas[formula]
        heavy = composition.sum() - composition[H]
        scale = np.sqrt(max(1, heavy))
        for i in range(ATOM_TYPES):
            out[f, i] = composition[i] / scale
        for c in range(cuts[f]):
            bond = cut_bonds[f, c]
            a, b = bonds[bond]
            if not _in_fragment(low[f], high[f], a):
                a, b = b, a
            out[f, ATOM_TYPES + atoms[a, 0]] += 1 / cuts[f]
            out[f, 2 * ATOM_TYPES + atoms[b, 0]] += 1 / cuts[f]
            out[f, 3 * ATOM_TYPES + 3] += bond_feat[bond, 0] / (4 * cuts[f])
            out[f, 3 * ATOM_TYPES + 4] += bond_feat[bond, 2] / cuts[f]
        out[f, 3 * ATOM_TYPES] = heavy / max(1, len(atoms))
        out[f, 3 * ATOM_TYPES + 1] = cuts[f] / 3
        out[f, 3 * ATOM_TYPES + 2] = np.log1p(masses[formula]) / 7
    return out


@njit(cache=True)
def expand_fragments(peak, item, errors, mz, formula_off, by_formula):
    """Expand the native peak↔ion matches to their actual fragment alternatives."""
    n = 0
    for i in item:
        formula = i // ITEMS
        n += formula_off[formula + 1] - formula_off[formula]
    peak_id = np.empty(n, np.uint16)
    fragment = np.empty(n, np.int32)
    attrs = np.empty((n, ION_WIDTH), np.float32)
    a = 0
    for k, i in enumerate(item):
        p, formula, ion = peak[k], i // ITEMS, i % ITEMS
        h, water = divmod(ion // N_CARRIER, N_LOSS)
        tol = max(MATCH_ABS, mz[p] * MATCH_PPM * 1e-6)
        for j in range(formula_off[formula], formula_off[formula + 1]):
            peak_id[a], fragment[a] = p, by_formula[j]
            attrs[a, 0] = (h - 3) / 3
            attrs[a, 1] = water / (N_LOSS - 1)
            attrs[a, 2] = ion % N_CARRIER
            attrs[a, 3] = errors[k] / tol
            a += 1
    return peak_id, fragment, attrs


class FragmentGraph:
    """One registered drawing, reused across requested acquisitions."""

    def __init__(self, store, row):
        self.formulas, self.masses = store.formula_table(row)
        self.low, self.high, self.cuts, self.cut_bonds, formula = store.fragments(row)
        self.formula = formula
        self.bonds, self.bond_feat = store.bond_arrays(row)
        self.atoms = store.atoms(row)
        self.by_formula = np.argsort(formula, kind="stable").astype(np.int32)
        self.formula_off = np.r_[0, np.cumsum(np.bincount(formula, minlength=len(self.formulas)))]
        self.mass_order = np.argsort(self.masses)
        self.ions = {}

    def features(self, ids):
        return fragment_features(self.formulas, self.masses, self.formula[ids], self.low[ids], self.high[ids],
                                 self.cuts[ids], self.cut_bonds[ids], self.bonds, self.bond_feat, self.atoms)

    def match(self, mz, precursor, charge, carrier_mass, carrier_h):
        carrier = None if np.isnan(carrier_mass) else carrier_mass
        key = (charge, carrier, carrier_h)
        if key not in self.ions:
            self.ions[key] = item_table(self.masses, self.formulas[:, I_H], self.formulas[:, I_O],
                                       charge, carrier_mass, carrier_h, N_LOSS - 1)
        mass, valid = self.ions[key]
        maximum = precursor + max(precursor * MATCH_PPM * 1e-6, MATCH_ABS)
        peak, item, error = match_peaks(mass, valid & (mass <= maximum), self.masses, self.mass_order,
                                       mz, MATCH_PPM, MATCH_ABS)
        return expand_fragments(peak, item, error, mz, self.formula_off, self.by_formula)


@dataclass
class FragmentBank:
    """Read-only ragged data for one ordered c2 pair table.

    pair → view → edges, where a view is one physical (drawing, observed scan).
    Query peaks and fragment features have their own shared storage. An absent
    view is -1 in pair_view. Edges refer to a local peak and a global fragment.
    """

    pair_off: np.ndarray
    pair_view: np.ndarray
    view_scan: np.ndarray
    view_quality: np.ndarray
    scan_off: np.ndarray
    query: np.ndarray
    weight: np.ndarray
    edge_off: np.ndarray
    edge_peak: np.ndarray
    edge_fragment: np.ndarray
    ion: np.ndarray
    fragment: np.ndarray
    view_spectrum_row: np.ndarray | None = None
    peak_mz: np.ndarray | None = None
    pair_qid: np.ndarray | None = None

    @classmethod
    def open(cls, root: Path):
        data = {name: np.load(root / f"{name}.npy", mmap_mode="r") for name in cls.__dataclass_fields__
                if name not in STREAMS and name not in ("view_spectrum_row", "peak_mz", "pair_qid")}
        for name, (dtype, stride) in STREAMS.items():
            path = root / f"{name}.bin"
            items, spill = divmod(path.stat().st_size, np.dtype(dtype).itemsize * np.prod(stride, dtype=np.int64))
            if spill:
                raise ValueError(f"Incomplete fragment bank column: {path}")
            shape = (items, *stride)
            data[name] = np.memmap(path, dtype=dtype, mode="r", shape=shape) if items else np.empty(shape, dtype)
        import polars as pl

        views = pl.read_parquet(root / "views.parquet", columns=["view", "spectrum_row"])
        if not np.array_equal(views["view"].to_numpy(), np.arange(views.height)):
            raise ValueError("Physical scan witness is not in fragment view order")
        data["view_spectrum_row"] = views["spectrum_row"].to_numpy()
        mz_path = root / "peak_mz.npy"
        if mz_path.exists():
            data["peak_mz"] = np.load(mz_path, mmap_mode="r")
        result = cls(**data)
        result.validate()
        return result

    def validate(self):
        for off, size in ((self.pair_off, len(self.pair_view)),
                          (self.scan_off, len(self.query)),
                          (self.edge_off, len(self.edge_peak))):
            if not len(off) or off[0] != 0 or off[-1] != size or (off[1:] < off[:-1]).any():
                raise ValueError("Inconsistent fragment bank offsets")
        if not (
            len(self.query) == len(self.weight)
            and len(self.view_scan) == len(self.view_quality) == len(self.edge_off) - 1
            and len(self.edge_peak) == len(self.edge_fragment) == len(self.ion)
            and self.query.shape[1:] == (PEAK_WIDTH,)
        ):
            raise ValueError("Fragment bank column lengths differ")
        if self.view_spectrum_row is not None and len(self.view_spectrum_row) != len(self.view_scan):
            raise ValueError("Physical scan witness has a different view count")
        if self.peak_mz is not None and len(self.peak_mz) != len(self.query):
            raise ValueError("Physical m/z witness has a different peak count")
        if len(self.pair_view) and (self.pair_view.min() < -1 or self.pair_view.max() >= len(self.view_scan)):
            raise ValueError("Fragment bank has an invalid physical view")
        if len(self.view_scan) and (self.view_scan.min() < 0 or self.view_scan.max() >= len(self.scan_off) - 1):
            raise ValueError("Fragment bank has an invalid scan reference")

    def peak_mask(self, cap):
        """Keep the strongest nonprecursor peaks on the stored scan basis."""
        if cap < 1:
            raise ValueError("Peak cap must be positive")
        keep = np.ones(len(self.weight), dtype=bool)
        for scan in np.flatnonzero(np.diff(self.scan_off) > cap):
            lo, hi = self.scan_off[scan:scan + 2]
            order = np.argsort(-self.weight[lo:hi], kind="stable")
            keep[lo + order[cap:]] = False
        return keep

    def gather(self, pairs, *, shuffle_alignment=False, peak_keys=False, candidate_cells=False, peak_mask=None):
        at, n = ranges(self.pair_off, pairs)
        present = self.pair_view[at] >= 0
        pair = np.repeat(np.arange(len(pairs)), n)[present]
        views, back = np.unique(self.pair_view[at][present], return_inverse=True)
        peaks, pn = ranges(self.scan_off, self.view_scan[views])
        edges, en = ranges(self.edge_off, views)
        starts = np.cumsum(pn) - pn
        local_peak = self.edge_peak[edges]
        if shuffle_alignment:
            # Same nonzero cycle for every candidate on a scan. Complete alternative sets
            # move together; graph features, ion attributes and edge counts are retained.
            size = np.repeat(pn, en)
            local_peak = (local_peak + size // 2) % size
        edge_peak = np.repeat(starts, en) + local_peak
        peak_view = np.repeat(np.arange(len(views)), pn)
        peak_index = np.arange(len(peaks)) - starts[peak_view] if peak_keys else None
        if peak_mask is not None:
            keep = peak_mask[peaks]
            keep_edge = keep[edge_peak]
            edge_peak = (np.cumsum(keep) - 1)[edge_peak[keep_edge]]
            edges = edges[keep_edge]
            peaks, peak_view = peaks[keep], peak_view[keep]
            pn = np.bincount(peak_view, minlength=len(views))
            if peak_keys:
                peak_index = peak_index[keep]
        fragment, ei = np.unique(self.edge_fragment[edges], return_inverse=True)
        packet = {
            "query": self.query[peaks], "weight": self.weight[peaks],
            "fragment": self.fragment[fragment], "ion": self.ion[edges],
            "edge_peak": edge_peak, "edge_fragment": ei,
            "peak_view": peak_view, "view_pair": back, "pair": pair,
            "n_views": len(views), "requested": n, "quality": self.view_quality[views][back],
        }
        if peak_keys:
            if self.view_spectrum_row is None:
                raise ValueError("Per-peak features require the physical view witness")
            packet["spectrum_row"] = self.view_spectrum_row[views]
            packet["peak_index"] = peak_index
            if self.peak_mz is not None:
                packet["peak_mz"] = self.peak_mz[peaks]
        if candidate_cells:
            if self.pair_qid is None:
                raise ValueError("Candidate-axis evidence needs the bank's bound list identities")
            scan = self.view_scan[views[back]]
            if len(np.unique(pair * (len(self.scan_off) - 1) + scan)) != len(pair):
                raise ValueError("A candidate lists the same physical scan more than once")
            cell, length = ranges(np.r_[0, np.cumsum(pn)], back)
            link = np.repeat(np.arange(len(back)), length)
            _, local_query = np.unique(self.pair_qid[pairs], return_inverse=True)
            group = local_query[pair[link]] * len(self.query) + peaks[cell]
            _, group = np.unique(group, return_inverse=True)
            packet.update(cell_peak=cell, cell_link=link, cell_group=group,
                          n_cell_groups=int(group.max()) + 1 if len(group) else 0)
        return packet


@dataclass
class PeakFragmentFeatures:
    """Differentiable features in deduplicated physical-view order.

    pair[i] is a position in the supplied batch of host IDs, and view_pair[i]
    is the linked index in this packet's distinct physical views. For each peak
    j, spectrum_row[peak_view[j]] and peak_index[j] identify the ordered
    nonprecursor peak on the bank's uncapped scan basis. Capping can leave
    gaps in these ordinals.
    Missing views have no link. The same encoded view can serve several
    pairs without duplicating its hidden features.
    """

    hidden: torch.Tensor
    query: torch.Tensor
    weight: torch.Tensor
    peak_view: torch.Tensor
    peak_index: torch.Tensor
    spectrum_row: torch.Tensor
    pair: torch.Tensor
    view_pair: torch.Tensor
    requested: torch.Tensor
    quality: torch.Tensor
    peak_mz: torch.Tensor | None
    explained: torch.Tensor


class FragmentChannel(nn.Module):
    """Pooled Judge channel with optional per-scan cap on stored nonprecursor peaks.

    A cap preserves the retained peaks' original weights and physical ordinals.
    """

    def __init__(self, bank: FragmentBank, d=64, heads=4, *, shuffle_alignment=False, max_peaks=None):
        super().__init__()
        if d < 1 or heads < 1 or d % heads:
            raise ValueError("The fragment latent must divide evenly across attention heads")
        if max_peaks is not None and (type(max_peaks) is not int or max_peaks < 1):
            raise ValueError("max_peaks must be a positive integer or None")
        self.d, self.heads = d, heads
        self.shuffle_alignment = shuffle_alignment
        self.max_peaks = max_peaks
        self.width = d + 2
        self.peak = nn.Linear(PEAK_WIDTH, d)
        self.node = nn.Sequential(nn.Linear(FRAGMENT_WIDTH, d), nn.SiLU(), nn.Linear(d, 2 * d))
        self.edge = nn.Linear(ION_WIDTH, 2 * d, bias=False)
        self.update = nn.Linear(2 * d, d)
        self.use_bank(bank)
        self.sources = {}

    @staticmethod
    def _binding(root, keys):
        import json
        import polars as pl

        from casmi.receipt import file_digest

        receipt = json.loads((root / "build.json").read_text())
        table = pl.read_parquet(root / "pairs.parquet")
        if receipt["keys"] != file_digest(root / "pairs.parquet") or receipt["pairs"] != table.height:
            raise ValueError("Fragment bank pair identity binding changed")
        if any(file_digest(root / name) != identity for name, identity in receipt.get("peak_basis", {}).items()):
            raise ValueError("Fragment bank physical peak basis changed")
        bank = FragmentBank.open(root)
        bank.pair_qid = table["qid"].to_numpy()
        if len(bank.pair_off) != table.height + 1:
            raise ValueError("Fragment bank pair offsets do not match its key table")
        row = keys.select("qid", "drawing_id").join(
            table.with_row_index("bank_row"), on=["qid", "drawing_id"], how="left",
            validate="m:1", maintain_order="left"
        )["bank_row"]
        if row.null_count():
            raise ValueError("Requested c2 drawing/bag is not bound in the fragment bank")
        return bank, row.to_numpy()

    @classmethod
    def of(cls, root, keys, d=64, heads=4, *, shuffle_alignment=False, max_peaks=None):
        """Bind bank rows to exact c2 pair identities, even when table order differs."""
        bank, row = cls._binding(root, keys)
        channel = cls(bank, d, heads, shuffle_alignment=shuffle_alignment, max_peaks=max_peaks)
        channel.pair_row = row
        return channel

    def bind_source(self, name, root, keys):
        """Register another roster whose pair IDs occupy their own local namespace."""
        self.sources[name] = self._binding(root, keys)

    def use_source(self, name):
        """Select that roster before the next listwise judge call."""
        self.use_bank(*self.sources[name])

    def use_bank(self, bank, pair_row=None):
        """Select a bank and its optional host-ID-to-bank-row mapping."""
        self.bank, self.pair_row = bank, pair_row
        cap = self.max_peaks
        self.peak_mask = bank.peak_mask(cap) if cap is not None and (np.diff(bank.scan_off) > cap).any() else None

    def _packet(self, ids, device, *, peak_keys, candidate_cells=False):
        if ids.device.type != "cpu":
            raise ValueError("FragmentChannel needs host pair IDs")
        rows = ids.numpy()
        packet = self.bank.gather(rows if self.pair_row is None else self.pair_row[rows],
                                  shuffle_alignment=self.shuffle_alignment, peak_keys=peak_keys,
                                  candidate_cells=candidate_cells, peak_mask=self.peak_mask)
        n_views = packet.pop("n_views")
        n_cell_groups = packet.pop("n_cell_groups", None)
        values = {}
        for k, x in packet.items():
            # Native m/z coordinates are a witness, not an input to the learned projection.
            y = torch.from_numpy(x).to(device=device)
            values[k] = y if k == "peak_mz" else (y.float() if np.issubdtype(x.dtype, np.floating) else y.long())
        if n_cell_groups is not None:
            values["n_cell_groups"] = n_cell_groups
        return values, n_views

    def peak_features(self, ids, hidden) -> PeakFragmentFeatures:
        """Shared attention head input before any intensity or candidate pooling."""
        p, n_views = self._packet(ids, hidden.device, peak_keys=True)
        features = self.encode_peaks(p) if n_views else hidden.new_empty((0, self.d))
        return PeakFragmentFeatures(
            features, p["query"], p["weight"], p["peak_view"], p["peak_index"], p["spectrum_row"],
            p["pair"], p["view_pair"], p["requested"], p["quality"], p.get("peak_mz"),
            self.explained(p),
        )

    def forward(self, ids, hidden):
        p, n_views = self._packet(ids, hidden.device, peak_keys=False)
        if not n_views:
            return hidden.new_zeros((len(ids), self.width))
        return self.encode(p, len(ids), n_views)

    def attend(self, q, fragment, ion, peak, frag):
        """Factor linear ion K/V projections outside the expanded edge axis."""
        h, w = self.heads, self.d // self.heads
        k, v = self.node(fragment).reshape(-1, 2, h, w).unbind(1)
        wk, wv = self.edge.weight.reshape(2, h, w, ION_WIDTH).unbind(0)
        qh = q.reshape(-1, h, w)
        # qᵀWk i is evaluated in ion space. Wv can be applied after the weighted sum.
        ion_query = torch.einsum("phd,hdi->phi", qh, wk)
        logit = ((qh[peak] * k[frag]).sum(-1) + (ion_query[peak] * ion[:, None, :]).sum(-1)) / w**.5
        logit = logit.float()
        top = logit.new_zeros((len(q), h)).scatter_reduce(
            0, peak[:, None].expand(-1, h), logit.detach(), "amax")
        mass = (logit - top[peak]).exp()
        norm = (-top).exp().index_add(0, peak, mass)
        weight = (mass / norm[peak])[:, :, None]
        base = logit.new_zeros((len(q), h, w)).index_add_(0, peak, v[frag].float() * weight)
        edge = logit.new_zeros((len(q), h, ION_WIDTH)).index_add_(0, peak, ion[:, None, :].float() * weight)
        return (base + torch.einsum("phi,hdi->phd", edge, wv.float())).reshape(-1, self.d)

    def encode_peaks(self, p):
        q = self.peak(p["query"])
        context = self.attend(q, p["fragment"], p["ion"], p["edge_peak"], p["edge_fragment"])
        zero = torch.zeros_like(context)
        # Preserve query context for compatibility while keeping unmatched peaks neutral.
        update = torch.nn.functional.silu(self.update(torch.cat([q, context], dim=1)))
        null = torch.nn.functional.silu(self.update(torch.cat([q, zero], dim=1)))
        return update - null

    def encode(self, p, pairs, n_views):
        explained = self.encode_peaks(p)
        view = explained.new_zeros((n_views, self.d)).index_add_(0, p["peak_view"], explained * p["weight"][:, None])
        return self.pool_views(view[p["view_pair"]], p, pairs)

    @staticmethod
    def explained(packet):
        return torch.zeros_like(packet["weight"], dtype=torch.bool).index_fill_(0, packet["edge_peak"], True)

    def pool_views(self, view, p, pairs):
        by_pair = view.new_zeros((pairs, self.d)).index_add_(0, p["pair"], view)
        present = view.new_zeros(pairs).index_add_(0, p["pair"], view.new_ones(len(p["pair"])))
        quality = view.new_zeros(pairs).index_add_(0, p["pair"], p["quality"])
        count = present.clamp(min=1)
        return torch.cat([by_pair / count[:, None],
                          (present / p["requested"].clamp(min=1))[:, None],
                          (quality / count)[:, None]], dim=1)


class PeakAxisChannel(FragmentChannel):
    """Use per-peak peer context before pooling a list's physical evidence."""

    def __init__(self, bank, d=64, heads=4, *, shuffle_alignment=False, across_candidates=False, max_peaks=None):
        super().__init__(bank, d, heads, shuffle_alignment=shuffle_alignment, max_peaks=max_peaks)
        self.across_candidates = across_candidates
        self.axis_key = nn.Linear(d, heads)
        self.axis_value = nn.Linear(d, d, bias=False)
        self.axis_output = nn.Linear(d, d, bias=False)

    def peer_cells(self, hidden, explained, group, groups):
        # A zero-support physical cell participates in the comparison but adds
        # no evidence. Missing acquisitions never form cells.
        weight = self.axis_key(hidden).float().sigmoid() * explained[:, None]
        value = self.axis_value(hidden).float().reshape(-1, self.heads, self.d // self.heads)
        local = value * weight[:, :, None]
        if not self.across_candidates:
            return local.flatten(1)
        total = local.new_zeros((groups, *local.shape[1:])).index_add_(0, group, local)
        mass = weight.new_zeros((groups, self.heads)).index_add_(0, group, weight)
        peer = (total[group] - local) / (1 + (mass[group] - weight).clamp_min(0))[:, :, None]
        available = weight.new_zeros(groups).index_add_(0, group, torch.ones_like(weight[:, 0]))
        support = weight.new_zeros(groups).index_add_(0, group, explained.to(weight.dtype))
        rarity = torch.log1p(available) - torch.log1p(support)
        return (local - peer).flatten(1) * (1 + rarity[group, None])

    def forward(self, ids, hidden):
        p, n_views = self._packet(ids, hidden.device, peak_keys=False, candidate_cells=True)
        if not n_views:
            return hidden.new_zeros((len(ids), self.width))
        peak = p["cell_peak"]
        features = self.encode_peaks(p)[peak]
        contrast = self.peer_cells(features, self.explained(p)[peak], p["cell_group"], p["n_cell_groups"])
        mixed = features + self.axis_output(contrast)
        view = mixed.new_zeros((len(p["pair"]), self.d)).index_add_(
            0, p["cell_link"], mixed * p["weight"][peak, None],
        )
        return self.pool_views(view, p, len(ids))
