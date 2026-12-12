"""Resident F0 wire packing for an already planned set of drawing–scan pairs.

Project each distinct drawing with F0's fragment cap and stable formula order.
A bucket descriptor indexes the resident drawing and spectrum columns. The
caller owns the batch schedule and must reject overflows before scoring.
"""

import numpy as np
import torch

from casmi.e2s.gpumatch import columns, item_mz, match, segments
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.resident import ResidentSpectra, _upload
from casmi.one import fdata
from casmi.one.fread_runtime import SortedRecords

# name, record attribute, storage type
FIELDS = (
    (("element", "element", np.int8), ("node", "node", np.int8)),
    (("bonds", "bonds", np.int8), ("order", "order", np.int8)),
    (("frag_lo", "lo", np.uint64), ("frag_hi", "hi", np.uint64),
     ("frag_cuts", "cuts", np.int8), ("cut_in", "cut_in", np.int8),
     ("cut_out", "cut_out", np.int8), ("frag_u", "frag_u", np.int16)),
    (("u_mass", "u_mass", np.float64), ("u_h", "u_h", np.int16),
     ("u_o", "u_o", np.int16), ("u_formula", "u_formula", np.int16)),
)


def project(store, rows: np.ndarray, caps: np.ndarray) -> tuple[tuple[np.ndarray, ...], dict[str, np.ndarray]]:
    """Read only the listed drawings in store order, with F0's exact cap and mass ordering."""
    caps = np.asarray(caps)
    if not len(rows) or len(rows) != len(caps):
        raise ValueError("resident staging needs one fragment cap per drawing")
    if (caps < 1).any() or (caps > np.iinfo(np.int16).max).any():
        raise ValueError("resident fragment caps are outside the wire range")
    sorted_records = SortedRecords(store)
    batches = []
    for start in range(0, len(rows), 256):
        stop = min(start + 256, len(rows))
        batch = [fdata.record(sorted_records, int(row), int(cap))
                 for row, cap in zip(rows[start:stop], caps[start:stop], strict=True)]
        if any(record is None for record in batch):
            raise ValueError("resident staging needs the reader's supported drawing IDs")
        if any(len(record.element) > 128 for record in batch):
            raise ValueError("resident atom indices are outside the wire range")
        values = {
            "formula": np.stack([r.formula for r in batch], dtype=np.int16),
            "charge": np.array([r.charge for r in batch], dtype=np.int16),
        }
        lengths = []
        for fields in FIELDS:
            first = fields[0][1]
            lengths.append(np.array([len(getattr(r, first)) for r in batch], dtype=np.int64))
            for name, key, dtype in fields:
                values[name] = np.concatenate([getattr(r, key) for r in batch], dtype=dtype, casting="unsafe")
        batches.append((lengths, values))
    offsets = tuple(np.r_[0, np.cumsum(np.concatenate(columns))]
                    for columns in zip(*(lengths for lengths, _ in batches), strict=True))
    tables = {name: np.concatenate([values[name] for _, values in batches]) for name in batches[0][1]}
    return offsets, tables


class ResidentF0:
    """Compact F0 drawings and spectrum columns kept on one device."""

    def __init__(self, offsets: tuple[np.ndarray, ...], tables: dict[str, np.ndarray],
                 spectra: PackedSpectra, device: torch.device):
        if spectra.feat is None:
            raise ValueError("F0 requires packed peak features")
        self.host_offsets = offsets
        self.rows = len(offsets[0]) - 1
        self.host_spectra = spectra
        self.offsets = tuple(_upload(x, device) for x in offsets)
        self.tables = {name: _upload(value, device, dummy=True) for name, value in tables.items()}
        self.spectra = ResidentSpectra(spectra, device)

    def descriptor(self, shape: fdata.Shape, owners: np.ndarray, slots: np.ndarray,
                   scans: np.ndarray, scan_owners: np.ndarray) -> tuple[torch.Tensor, ...]:
        """Reject invalid source IDs and bounds before submitting a fixed bucket."""
        if owners.shape != (shape.rows,) or any(
                column.shape != (shape.spectra,) for column in (slots, scans, scan_owners)):
            raise ValueError("resident descriptors do not match the bucket")
        live = slots >= 0
        of, sid = scan_owners[live], scans[live]
        if ((owners < -1).any() or (owners >= self.rows).any() or
                (of < 0).any() or (of >= shape.rows).any() or (owners[of] < 0).any()):
            raise ValueError("resident descriptor names an invalid drawing slot")
        rows = owners[owners >= 0]
        limits = (shape.atoms, shape.atoms * 4, shape.frags, shape.formulas)
        if any((off[rows + 1] - off[rows] > limit).any()
               for off, limit in zip(self.host_offsets, limits, strict=True)):
            raise ValueError("resident drawing exceeds a bucket capacity")
        spec = self.host_spectra
        if (sid < 0).any() or (sid >= len(spec.kept)).any() or not spec.kept[sid].all():
            raise ValueError("resident descriptor names an unavailable spectrum")
        if (spec.charge[sid] == 0).any():
            raise ValueError("resident matching requires nonzero spectrum charge")
        if (spec.off[sid + 1] - spec.off[sid] > shape.peaks).any():
            raise ValueError("resident spectrum exceeds the bucket peak capacity")
        for values, limit in ((spec.lib_id, 2**15), (spec.domain_id, 2**15),
                              (spec.adduct_id, 2**15), (spec.charge, 2**7), (spec.carrier_h, 2**7)):
            if (np.abs(values[sid].astype(np.int64)) >= limit).any():
                raise ValueError("resident condition overflows its F0 wire dtype")
        return tuple(torch.as_tensor(column, device=self.offsets[0].device) for column in
                     (owners, slots, scans, scan_owners))

    @staticmethod
    def _positions(offsets, rows, width):
        start, stop = offsets[rows], offsets[rows + 1]
        pos = start[:, None] + torch.arange(width, device=rows.device)
        valid = pos < stop[:, None]
        return torch.where(valid, pos + 1, 0), valid

    def gather(self, shape, owners, slots, scan, scan_owners, *, formula_slots, peak_slots, window_slots):
        """Return native wire tensors and eight device overflow counts.

        Counts cover formula, peak, edge and window capacity, followed by
        atom, bond, fragment and formula widths. Use a validated descriptor.
        """
        device = owners.device
        owner_live = owners >= 0
        row = owners.clamp_min(0).long()
        atom_off, bond_off, frag_off, formula_off = self.offsets
        ap, _ = self._positions(atom_off, row, shape.atoms)
        bp, bond_ok = self._positions(bond_off, row, shape.atoms * 4)
        fp, frag_ok = self._positions(frag_off, row, shape.frags)
        up, formula_ok = self._positions(formula_off, row, shape.formulas)
        ap = torch.where(owner_live[:, None], ap, 0)
        fp = torch.where(owner_live[:, None], fp, 0)
        up = torch.where(owner_live[:, None], up, 0)
        bond_ok = bond_ok & owner_live[:, None]
        first, second = self.tables["bonds"][bp].long().unbind(-1)
        edge_cap = shape.rows * shape.atoms ** 2
        root = torch.arange(shape.rows, device=device)[:, None] * shape.atoms ** 2
        ij, ji = root + first * shape.atoms + second, root + second * shape.atoms + first
        # Scatter only native bonds. All dummy destinations have the same zero value.
        at = torch.where(torch.cat((bond_ok, bond_ok), dim=-1), torch.cat((ij, ji), dim=-1), edge_cap)
        order = torch.where(bond_ok, self.tables["order"][bp], 0)
        edge = order.new_zeros(edge_cap + 1).scatter(0, at.flatten(), torch.cat((order, order), dim=-1).flatten())
        table = self.tables
        t = {
            "element": torch.where(ap > 0, table["element"][ap], -1), "node": table["node"][ap],
            "edge": edge[:-1].reshape(shape.rows, shape.atoms, shape.atoms),
            "formula": table["formula"][owners.long() + 1], "charge": table["charge"][owners.long() + 1],
            "frag_valid": frag_ok & owner_live[:, None], "u_n": (formula_ok & owner_live[:, None]).sum(-1).short(),
        }
        for name, _, _ in FIELDS[2]:
            payload = table[name][fp]
            t[name] = torch.where(fp[..., None] > 0, payload, -1) if name in ("cut_in", "cut_out") else payload
        t.update({name: table[name][up] for name, _, _ in FIELDS[3]})

        spec_ok = slots >= 0
        s = torch.where(spec_ok, scan, 0).long()
        spec = self.spectra
        p, peak_ok = self._positions(spec.device_off, s, shape.peaks)
        peak_ok = peak_ok & spec_ok[:, None]
        p = torch.where(peak_ok, p, 0)
        mz = spec.peaks["p_mz"][p]
        c = spec.conditions
        t.update(
            slot=slots.long(), spec_row=torch.where(spec_ok, scan_owners, 0).short(), spec_valid=spec_ok,
            lib=torch.where(spec_ok, c["s_lib"][s], 0).short(),
            domain=torch.where(spec_ok, c["s_domain"][s], 0).short(),
            adduct=torch.where(spec_ok, c["s_adduct"][s], 0).short(),
            ce=torch.where(spec_ok[:, None], c["s_ce"][s, :fdata.CE_SLOTS], torch.nan).float(),
            s_pmz=torch.where(spec_ok, c["s_pmz"][s], 0.).double(),
            s_charge=torch.where(spec_ok, c["s_charge"][s], 0).to(torch.int8),
            s_carrier_mass=torch.where(spec_ok, c["s_carrier_mass"][s], torch.nan).double(),
            s_carrier_h=torch.where(spec_ok, c["s_carrier_h"][s], 0).to(torch.int8),
            mode=((c["s_charge"][s] > 0) & spec_ok).to(torch.int8),
            peak_valid=peak_ok, peak_mz=mz.float(), peak_w=spec.peaks["p_w"][p],
            peak_feat=spec.peaks["p_feat"][p],
        )
        edges, status = device_edges(t, mz, formula_slots, peak_slots, window_slots, shape.edges)
        edges["e_peak"] = edges["e_peak"].int()
        edges["e_item"] = edges["e_item"].int()
        invalid = torch.stack(tuple(((off[row + 1] - off[row] > width) & owner_live).sum()
                                    for off, width in zip(self.offsets, (shape.atoms, shape.atoms * 4,
                                                                        shape.frags, shape.formulas), strict=True)))
        return t | edges, torch.cat((status, invalid))


def device_edges(wire: dict[str, torch.Tensor], peak_mz: torch.Tensor, formula_slots: int,
                 peak_slots: int, window_slots: int, edge_slots: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Padded wire inputs with exact float64 peak m/z. Sizes include two internal sentinels."""
    row = wire["spec_row"].long()
    valid = wire["spec_valid"]
    device = row.device
    scans, peaks = peak_mz.shape
    formula_width = wire["u_mass"].shape[-1]
    f_counts = wire["u_n"][row].long() * valid
    p_counts = wire["peak_valid"].sum(-1) * valid
    fs, fi, f_ok, _ = segments(f_counts, formula_slots)
    ps, pi, p_ok, _ = segments(p_counts, peak_slots)
    fi = fi.clamp(max=formula_width - 1)
    pi = pi.clamp(max=peaks - 1)
    f_ok = f_ok & (torch.arange(formula_slots, device=device) < formula_slots - 1)
    p_ok = p_ok & (torch.arange(peak_slots, device=device) < peak_slots - 1)

    def formula_column(name):
        return torch.where(f_ok, wire[name][row[fs], fi], 0)

    mass = formula_column("u_mass")
    charge = wire["s_charge"]
    carrier = wire["s_carrier_mass"]
    values = {
        "spec_valid": torch.cat((valid, valid.new_zeros(1))),
        "spec_charge": torch.cat((charge, charge.new_zeros(1))),
        "spec_carrier_mass": torch.cat((carrier, carrier.new_full((1,), torch.nan))),
        "spec_carrier_h": torch.cat((wire["s_carrier_h"], charge.new_zeros(1))),
        "spec_pmz": torch.cat((wire["s_pmz"], mass.new_zeros(1))),
        "row_mass": mass, "row_h": formula_column("u_h"), "row_o": formula_column("u_o"),
        "row_spec": torch.where(f_ok, fs, scans), "peak_spec": torch.where(p_ok, ps, scans),
        "peak_mz": torch.where(p_ok, peak_mz[ps, pi], 0.),
        "row_order": torch.arange(formula_slots, device=device),
    }
    edges, status = match(values, edge_slots, window_capacity=window_slots)
    extents = torch.stack(((f_counts.sum() - formula_slots + 1).clamp(min=0),
                           (p_counts.sum() - peak_slots + 1).clamp(min=0),
                           status["edge_overflow"], status["hit_overflow"]))
    pi_start = ps * peaks + pi
    fi_start = fs * formula_width + fi
    packed_item, column = edges["e_item"] // fdata.ITEMS, edges["e_item"] % fdata.ITEMS
    ion = item_mz(mass[:, None], charge[fs].double()[:, None], carrier[fs, None], *columns(device))
    bits = torch.arange(fdata.ITEMS, device=device)
    item_valid = (((edges["item_valid"][:, None] >> bits) & 1) != 0) & f_ok[:, None]
    delta = torch.where(item_valid, ion - mass[:, None], -torch.inf)
    by_scan = fs[:, None].expand_as(delta)
    delta = mass.new_full((scans, fdata.ITEMS), -torch.inf).scatter_reduce(0, by_scan, delta, "amax")
    delta = torch.where(torch.isfinite(delta), delta, 0.).float()
    e_valid = torch.arange(edge_slots, device=device) < status["edges"]
    return {
        "e_peak": torch.where(e_valid, pi_start[edges["e_peak"]], 0),
        "e_item": torch.where(e_valid, fi_start[packed_item] * fdata.ITEMS + column, 0),
        "e_dmz": torch.where(e_valid, edges["e_dmz"].float(), 0.),
        "e_valid": e_valid,
        "item_delta": delta,
    }, extents
