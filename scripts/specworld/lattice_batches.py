"""Fragment-free projections of the signed physical tapes for the lattice reader."""

from __future__ import annotations

import json
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from functools import cached_property, lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import batchbuf, receipt, usage
from casmi.chem import ELEMENT_INDEX, ELEMENTS, parse_adduct
from casmi.compile_cache import grant
from casmi.e2s.gpumatch import _put, segments
from casmi.e2s.kpack import _copy_rows
from casmi.forward.data import (
    N_BOND_CODES,
    N_PEAK_FEATURES,
    NO_BOND,
    SPD_GLOBAL_IN,
    SPD_GLOBAL_OUT,
    SPD_MASKED,
    SPD_SELF,
)
from casmi.molstore import N_ATOM_FEAT
from casmi.omni.startup import STEP_CODEC, Steps, step_codec
from casmi.spectra import MAX_CE_VALUES
from scripts.forward_v3.score import physical_slots

FORMAT = "specworld-lattice-physical-tape-v2"
E = len(ELEMENTS)
ELEMENT_ORDER = tuple(ELEMENT_INDEX[e] for e in ("As", "K", "Na", "Se", "B", "Si", "I", "Br", "Cl", "F", "S", "P", "N", "O", "C", "H"))
I8, I16, I32, I64 = np.int8, np.int16, np.int32, np.int64
F32, F64 = np.float32, np.float64
B1, U8 = np.bool_, np.uint8


def projection_sources():
    from casmi.specworld import lattice_geometry

    return {
        "projection": receipt.file_digest(Path(__file__)),
        "geometry": receipt.file_digest(Path(lattice_geometry.__file__)),
    }


@dataclass(frozen=True)
class LatticeShape:
    rows: int
    row_len: int
    mols: int
    atoms: int
    bonds: int
    codes: int
    scans: int
    peaks: int
    instances: int
    carriers: int
    prefixes: int
    nodes: int
    observations: int
    edges: int

    def fields(self):
        m, s, p, i, c = self.mols, self.scans, self.peaks, self.instances, self.carriers
        pr, n, o, e = self.prefixes, self.nodes, self.observations, self.edges
        return {
            "n": (I64, (2,)),
            **{name: (I32, (m,)) for name in ("m_tok0", "m_atoms", "m_bonds")},
            "atom_feat": (U8, (self.atoms, N_ATOM_FEAT)),
            "code": (U8, (self.codes,)),
            "bonds": (I16, (self.bonds, 2)),
            "bond_type": (I8, (self.bonds,)),
            "lattice_formula": (I16, (m, E)),
            **{name: (I32, (s,)) for name in ("s_adduct", "s_domain", "s_mode", "s_charge", "s_peaks", "s_multiplicity")},
            "s_ce": (F32, (s, MAX_CE_VALUES)),
            "ce_visible": (B1, (s,)),
            "s_pmz": (F32, (s,)),
            "p_w": (F32, (p,)),
            "p_feat": (F32, (p, N_PEAK_FEATURES)),
            "p_spec": (I32, (p,)),
            "i_mol": (I32, (i,)),
            "i_spec": (I32, (i,)),
            "inst_valid": (B1, (i,)),
            "carrier_valid": (B1, (s, c)),
            "carrier_lower": (I16, (s, c, E)),
            "prefix_counts": (I16, (pr, E)),
            "prefix_element": (I32, (pr,)),
            "prefix_carrier": (I32, (pr,)),
            "prefix_inst": (I32, (pr,)),
            "prefix_parent": (I32, (pr,)),
            "prefix_count": (I16, (pr,)),
            "node_prefix": (I32, (n,)),
            "node_count": (I16, (n,)),
            "lattice_inst": (I32, (n,)),
            "lattice_carrier": (I32, (n,)),
            "obs_inst": (I32, (o,)),
            "obs_peak": (I32, (o,)),
            "obs_valid": (B1, (o,)),
            "edge_node": (I32, (e,)),
            "edge_obs": (I32, (e,)),
            "edge_mz": (F32, (e,)),
            "edge_dmz": (F32, (e,)),
            "edge_log_isotope": (F32, (e,)),
            "edge_valid": (B1, (e,)),
        }

    @cached_property
    def _layout(self):
        return batchbuf.layout(self.fields())

    def layout(self):
        return self._layout

    def views(self, buffer):
        return batchbuf.views(buffer, self.layout()[0])


def expand_graph(v, shape):
    """Expand only the atom graph, using native block mask and global-token codes."""
    n_mol = v["n"][0]
    length, rows = shape.row_len, shape.rows
    n_token = length * rows
    dev = n_mol.device
    mol = torch.arange(shape.mols, device=dev)
    tok0, counts, n_bond = (v[k].long() for k in ("m_tok0", "m_atoms", "m_bonds"))
    live = mol < n_mol
    mrow, moff = tok0 // length, tok0 % length
    am, aj, av, _ = segments(counts, shape.atoms)
    atom = torch.where(av, tok0[am] + 1 + aj, n_token)
    glob = torch.where(live, tok0, n_token)
    kind = _put(n_token, 0, torch.uint8, (glob, torch.ones_like(glob)), (atom, torch.full_like(atom, 2)))
    tok_mol = _put(n_token, 0, torch.int32, (glob, mol), (atom, am))
    features = _put(n_token, 0, torch.uint8, (atom, v["atom_feat"]), trail=(N_ATOM_FEAT,))
    row_stride = length * length
    drop = rows * row_stride
    diagonal = torch.arange(rows, device=dev)[:, None] * row_stride + torch.arange(length, device=dev) * (length + 1)
    cm, cl, cv, _ = segments(counts.square(), shape.codes)
    width = counts[cm].clamp(min=1)
    ci, cj = cl // width, cl % width
    square = mrow[cm] * row_stride + (moff[cm] + 1 + ci) * length + moff[cm] + 1 + cj
    block = mrow[am] * row_stride + moff[am] * (length + 1)
    diagonal = diagonal.reshape(-1)
    to_atom = torch.where(av, block + 1 + aj, drop)
    to_global = torch.where(av, block + (1 + aj) * length, drop)
    code = _put(
        drop, SPD_MASKED * N_BOND_CODES + NO_BOND, torch.uint8,
        (diagonal, torch.full_like(diagonal, SPD_SELF * N_BOND_CODES + NO_BOND)),
        (torch.where(cv, square, drop), v["code"]),
        (to_atom, torch.full_like(to_atom, SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND)),
        (to_global, torch.full_like(to_global, SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND)),
    )
    bm, _, bv, _ = segments(n_bond, shape.bonds)
    bond = torch.where(bv[:, None], tok0[bm, None] + 1 + v["bonds"].long(), 0)
    return {
        "tok_feat": features, "tok_kind": kind, "tok_mol": tok_mol,
        "pair_code": code.view(rows, length, length), "mol_tok": torch.where(live, tok0, 0).int(),
        "bond_src": bond[:, 0].int(), "bond_dst": bond[:, 1].int(),
        "bond_type": v["bond_type"].int(), "bond_mol": bm.int(), "bond_valid": bv,
    }


def prefix_paths(counts, carrier, upper, lower):
    """Recorded parent transitions and terminal digits for each matched count node."""
    before = np.zeros_like(counts, dtype=I16)
    previous = np.full(len(counts), -1, dtype=I32)
    previous_count = np.zeros(len(counts), dtype=I16)
    # Geometry already certifies the full carrier-by-count box fits int64.
    key = carrier.astype(I64)
    prefixes, elements, classes, parents, taken = [], [], [], [], []
    offset = 0
    for element in ELEMENT_ORDER:
        width = int(upper[element]) + 1
        if width == 1:
            continue
        live = np.flatnonzero(lower[carrier, element] < upper[element])
        if len(live):
            _, first, inverse = np.unique(key[live], return_index=True, return_inverse=True)
            owner = live[first]
            prefixes.append(before[owner])
            elements.append(np.full(len(first), element, dtype=I32))
            classes.append(carrier[owner].astype(I32, copy=False))
            parents.append(previous[owner])
            taken.append(previous_count[owner])
            previous[live] = inverse.astype(I32) + offset
            previous_count[live] = counts[live, element]
            offset += len(first)
        before[:, element] = counts[:, element]
        key *= width
        key += counts[:, element]
    return {
        "prefix_counts": np.concatenate(prefixes) if prefixes else np.empty((0, E), I16),
        "prefix_element": np.concatenate(elements) if elements else np.empty(0, I32),
        "prefix_carrier": np.concatenate(classes) if classes else np.empty(0, I32),
        "prefix_parent": np.concatenate(parents) if parents else np.empty(0, I32),
        "prefix_count": np.concatenate(taken) if taken else np.empty(0, I16),
        "node_prefix": previous,
        "node_count": previous_count,
    }


@dataclass(frozen=True)
class ScanConditions:
    lower: np.ndarray
    valid: np.ndarray
    multiplicity: np.ndarray
    charge: np.ndarray

    @classmethod
    def from_adducts(cls, adducts):
        from casmi.specworld.lattice_geometry import ion_carriers

        rows = []
        for adduct in adducts:
            parsed = parse_adduct(adduct)
            if parsed is None or not parsed.charge:
                rows.append((np.empty((0, E), dtype=I16), 0, 1))
                continue
            offsets, charge = ion_carriers(adduct)
            rows.append((np.maximum(-offsets, 0), charge, parsed.n_mol))
        width = max(len(x[0]) for x in rows)
        lower = np.zeros((len(rows), width, E), dtype=I16)
        valid = np.zeros((len(rows), width), dtype=B1)
        for i, (bounds, _, _) in enumerate(rows):
            lower[i, :len(bounds)] = bounds
            valid[i, :len(bounds)] = True
        return cls(lower, valid, np.array([x[2] for x in rows], I32), np.array([x[1] for x in rows], I32))


class MatchCache:
    """Worker-local bounded cache of one exact lattice match/trie per formula and scan."""

    def __init__(self, adducts, *, reuse=True):
        self.adducts = adducts
        self.reuse = reuse
        self.conditions = ScanConditions.from_adducts(adducts)
        self.local = threading.local()

    def _initialize(self):
        from casmi.specworld.lattice_geometry import LatticeGeometry, ion_count_bounds

        geometry = LatticeGeometry()

        @lru_cache(maxsize=256 if self.reuse else 0)
        def search(scan, formula_blob, adduct, mz_blob, pmz):
            formula = np.frombuffer(formula_blob, dtype=I16)
            mz = np.frombuffer(mz_blob, dtype=F64)
            name = self.adducts[adduct]
            _, _, lower, upper = ion_count_bounds(formula, name)
            out = geometry.match(formula, name, mz, pmz)
            prefixes = prefix_paths(out.counts, out.carrier, upper[0], lower)
            unique, inverse = np.unique(out.peak, return_inverse=True)
            return out, prefixes, unique.astype(np.int32), inverse.astype(np.int32)

        self.local.search = search

    def scan(self, scan, formula, adduct, mz, pmz):
        if not hasattr(self.local, "search"):
            self._initialize()
        return self.local.search(int(scan), formula.tobytes(), int(adduct), mz.tobytes(), float(pmz))


def matches_for_tile(cache, scans, formulas, i_mol, i_spec, adduct, pmz, p_off, mz, *, i_start=0):
    """Attach shared scan/formula matches to each candidate without losing any ion edge."""
    prefix, node, obs = 0, 0, 0
    columns = {}
    for j, (m, s) in enumerate(zip(i_mol, i_spec, strict=True), i_start):
        a, b = int(p_off[s]), int(p_off[s + 1])
        out, paths, unique, inverse = cache.scan(scans[s], formulas[m], adduct[s], mz[a:b], pmz[s])
        n, p, o, e = len(out.counts), len(paths["prefix_element"]), len(unique), len(out.peak)
        if not n:
            continue
        row = paths | {
            "prefix_inst": np.full(p, j, dtype=I32),
            "prefix_parent": np.where(paths["prefix_parent"] >= 0, paths["prefix_parent"] + prefix, -1),
            "node_prefix": np.where(paths["node_prefix"] >= 0, paths["node_prefix"] + prefix, -1),
            "lattice_inst": np.full(n, j, dtype=I32),
            "lattice_carrier": out.carrier.astype(I32),
            "obs_inst": np.full(o, j, dtype=I32),
            "obs_peak": unique + a,
            "obs_valid": np.ones(o, dtype=B1),
            "edge_node": out.node + node,
            "edge_obs": inverse + obs,
            "edge_mz": out.mz.astype(F32),
            "edge_dmz": (mz[a + out.peak] - out.mz).astype(F32),
            "edge_log_isotope": out.log_isotope,
            "edge_valid": np.ones(e, dtype=B1),
        }
        for key, value in row.items():
            columns.setdefault(key, []).append(value)
        prefix, node, obs = prefix + p, node + n, obs + o
    return {key: np.concatenate(parts) for key, parts in columns.items()}


def copy_features(sidecar, scans, lengths, peak):
    # A physical spectrum may occupy two query-local scan slots in a held tile.
    if (scans.min() < 0 or scans.max() + 1 >= len(sidecar.off)
            or not np.array_equal(sidecar.off[scans + 1] - sidecar.off[scans], lengths)):
        raise ValueError("native features disagree with exact packed peak lengths")
    _copy_rows(peak.reshape(-1), sidecar.features.reshape(-1), sidecar.off, scans, N_PEAK_FEATURES)


def project_native(shape, v, physical_scans, sidecar, cache):
    """Produce exact-size lattice inputs from the native graph and peak records."""
    m, inst = map(int, v["n"])
    i_mol, i_spec = (v[name][:inst] for name in ("i_mol", "i_spec"))
    scans = physical_slots(i_spec, physical_scans)
    s = len(scans)
    lengths = v["s_peaks"][:s]
    if not (m and inst and (lengths > 0).all() and not v["s_peaks"][s:].any() and i_mol.max() < m):
        raise ValueError("invalid native physical graph or spectrum counts")
    na, nb = v["m_atoms"][:m], v["m_bonds"][:m]
    tok0 = v["m_tok0"][:m]
    formula_last = np.cumsum(v["m_formulas"][:m]) - 1
    if (na <= 0).any() or (v["m_formulas"][:m] <= 0).any():
        raise ValueError("a physical candidate lacks an atom graph or precursor formula")
    formula = v["formulas"][formula_last]
    p_off = np.r_[0, np.cumsum(lengths)]
    p = int(p_off[-1])
    mz = v["p_mz"][:p]
    peak = np.empty((p, N_PEAK_FEATURES), F32) if sidecar is not None else v["p_feat"][:p]
    if sidecar is not None:
        copy_features(sidecar, scans, lengths, peak)
    adduct, charge = (v[k][:s] for k in ("s_adduct", "s_charge"))
    conditions = cache.conditions
    if ((adduct < 0).any() or (adduct >= len(conditions.charge)).any()
            or not np.array_equal(charge, conditions.charge[adduct]) or (charge == 0).any()):
        raise ValueError("supported and packed acquisition charge differ")
    width = int(conditions.valid[adduct].sum(1).max())
    pmz = v["s_pmz"][:s]
    a, b, code = int(na.sum()), int(nb.sum()), int(np.dot(na.astype(np.int64), na))
    vals = {
        "n": v["n"], "m_tok0": tok0, "m_atoms": na, "m_bonds": nb, "lattice_formula": formula,
        "atom_feat": v["atom_feat"][:a].view(U8), "code": v["code"][:code],
        "bonds": v["bonds"][:b], "bond_type": v["bond_feat"][:b, 0],
        "s_adduct": adduct, "s_domain": v["s_domain"][:s], "s_mode": (charge > 0).astype(I32),
        "s_charge": charge.astype(I32), "s_peaks": lengths, "s_ce": v["s_ce"][:s], "s_pmz": pmz.astype(F32),
        "s_multiplicity": conditions.multiplicity[adduct], "ce_visible": np.ones(s, B1),
        "p_w": v["p_w"][:p], "p_feat": peak,
        "p_spec": np.repeat(np.arange(s, dtype=I32), lengths),
        "i_mol": i_mol, "i_spec": i_spec, "inst_valid": np.ones(inst, B1),
        "carrier_valid": conditions.valid[adduct, :width], "carrier_lower": conditions.lower[adduct, :width],
    }
    vals.update(matches_for_tile(cache, scans, formula, i_mol, i_spec, adduct, pmz, p_off, mz))
    layout = LatticeShape(
        int((tok0 + na).max()) // shape.row_len + 1, shape.row_len, m, a, b, code, s, p, inst, width,
        len(vals.get("prefix_inst", ())), len(vals.get("lattice_inst", ())),
        len(vals.get("obs_inst", ())), len(vals.get("edge_node", ())),
    )
    return layout, vals, scans


def ordered_map(fn, items, workers):
    """Run exactly one bounded task per tile and return submission order."""
    width = max(1, min(workers, grant()))
    indices = iter(items)
    if width == 1:
        yield from map(fn, indices)
        return
    with ThreadPoolExecutor(max_workers=width) as pool:
        queued = deque(pool.submit(fn, i) for _, i in zip(range(width), indices, strict=False))
        while queued:
            head = queued.popleft().result()
            if (idx := next(indices, None)) is not None:
                queued.append(pool.submit(fn, idx))
            yield head


def bucket_shapes(sizes, buckets, *, carriers=None):
    """Choose static capacities from observed exact geometry, with no clipping."""
    if not sizes or buckets < 1:
        raise ValueError("empty lattice geometry or invalid bucket count")
    keys = tuple(f.name for f in fields(LatticeShape))
    item_sizes = np.array([tuple(asdict(size).values()) for size in sizes], I64)
    # Conditional and leaf reads dominate. Keep different native row lengths separate.
    groups = []
    for row_len in np.unique(item_sizes[:, 1]):
        ids = np.flatnonzero(item_sizes[:, 1] == row_len)
        work = item_sizes[ids, keys.index("prefixes")] + item_sizes[ids, keys.index("nodes")]
        for sel in np.array_split(ids[np.argsort(work, kind="stable")], min(len(ids), buckets)):
            groups.append(sel)
    index = np.empty(len(sizes), I64)
    caps = []
    for bid, ids in enumerate(groups):
        index[ids] = bid
        vals = np.maximum(item_sizes[ids].max(0), 1)
        vals[keys.index("scans")] += 1  # the inactive scan owns all padded peak rows
        vals[2:] = ((vals[2:] + 63) // 64) * 64
        # The known CE and carrier axes are small and should not round to 64.
        carrier = keys.index("carriers")
        vals[carrier] = carriers if carriers is not None else max(sizes[i].carriers for i in ids)
        caps.append(LatticeShape(*map(int, vals)))
    return tuple(caps), index


def _same_row_copy(src, dst):
    for key, data in src.items():
        dst[key][tuple(slice(0, n) for n in data.shape)] = data


def stage(out, source, indices, offsets, physical, sidecar, adducts, binding, workers, buckets=3):
    """Project the registered scanner tile and attach exact spectrum-to-lattice geometry."""
    def project(step, cache):
        step = int(step)
        native = source.shapes[int(source.steps.bucket[step])]
        raw = source.steps.load(step, int(source.steps.nbytes[step]))
        return project_native(native, native.views(raw.numpy()), physical[offsets[step]:offsets[step + 1]],
                              sidecar, cache)

    return write_stage(out, indices, project, adducts, binding, workers, buckets=buckets)


def write_stage(out, indices, project, adducts, binding, workers, *, buckets):
    """Write only live graph, scan and lattice geometry, preserving original tile order."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    cache = MatchCache(adducts, reuse=binding["role"] in ("held", "test"))

    def make(step):
        lay, vals, scans = project(step, cache)
        packed = np.zeros(lay.layout()[1], U8)
        _same_row_copy(vals, lay.views(packed))
        return lay, step_codec().compress(packed, asbytes=True), scans

    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        tmp = Path(scratch)
        rows, ends, sizes, physical_steps, scans, scan_off = [], [0], [], [], [], [0]
        with (tmp / "steps.bin").open("wb") as blob:
            for step, (shape, compressed, scan_ids) in zip(indices, ordered_map(make, indices, workers), strict=True):
                blob.write(compressed)
                ends.append(ends[-1] + len(compressed))
                sizes.append(shape.layout()[1])
                rows.append(shape)
                scans.append(scan_ids)
                scan_off.append(scan_off[-1] + len(scan_ids))
                physical_steps.append(step)
        if not rows:
            raise ValueError("lattice staging did not visit a physical tile")
        caps, bucket = bucket_shapes(rows, buckets, carriers=cache.conditions.lower.shape[1])
        np.savez(
            tmp / "index.npz", sizes=np.array(sizes, I64), offsets=np.array(ends, I64),
            actual=np.array([tuple(asdict(s).values()) for s in rows], I64), bucket=bucket,
            steps=np.array(physical_steps, I64), scan_off=np.array(scan_off, I64), scans=np.concatenate(scans),
        )
        measured = {
            key: {"total": int(sum(getattr(x, key) for x in rows)),
                  "max": int(max(getattr(x, key) for x in rows))}
            for key in ("instances", "scans", "peaks", "prefixes", "nodes", "observations", "edges")
        }
        manifest = {
            "format": FORMAT, "binding": binding, "adducts": list(adducts), "codec": list(STEP_CODEC),
            "sources": projection_sources(),
            "shapes": [asdict(c) for c in caps], "physical_tiles": len(rows), "counts": measured,
            "outputs": {
                "steps.bin": {"identity": receipt.file_identity(tmp / "steps.bin"), "bytes": ends[-1]},
                "index.npz": receipt.file_digest(tmp / "index.npz"),
            },
            "usage": scope.report(),
        }
        receipt.write(tmp / "manifest.json", manifest)
        tmp.rename(out)
    return manifest


class LatticeTape:
    """Mmap exact live tiles and materialize their checked static bucket on demand."""

    def __init__(self, path, binding):
        self.path = Path(path)
        self.manifest_path = self.path / "manifest.json"
        meta = json.loads(self.manifest_path.read_text())
        if (meta["format"] != FORMAT or meta["binding"] != binding or meta["codec"] != list(STEP_CODEC)
                or meta["sources"] != projection_sources()):
            raise ValueError("lattice tape does not bind the requested signed sources")
        sealed = meta["outputs"]
        if (sealed["steps.bin"]["identity"] != receipt.file_identity(self.path / "steps.bin")
                or sealed["index.npz"] != receipt.file_digest(self.path / "index.npz")):
            raise ValueError("lattice projection or its offsets changed")
        self.shapes = tuple(LatticeShape(**c) for c in meta["shapes"])
        with np.load(self.path / "index.npz", allow_pickle=False) as index:
            lengths, bucket, offsets, actual, steps, scan_off, scans = (
                index[k] for k in ("sizes", "bucket", "offsets", "actual", "steps", "scan_off", "scans")
            )
        n = len(bucket)
        if (n != meta["physical_tiles"] or len(steps) != n or actual.shape != (n, len(fields(LatticeShape)))
                or offsets.shape != (n + 1,) or offsets[0] != 0 or (np.diff(offsets) <= 0).any()
                or offsets[-1] != sealed["steps.bin"]["bytes"] or scan_off.shape != (n + 1,)
                or scan_off[0] != 0 or (np.diff(scan_off) <= 0).any() or scan_off[-1] != len(scans)
                or (bucket < 0).any() or (bucket >= len(self.shapes)).any()
                or (steps < 0).any() or len(np.unique(steps)) != n):
            raise ValueError("invalid static lattice tile index")
        self.actual = tuple(LatticeShape(*map(int, size)) for size in actual)
        self.steps = Steps(self.path, 0, len(bucket), offsets, bucket, lengths)
        self.scan_off, self.scan_ids = scan_off, scans
        self.source_steps = steps
        self.counts = meta["counts"]
        self.adducts = tuple(meta["adducts"])
        self.digest = receipt.file_digest(self.manifest_path)
        self.binding = meta["binding"]
        if (not np.array_equal(np.array([x.layout()[1] for x in self.actual]), lengths)
                or sum(s.instances for s in self.actual) != self.counts["instances"]["total"]):
            raise ValueError("lattice index differs from the registered physical work counts")
        expected = np.array([tuple(asdict(self.shapes[idx]).values()) for idx in bucket])
        if (actual > expected).any() or not np.array_equal(actual[:, 1], expected[:, 1]):
            raise ValueError("lattice index overflows an assigned capacity")

    def __len__(self):
        return len(self.source_steps)

    def load(self, index, *, epoch=None, pin=True):
        from scripts.forward_v3.train import ce_drop_mask

        step = int(index)
        bucket = int(self.steps.bucket[step])
        live = self.actual[step]
        decoded = self.steps.load(step, int(self.steps.nbytes[step]))
        cap = self.shapes[bucket]
        static = torch.zeros(cap.layout()[1], dtype=torch.uint8, pin_memory=pin)
        values = cap.views(static.numpy())
        values["prefix_parent"].fill(-1)
        values["node_prefix"].fill(-1)
        _same_row_copy(live.views(decoded.numpy()), values)
        values["s_ce"][live.scans:].fill(np.nan)
        values["p_spec"][live.peaks:].fill(cap.scans - 1)
        if epoch is not None:
            lo, hi = self.scan_off[step:step + 2]
            values["ce_visible"][:live.scans] = ~ce_drop_mask(self.scan_ids[lo:hi], epoch)
        return step, bucket, static

    def replay(self, order, workers, *, epoch=None):
        return ordered_map(lambda i: self.load(i, epoch=epoch), order, workers)

    def full_order(self, signed_steps):
        if (len(self) != signed_steps or not np.array_equal(self.source_steps, np.arange(signed_steps))
                or len(self.actual) != len(self.steps.bucket)):
            raise ValueError("the projected tape omits or reorders signed physical tiles")
