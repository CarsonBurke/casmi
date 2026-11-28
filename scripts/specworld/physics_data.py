"""Read signed V4 physical roles and two-cut chemistry for SpecWorld."""

from __future__ import annotations

import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from itertools import chain, islice
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch

from casmi import receipt
from casmi.chem import formula_vector, parse_adduct
from casmi.e2s.kpack import PackedStore, rows_id
from casmi.forward.data import N_PEAK_FEATURES, peak_features
from casmi.forward.refit import signed
from casmi.molstore import MAX_K
from casmi.spectra import LIB_INDEX, SpectrumStore
from casmi.specworld.contracts import MolBatch, SpecAnalogBatch
from casmi.specworld.fragment_geometry import FragmentBatchArrays, read_fragments
from scripts.forward_v3.peak_features import PeakFeatureSidecar
from scripts.frag_physics.roster import Inputs, read
from scripts.path_ion_fit.report import PHYSICAL, exact_identity
from scripts.path_ion_full.audit import V4_CORPUS, open_audit

AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
REBIND = Path("data/tmp/codex_fwd_cascade_20261127/device-rebind.json")
FIT_FEATURES = Path("data/tmp/forward_v3_20261126/fit-peak-features/manifest.json")
RAW = Path("data/corpus/spectra_store")
E180_ID = LIB_INDEX["enveda-180"]
SEED = 2603
PACKED_FILES = (
    "atom_feat.npy", "atom_off.npy", "bond_feat.npy", "bond_off.npy", "bonds.npy", "code.npy", "code_off.npy", "packed.json",
    "frag_lo.npy", "frag_hi.npy", "frag_cuts.npy", "frag_formula.npy", "frag_off.npy",
    "frag_cut_bonds.npy", "formula_mass.npy", "formulas.npy", "formula_off.npy",
)
CANDIDATE_FIELDS = ("group", "row", "key", "near", "near_proxy", "measured")


def check_roles(owners, positives, negatives, scans, blocked_owners, blocked_keys, blocked_scans):
    """Reject overlap in each physical role, including copy-closed scan IDs."""
    for values, blocked, role in (
        (owners, blocked_owners, "owner"),
        (positives, blocked_keys, "positive key"),
        (negatives, blocked_keys, "rival key"),
        (scans, blocked_scans, "scan copy"),
    ):
        if role.endswith("key"):
            values, blocked = np.asarray(values, dtype="S14"), np.asarray(blocked, dtype="S14")
        if np.isin(values, blocked).any():
            raise ValueError(f"V4 embargoed {role} in SpecWorld fit")


def match_identity(path, expected, witness):
    """Accept the audited device renumbering for a file with all other stat fields intact."""
    actual = receipt.file_identity(path)
    if actual == expected:
        return
    reference, original = witness
    verified = receipt.file_identity(reference)
    live = receipt.raw_file_identity(reference)
    if (verified != original or actual[1:] != expected[1:] or live[1:] != original[1:]
            or actual[0] != live[0] or expected[0] != original[0]):
        raise ValueError(f"V4 physical source changed: {path}")


class SignedFit(NamedTuple):
    members: pl.DataFrame
    candidates: pl.DataFrame
    packed: Path
    raw: SpectrumStore
    pairs: dict[str, np.ndarray]
    binding: dict
    peak_features: NativePeakFeatures | None


@dataclass(frozen=True)
class NativePeakFeatures:
    """Signed native features with the packed centroids that index them."""

    sidecar: PeakFeatureSidecar
    packed_off: np.ndarray
    packed_mz: np.ndarray

    @classmethod
    def open(cls, manifest: Path, packed: Path) -> NativePeakFeatures:
        sidecar = PeakFeatureSidecar.open(manifest.parent, packed)
        packed_off = np.asarray(np.load(packed / "off.npy", mmap_mode="r", allow_pickle=False))
        packed_mz = np.asarray(np.load(packed / "mz.npy", mmap_mode="r", allow_pickle=False))
        return cls(sidecar, packed_off, packed_mz)

    def aligned(self, row: int, mz: np.ndarray) -> np.ndarray | None:
        if row + 1 >= len(self.sidecar.off):
            return None
        lo, hi = self.sidecar.off[row:row + 2]
        if hi - lo != len(mz):
            return None
        packed_lo, packed_hi = self.packed_off[row:row + 2]
        if not np.array_equal(self.packed_mz[packed_lo:packed_hi], mz):
            return None
        return self.sidecar.features[lo:hi]


def open_signed_fit(*, read_peak_features: bool = True) -> SignedFit:
    """Open the V4 roster, graph layout, and acquisition-matched donor archive as a unit."""
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    rebind = json.loads(REBIND.read_text())
    audit_path = signed(AUDIT, rebind["manifests"][str(AUDIT.resolve())])
    audit = open_audit(audit_path)
    fit = audit["fit_binding"]
    corpus = json.loads(signed(V4_CORPUS / "manifest.json", fit["corpus"]).read_text())
    rivals_dir = V4_CORPUS.parent / "rivals"
    rival_path = rivals_dir / "manifest.json"
    rivals = json.loads(rival_path.read_text())
    layout = fit["layout"]
    packed = Path(layout["kmine_packed"])
    if (rivals["scope"] != "omni-np-v4-rivals" or rivals["fitrows"] != fit["corpus"]
            or rivals["donor_members"] != corpus["outputs"]["donor-members.parquet"]
            or not rivals["overlap"] or any(rivals["overlap"].values()) or not layout["kmine_prefix_identity"]
            or not rivals["packed_rows"] == layout["kmine_rows_id"] == rows_id(packed)):
        raise ValueError("the signed rival archive does not address the V4 training corpus and drawings")

    policy_dir = V4_CORPUS.parent / "joint-donors"
    proof_path = policy_dir / "pairs.json"
    proof = json.loads(proof_path.read_text())
    joint_path = V4_CORPUS.parent / "joint/manifest.json"
    joint = json.loads(signed(joint_path, proof["fit_binding"]).read_text())
    if (not joint["zero_exposure"] or joint["packed_rows"] != rivals["packed_rows"]
            or joint["inputs"]["positive"] != fit["corpus"]
            or joint["inputs"]["rivals"] != receipt.file_digest(rival_path)
            or joint["training"]["members"] != corpus["outputs"]["donor-members.parquet"]):
        raise ValueError("matched wrong spectra address a different V4 roster")

    raw_meta = signed(RAW / "meta.parquet", audit["inputs"][str(RAW / "meta.parquet")])
    key_path = next(Path(p) for p in audit["inputs"] if p.endswith("/corrected_corpus_metric_keys.parquet"))
    keys = pl.read_parquet(signed(key_path, audit["inputs"][str(key_path)]), columns=["mol_id", "metric_key"])
    keys = keys.rename({"metric_key": "key"})
    members = pl.read_parquet(signed(V4_CORPUS / "members.parquet", fit["members"]),
                              columns=["mol_id", "row", "group", "formula", "spectra"])
    members = members.filter(pl.col("spectra").list.len() > 0)
    members = members.join(keys, on="mol_id", validate="1:1", how="left").sort("mol_id")
    if len(members) != fit["inventory_owners"] or members["key"].str.len_bytes().fill_null(0).ne(14).any():
        raise ValueError("missing V4 owner, metric key, or acquisition")

    def corpus_output(name):
        path = V4_CORPUS / name
        return signed(path, corpus["outputs"][name])

    blocked_owners = np.load(corpus_output("blocked-owners.npy"), allow_pickle=False)
    blocked_scans = np.load(corpus_output("blocked-copy-scans.npy"), allow_pickle=False)
    blocked_keys = pl.read_parquet(corpus_output("blocked-keys.parquet")).rename({"metric_key": "key"})["key"]

    measured = pl.read_parquet(signed(rivals_dir / "cands.parquet", rivals["outputs"]["cands.parquet"]),
                               columns=["kind", "group", "row", "key", "owner"])
    measured = measured.filter(pl.col("kind") == 0).join(
        members.select("group", "row", "key", "mol_id", "formula"),
        left_on=["group", "row", "key", "owner"], right_on=["group", "row", "key", "mol_id"], how="inner",
        validate="m:1",
    ).select("group", "row", "key", near=pl.lit(-1), near_proxy=pl.lit(False), measured=pl.lit(True),
             formula=pl.col("formula"))
    candidates = pl.read_parquet(signed(rivals_dir / "lists.parquet", rivals["outputs"]["lists.parquet"]),
                                 columns=list(CANDIDATE_FIELDS))
    composition_path = signed(rivals_dir / "composition.parquet", rivals["outputs"]["composition.parquet"])
    composition = pl.read_parquet(composition_path, columns=["group", "formula"])
    candidates = candidates.select(CANDIDATE_FIELDS).join(composition, on="group", how="left", validate="m:1")
    candidates = pl.concat((candidates, measured), how="vertical_relaxed")
    candidates = candidates.join(blocked_keys.to_frame(), on="key", how="anti")
    if (not len(candidates) or candidates["key"].str.len_bytes().fill_null(0).ne(14).any()
            or candidates["formula"].null_count()):
        raise ValueError("missing rival formula or ambiguous metric key in the V4 archive")

    scans = members["spectra"].explode(empty_as_null=False).to_numpy()
    if len(scans) != fit["inventory_scans"] or len(np.unique(scans)) != len(scans):
        raise ValueError("V4 positive roster has missing or duplicate physical scans")
    check_roles(members["mol_id"].to_numpy(), members["key"].to_numpy(), candidates["key"].to_numpy(),
                scans, blocked_owners, blocked_keys.to_numpy(), blocked_scans)

    witness = Path(layout["spectra"]) / "off.npy", layout["spectrum_files"]["off.npy"]
    for name in PACKED_FILES:
        match_identity(packed / name, joint["packed_files"][name], witness)

    feature_path = signed(FIT_FEATURES, rebind["manifests"][str(FIT_FEATURES.resolve())])
    feature = json.loads(feature_path.read_text())
    if Path(feature["raw_path"]).resolve() != RAW.resolve() or set(feature["raw"]) != {
        "meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy",
    }:
        raise ValueError("V4 raw peak receipt addresses another spectrum store")
    for name, identity in feature["raw"].items():
        match_identity(RAW / name, identity, witness)
    signed(RAW / "ce.npy", joint["spectra"]["ce.npy"]["digest"])
    raw = SpectrumStore(RAW)
    packed_path = Path(layout["spectra"])
    acquisitions = {}
    for name in ("adduct_id", "lib_id", "domain_id", "kept"):
        filename = f"{name}.npy"
        match_identity(packed_path / filename, layout["spectrum_files"][filename], witness)
        acquisitions[name] = np.load(packed_path / filename, mmap_mode="r", allow_pickle=False)
    if ((scans < 0).any() or (scans >= len(raw)).any() or not acquisitions["kept"][scans].all()
            or (raw.adduct_id[scans] < 0).any()
            or not np.array_equal(raw.mol_id[scans], np.repeat(members["mol_id"].to_numpy(),
                                                             members["spectra"].list.len().to_numpy()))
            or any(not np.array_equal(values[scans], getattr(raw, name)[scans])
                   for name, values in acquisitions.items() if name != "kept")):
        raise ValueError("signed V4 scan roles disagree with their physical acquisition rows")
    observed_names = pl.scan_parquet(raw_meta).select("adduct_id", "adduct").unique().collect()
    for adduct_id, adduct in observed_names.iter_rows():
        if adduct_id >= 0 and raw.adducts.names[adduct_id] != adduct:
            raise ValueError("raw adduct vocabulary disagrees with the signed acquisition metadata")

    with np.load(signed(policy_dir / "pairs.npz", proof["policy"]), allow_pickle=False) as archive:
        pairs = {name: archive[name] for name in ("scan", "owner")}
    binding = {
        "audit": receipt.file_digest(audit_path), "corpus": fit["corpus"], "rival_archive": joint["inputs"]["rivals"],
        "copy_closure": fit["copy_closure"], "pairs": proof["policy"], "pair_policy": receipt.file_digest(proof_path),
        "packed_rows": rivals["packed_rows"], "packed_physics": {name: joint["packed_files"][name] for name in PACKED_FILES},
        "raw_peak_receipt": receipt.file_digest(feature_path), "raw_ce": joint["spectra"]["ce.npy"]["digest"],
        "adduct_vocab": receipt.file_digest(RAW / "adducts.txt"),
        "owners": len(members), "scans": len(scans), "rivals": len(candidates),
    }
    features = NativePeakFeatures.open(feature_path, packed_path) if read_peak_features else None
    return SignedFit(members, candidates, packed, raw, pairs, binding, features)


def matched_controls(pairs, scan_member, owners, keys, formulas, raw):
    """Select the first signed DiffFrag-compatible donor per scan in archive order."""
    scans, pair_owners = pairs["scan"], pairs["owner"]
    if (scans.ndim != 2 or scans.shape != pair_owners.shape or scans.shape[1] != 2
            or (scans < 0).any() or (scans >= len(raw)).any()):
        raise ValueError("invalid physical matched-control array")
    member = scan_member[scans]
    left, right = member.T
    eligible = ((member >= 0).all(axis=1) & (owners[member] == pair_owners).all(axis=1)
                & (keys[left] != keys[right]) & (formulas[left] == formulas[right])
                & (raw.adduct_id[scans] >= 0).all(axis=1))
    for field in ("adduct_id", "domain_id"):
        ids = getattr(raw, field)
        eligible &= ids[scans[:, 0]] == ids[scans[:, 1]]
    e180 = raw.lib_id == E180_ID
    eligible &= e180[scans[:, 0]] == e180[scans[:, 1]]
    left, right = scans[eligible].T
    source, target = np.r_[left, right], np.r_[right, left]
    source, first = np.unique(source, return_index=True)
    wrong = np.full(len(raw), -1, dtype=np.int32)
    wrong[source] = target[first]
    return wrong


def bag_rows(truth_row, truth_key, preferred, candidates, n_rivals):
    """Select owner-specific neighbors, then same-formula proxies with distinct keys."""
    selected = {truth_key: truth_row}
    seen = {truth_row}
    for row, key in chain(preferred, candidates):
        if len(selected) == n_rivals + 1:
            break
        if key not in selected and row not in seen:
            selected[key] = row
            seen.add(row)
    return selected


@dataclass(frozen=True)
class Caps:
    """Fixed widths when positive, or power-of-two padding with zero."""

    atoms: int = 0
    fragments: int = 0
    peaks: int = 0
    wl_radii: int = 3

    def __post_init__(self):
        if min(self.atoms, self.fragments, self.peaks) < 0 or self.wl_radii < 1:
            raise ValueError("invalid physics padding widths")


DEFAULT_CAPS = Caps()


def padded(name: str, cap: int, observed: int, minimum: int) -> int:
    if cap and observed > cap:
        raise ValueError(f"{name} capacity {cap} cannot hold {observed} physical entries")
    return cap or max(minimum, 1 << max(0, observed - 1).bit_length())


def _move_batch(batch, device):
    return replace(batch, **{
        item.name: value.to(device, non_blocking=True)
        for item in fields(batch)
        if torch.is_tensor(value := getattr(batch, item.name))
    })


class PhysicsInputs(NamedTuple):
    mol: MolBatch
    spec: SpecAnalogBatch
    frag_counts: torch.Tensor
    scan_delta: torch.Tensor
    scan_charge: torch.Tensor
    native_ce: torch.Tensor
    peak_features: torch.Tensor | None = None

    @property
    def scan_domain(self) -> torch.Tensor | None:
        return self.spec.scan_domain

    def to(self, device):
        return self._replace(mol=_move_batch(self.mol, device), frag_counts=self.frag_counts.to(device, non_blocking=True),
                             **self.scan_to(device))

    def scan_to(self, device):
        return {"spec": _move_batch(self.spec, device),
                "scan_delta": self.scan_delta.to(device, non_blocking=True),
                "scan_charge": self.scan_charge.to(device, non_blocking=True),
                "native_ce": self.native_ce.to(device, non_blocking=True),
                "peak_features": (None if self.peak_features is None else
                                  self.peak_features.to(device, non_blocking=True))}


class FitBatch(NamedTuple):
    real: PhysicsInputs
    wrong: PhysicsInputs
    rank_valid: torch.Tensor
    wrong_valid: torch.Tensor
    wrong_rows: torch.Tensor

    def to(self, device):
        real = self.real.to(device)
        wrong = self.wrong._replace(mol=real.mol, frag_counts=real.frag_counts, **self.wrong.scan_to(device))
        return FitBatch(real, wrong, real.mol.cand_valid, self.wrong_valid.to(device, non_blocking=True),
                        self.wrong_rows.to(device, non_blocking=True))


class FitSlates(NamedTuple):
    rows: np.ndarray
    keys: np.ndarray
    valid: np.ndarray


class GraphFragments:
    """Small read-through cache over immutable packed graph and subformula arrays."""

    def __init__(self, store: PackedStore, capacity: int = 1024, *, max_cuts: int = 2):
        if not 0 <= max_cuts <= MAX_K:
            raise ValueError(f"cut limit must be in [0, {MAX_K}]")
        self.store = store
        self.max_cuts = max_cuts
        self.record = lru_cache(maxsize=capacity)(self._record)

    def _record(self, row: int):
        st = self.store
        atoms = st.atoms(row)
        start, stop = st.code_off[row:row + 2]
        code = st.code[start:stop].reshape(len(atoms), len(atoms))
        frag = read_fragments(st, row, len(atoms), self.max_cuts)
        return atoms, code, frag.mask, frag.counts, frag.mass, frag

    def batch(self, rows, formula_id, cand_valid, caps: Caps):
        records = {int(row): self.record(int(row)) for row in np.unique(rows[cand_valid])}
        b, k = rows.shape
        a = padded("atom", caps.atoms, max((len(x[0]) for x in records.values()), default=0), 8)
        f = padded("fragment", caps.fragments, max((len(x[4]) for x in records.values()), default=0), 16)
        atoms = np.zeros((b, k, a, self.store.atom_feat.shape[-1]), np.float32)
        pair = np.zeros((b, k, a, a), np.int64)
        atom_valid = np.zeros((b, k, a), bool)
        geometry = FragmentBatchArrays(b, k, f, a)
        for bi, ki in np.argwhere(cand_valid):
            atom, code, _, _, _, frag = records[int(rows[bi, ki])]
            na = len(atom)
            if not na:
                raise ValueError(f"candidate row {rows[bi, ki]} has an empty graph")
            atoms[bi, ki, :na] = atom
            pair[bi, ki, :na, :na] = code
            atom_valid[bi, ki, :na] = True
            geometry.write(bi, ki, frag)
        t = torch.from_numpy
        # WL uniqueness is outside this physical component probe. No structure
        # identity or catalogue feature is introduced by this placeholder.
        wl = torch.zeros((b, k, a, caps.wl_radii), dtype=torch.long)
        mol = MolBatch(t(atoms), t(atom_valid), t(pair), wl, t(cand_valid), t(formula_id), **geometry.mol_fields())
        return mol, t(geometry.counts)


class Spectra:
    """Per-acquisition exact m/z, known ramp, and elemental adduct deltas."""

    def __init__(self, store: SpectrumStore, native_features: NativePeakFeatures | None = None, capacity: int = 4096):
        self.store = store
        self.native_features = native_features
        self.record = lru_cache(maxsize=capacity)(self._record)
        parsed = [parse_adduct(name) for name in store.adducts.names]
        if any(item is None or item.n_mol != 1 for item in parsed):
            raise ValueError("only signed single-molecule adduct vocabularies are supported")
        self.deltas = np.asarray([formula_vector(dict(item.delta)) for item in parsed])
        self.charges = np.asarray([item.charge for item in parsed], dtype=np.int64)

    def peak_width(self, rows) -> int:
        off = self.store.peak_off
        return int((off[rows + 1] - off[rows]).max(initial=0))

    def _record(self, row: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mass, values = self.store.peaks(row)
        if not len(mass) or (values < 0).any() or not np.isfinite(values).all() or not values.any():
            raise ValueError(f"invalid peak weights for signed acquisition {row}")
        pmz = self.store.precursor_mz[row]
        if not np.isfinite(mass).all() or (mass <= 0).any() or not np.isfinite(pmz) or pmz <= 0:
            raise ValueError(f"invalid peak or precursor m/z for signed acquisition {row}")
        if (mass[1:] < mass[:-1]).any():
            order = np.argsort(mass, kind="stable")
            mass, values = mass[order], values[order]
        weights = np.sqrt(values)
        features = None if self.native_features is None else self.native_features.aligned(row, mass)
        if features is None:
            features = peak_features(mass, values, pmz)
        return mass, weights / weights.sum(), features

    def batch(self, rows, width):
        raw = self.store
        b = len(rows)
        mz = np.zeros((b, width), np.float64)
        intensity = np.zeros((b, width), np.float32)
        valid = np.zeros((b, width), bool)
        features = np.zeros((b, width, N_PEAK_FEATURES), np.float32)
        for i, row in enumerate(rows):
            if row < 0:
                continue
            mass, weights, peak_feat = self.record(int(row))
            n = len(mass)
            if n > width:
                raise ValueError(f"peak width {width} cannot hold {n} entries for signed acquisition {row}")
            intensity[i, :n] = weights
            mz[i, :n], valid[i, :n] = mass, True
            features[i, :n] = peak_feat
        ids = raw.adduct_id[rows.clip(min=0)]
        if ((ids < 0) & (rows >= 0)).any():
            raise ValueError("signed acquisition lacks a registered adduct")
        adduct = np.where(rows >= 0, ids, 0).astype(np.int64)
        charge = self.charges[adduct]
        delta = np.where(rows[:, None] >= 0, self.deltas[adduct], 0)
        charge = np.where(rows >= 0, charge, 0)
        pmz = np.where(rows >= 0, raw.precursor_mz[rows.clip(min=0)], 0)
        domain = getattr(raw, "domain_id", None)
        scan_domain = None if domain is None else np.where(rows >= 0, domain[rows.clip(min=0)], 0).astype(np.int64)
        if not np.isfinite(pmz).all():
            raise ValueError("signed acquisition lacks a finite precursor m/z")
        ce = raw.ce[rows.clip(min=0)].copy()
        ce[rows < 0] = np.nan
        # Module 1's public contract has a fixed triplet. The full signed ramp
        # remains available in native_ce for the isolated physics experiment.
        triplet = ce[:, :3].copy()
        scan = np.zeros((b, width), np.int64)
        t = torch.from_numpy
        spec = SpecAnalogBatch(t(mz), t(intensity), t(scan), t(valid), t(adduct[:, None]),
                               t(triplet[:, None]), t(pmz[:, None]), t(np.sign(charge)[:, None]),
                               scan_domain=None if scan_domain is None else t(scan_domain[:, None]))
        return spec, t(delta[:, None]), t(charge[:, None]), t(ce[:, None]), t(features)


class FitData:
    def __init__(self, *, max_cuts: int = 2, source: SignedFit | None = None):
        if source is None:
            source = open_signed_fit()
        self.spectra = Spectra(source.raw, source.peak_features)
        self.graph = GraphFragments(PackedStore(source.packed), max_cuts=max_cuts)
        self.binding = source.binding
        self.binding["max_cuts"] = max_cuts
        members = source.members
        self.owners = members["mol_id"].to_numpy()
        self.groups = members["group"].to_numpy()
        self.formulas = members["formula"].to_numpy()
        self.keys = members["key"].to_numpy()
        self.rows = members["row"].to_numpy()
        self.scan_counts = members["spectra"].list.len().to_numpy().astype(np.int64)
        self.scan_starts = np.r_[0, self.scan_counts.cumsum()[:-1]]
        self.scans = members["spectra"].explode(empty_as_null=False).to_numpy()
        self.scan_member = np.full(len(source.raw), -1, dtype=np.int32)
        self.scan_member[self.scans] = np.repeat(np.arange(len(members), dtype=np.int32), self.scan_counts)
        self.wrong_scan = matched_controls(source.pairs, self.scan_member, self.owners, self.keys,
                                           self.formulas, source.raw)
        self.binding["eligible_wrong_scans"] = int((self.wrong_scan >= 0).sum())
        off = self.graph.store.atom_off
        rival_rows = source.candidates["row"].to_numpy()
        if ((self.rows < 0).any() or (self.rows >= len(off) - 1).any()
                or (off[self.rows + 1] <= off[self.rows]).any()):
            raise ValueError("signed V4 truth lacks a physical graph")
        if (rival_rows < 0).any() or (rival_rows >= len(off) - 1).any():
            raise ValueError("signed V4 rival row is outside its physical graph space")
        available = off[rival_rows + 1] > off[rival_rows]
        self.binding["rivals_with_graph"] = int(available.sum())
        sorted_rivals = source.candidates.filter(available).sort(
            ["near_proxy", "measured", "row"], descending=[True, True, False], maintain_order=True,
        )
        by_group, by_owner = {}, {}
        for group, formula, row, key, owner in sorted_rivals.select(
            "group", "formula", "row", "key", "near",
        ).iter_rows():
            pair = row, key
            by_group.setdefault((group, formula), []).append(pair)
            if owner >= 0:
                by_owner.setdefault((group, formula, owner), []).append(pair)
        self.candidates = by_group
        self.nearest = by_owner
        self._slates = lru_cache(maxsize=1)(self._all_slates)

    def _select_slates(self, indices, rivals):
        rows = np.zeros((len(indices), rivals + 1), dtype=np.int64)
        keys = np.full(rows.shape, None, dtype=object)
        valid = np.zeros_like(rows, dtype=bool)
        for i, index in enumerate(indices):
            group = self.groups[index], self.formulas[index]
            preferred = self.nearest.get((*group, self.owners[index]), ())
            selected = bag_rows(self.rows[index], self.keys[index], preferred, self.candidates.get(group, ()), rivals)
            n = len(selected)
            rows[i, :n] = list(selected.values())
            keys[i, :n] = list(selected)
            valid[i, :n] = True
        return FitSlates(rows, keys, valid)

    def _all_slates(self, rivals):
        return self._select_slates(np.arange(len(self.rows)), rivals)

    def _slate_widths(self, slates):
        rows, _, valid = slates
        packed = self.graph.store
        atoms, fragments = (
            np.where(valid, off[rows + 1] - off[rows], 0).max(axis=1)
            for off in (packed.atom_off, packed.frag_off)
        )
        return atoms, np.frexp(fragments - 1)[1]

    def _batch(self, indices, scans, rivals, caps, slates=None):
        b = len(indices)
        rows, keys, valid = (
            self._select_slates(indices, rivals) if slates is None else FitSlates(*(a[indices] for a in slates))
        )
        wrong = self.wrong_scan[scans]
        donors = self.scan_member[wrong.clip(min=0)]
        wrong_valid = valid & (wrong[:, None] >= 0) & (keys != self.keys[donors, None])
        formula = np.where(valid, 0, -1).astype(np.int64)
        mol, counts = self.graph.batch(rows, formula, valid, caps)
        active = np.flatnonzero(wrong_valid.sum(axis=-1) >= 2)
        # Use size lanes for controls and avoid an auxiliary pass over every
        # unchanged scan. All unused lanes carry a masked empty scan.
        n_wrong = b if caps.atoms and caps.fragments and caps.peaks else min(b, padded("wrong scan", 0, len(active), 2))
        wrong_rows = np.zeros(n_wrong, np.int64)
        wrong_rows[:len(active)] = active
        wrong_scans = np.full(n_wrong, -1, np.int64)
        wrong_scans[:len(active)] = wrong[active]
        control_valid = np.zeros((n_wrong, rivals + 1), bool)
        control_valid[:len(active)] = wrong_valid[active]
        real_width = padded("peak", caps.peaks, self.spectra.peak_width(scans), 16)
        wrong_width = padded("peak", caps.peaks, self.spectra.peak_width(wrong[active]), 16)
        real = self.spectra.batch(scans, real_width)
        null = self.spectra.batch(wrong_scans, wrong_width)
        return FitBatch(PhysicsInputs(mol, real[0], counts, *real[1:]), PhysicsInputs(mol, null[0], counts, *null[1:]),
                        mol.cand_valid, torch.from_numpy(control_valid), torch.from_numpy(wrong_rows))

    def batches(self, batch_size: int, rivals: int, steps: int, caps: Caps = DEFAULT_CAPS, workers: int = 1,
                *, owner_indices: np.ndarray | None = None, start_step: int = 0, bucket_fragments: bool = False):
        """Use a deterministic measured scan per owner visit and physical wrong-spectrum donors."""
        if min(batch_size, workers) < 1 or min(rivals, steps, start_step) < 0 or batch_size > len(self.rows):
            raise ValueError("invalid SpecWorld fit batch geometry")
        if owner_indices is not None and (
            owner_indices.ndim != 1 or owner_indices.dtype.kind not in "iu" or not len(owner_indices)
            or owner_indices.min() < 0 or owner_indices.max() >= len(self.rows)
            or len(np.unique(owner_indices)) != len(owner_indices)
        ):
            raise ValueError("fit owner indices must be a nonempty unique subset of signed owners")
        if not steps:
            return
        slates = self._slates(rivals) if bucket_fragments else None
        widths = None if slates is None else self._slate_widths(slates)
        jobs = islice(self._owner_batches(batch_size, start_step + steps, owner_indices, widths), start_step, None)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            for indices, scans in jobs:
                pending.append(pool.submit(self._batch, indices, scans, rivals, caps, slates))
                if len(pending) > workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()

    def _owner_batches(self, batch_size, steps, owners=None, widths=None):
        if steps == 0:
            return
        rng = np.random.default_rng(SEED)
        offsets = rng.integers(self.scan_counts)
        owners = len(self.rows) if owners is None else owners
        peak_off = self.spectra.store.peak_off
        if widths is None:
            atom_off = self.graph.store.atom_off
            atom_counts = atom_off[self.rows + 1] - atom_off[self.rows]
        else:
            atom_counts, fragment_lanes = widths
        emitted = 0
        while emitted < steps:
            scan = self.scans[self.scan_starts + offsets]
            offsets = (offsets + 1) % self.scan_counts
            order = rng.permutation(owners)
            peak_counts = peak_off[scan + 1] - peak_off[scan]
            # Pool a bounded shuffled window before batching by approximate
            # attention and fragment cost. The all-cut offset bounds the
            # fragment width even when a fit selects fewer cuts.
            peak_lanes = np.frexp(peak_counts - 1)[1]
            window_size = 64 * batch_size
            for start in range(0, len(order), window_size):
                window = order[start:start + window_size]
                keys = (atom_counts[window], peak_lanes[window])
                if widths is not None:
                    keys = (*keys, fragment_lanes[window])
                window = window[np.lexsort(keys)]
                starts = np.arange(0, len(window), batch_size)
                # Retain the incomplete batch at the epoch boundary.
                shuffle = len(starts) - (len(window) % batch_size != 0)
                starts[:shuffle] = rng.permutation(starts[:shuffle])
                for left in starts:
                    ix = window[left:left + batch_size]
                    yield ix, scan[ix]
                    emitted += 1
                    if emitted == steps:
                        return


PANELS = ("w1", "np500-table", "np500-table_perm", "np500-k128", "h1-k128")
K64 = ("np500-table", "np500-table_perm")
STAGES = Path("tmp/path_ion_fit_20261126")
FORWARD = Path("tmp/codex_fwd_cascade_20261127/held-scores")
FORWARD_SHA = "408ea55f3472412005701eaac536f1af6484edd664cfcae3434b14019d4b2641"
FORWARD_CHECKPOINT = "f6bc19850481ab8b46c29cc65816e1f1a4742702b9f3343c1b8f93c66b15a7be"
FEATURES = Path("tmp/forward_v3_20261126/held-peak-features")


@dataclass
class Panel:
    name: str
    bags: pl.DataFrame
    rows: pl.DataFrame
    graph: GraphFragments
    spectra: Spectra
    cell: np.ndarray
    mol: np.ndarray
    scan: np.ndarray
    physical: dict

    def batches(self, batch_size: int, candidates: int, caps: Caps = DEFAULT_CAPS):
        """Yield candidate chunks of one physical scan and their final score-row ordinals."""
        if batch_size < 1 or candidates < 1:
            raise ValueError("panel batches need positive row and candidate counts")
        bags = self.rows["bag_id"].to_numpy()
        fs = self.rows["formula"].to_numpy()
        order = np.lexsort((self.cell, self.scan, bags[self.cell]))
        scans = self.scan[order]
        query = bags[self.cell[order]]
        dividers = np.r_[0, np.flatnonzero((scans[1:] != scans[:-1]) | (query[1:] != query[:-1])) + 1, len(order)]
        # Bound reordering to a local window so repeated molecules reuse the
        # same cached records. The exact 2-cut width matters more than the
        # all-cuts store offset, especially on heavy, highly cyclic drawings.
        window = []
        for start, stop in zip(dividers[:-1], dividers[1:], strict=True):
            for p in range(start, stop, candidates):
                window.append(order[p:min(p + candidates, stop)])
                if len(window) == batch_size * 8:
                    yield from self._tiles(window, fs, batch_size, candidates, caps)
                    window.clear()
        if window:
            yield from self._tiles(window, fs, batch_size, candidates, caps)

    def _tiles(self, window, fs, batch_size, candidates, caps):
        if all((caps.atoms, caps.fragments, caps.peaks)):
            ordered = window
        else:
            peak_off = self.spectra.store.peak_off

            def shape(chunk):
                records = [self.graph.record(int(row)) for row in self.mol[chunk]]
                scan = self.scan[chunk[0]]
                return (
                    padded("fragment", caps.fragments, max(len(r[2]) for r in records), 16),
                    padded("atom", caps.atoms, max(len(r[0]) for r in records), 8),
                    padded("peak", caps.peaks, int(peak_off[scan + 1] - peak_off[scan]), 16),
                )

            ordered = sorted(window, key=shape)
        for i in range(0, len(ordered), batch_size):
            yield self._batch(ordered[i:i + batch_size], fs, batch_size, candidates, caps)

    def _batch(self, units, fs, batch_size, candidates, caps):
        rows = np.zeros((batch_size, candidates), dtype=np.int64)
        cell = np.full_like(rows, -1)
        formula = np.full_like(rows, -1)
        scans = np.full(batch_size, -1, np.int64)
        for i, chunk in enumerate(units):
            size = len(chunk)
            cell[i, :size], rows[i, :size], scans[i] = self.cell[chunk], self.mol[chunk], self.scan[chunk[0]]
            _, formula[i, :size] = np.unique(fs[cell[i, :size]], return_inverse=True)
        mol, counts = self.graph.batch(rows, formula, cell >= 0, caps)
        width = padded("peak", caps.peaks, self.spectra.peak_width(scans[scans >= 0]), 16)
        spec, *acquisition = self.spectra.batch(scans, width)
        return PhysicsInputs(mol, spec, counts, *acquisition), cell


def _panel_bags(data, name, inputs, bindings, ledger, archive, release):
    if name not in K64:
        source = next(Path(p) for p in bindings if p.endswith(f"/eval/{name}/bags.parquet"))
        bags = pl.read_parquet(inputs.bind(source, bindings[str(source)])).filter(variant="primary")
        exact_identity(ledger, bags, ("bag_id", "qid"), name)
        return bags.select("bag_id", "qid", "spectra", "mass", "truth_formula", "truth_key",
                           *(("pool",) if name == "w1" else ()))
    labels = next(Path(p) for p in bindings if p.endswith("/np500-native/panel.parquet"))
    queries = next(Path(p) for p in bindings if p.endswith("/queries.parquet"))
    bags = pl.read_parquet(inputs.bind(queries, bindings[str(queries)])).with_columns(bag_id=pl.col("qid"))
    exact_identity(ledger, bags, ("bag_id", "qid"), name)
    truth = pl.read_parquet(inputs.bind(labels, bindings[str(labels)]), columns=["qid", "mkey", "is_true"])
    truth = truth.filter("is_true").select("qid", pl.col("mkey").alias("truth_key")).unique()
    k128 = data / STAGES / "eval-bounded/np500-k128/manifest.json"
    marker = read(inputs.bind(archive / "np500-k128.json", release["panels"]["np500-k128"]))
    bound = read(inputs.bind(k128, marker["binding"]["stage"]))["bindings"]
    meta_path = next(Path(p) for p in bound if p.endswith("/eval/np500-k128/bags.parquet"))
    meta = pl.read_parquet(inputs.bind(meta_path, bound[str(meta_path)])).filter(variant="primary")
    joined = (bags.join(truth, on="qid", validate="1:1")
              .join(meta.select("qid", "truth_key", "mass", "truth_formula"),
                    on=["qid", "truth_key"], how="left", validate="1:1")
              .select("bag_id", "qid", "spectra", "mass", "truth_formula", "truth_key"))
    if joined.height != bags.height or joined["truth_formula"].null_count():
        raise ValueError(f"{name}: incomplete signed table truths")
    return joined


def _slices(panel_bags, raw):
    scans = np.unique(np.asarray(panel_bags["spectra"].explode(empty_as_null=False), np.int64))
    names = np.array(raw.adducts.names, dtype=object)
    adduct_ids = raw.adduct_id[scans]
    lookup = {int(scan): names[i] if i >= 0 else raw.meta["adduct"][int(scan)]
              for scan, i in zip(scans, adduct_ids, strict=True)}
    flags = []
    for scan_ids in panel_bags["spectra"].to_list():
        adducts = sorted({lookup[x] for x in scan_ids})
        ce_count = np.isfinite(raw.ce[np.asarray(scan_ids, np.int64)]).sum(-1)
        flags.append((adducts, "[M+Na]+" in adducts, "[M+Cl]-" in adducts, bool((ce_count > 1).any()),
                      bool((ce_count == 0).any()), len(scan_ids) > 1))
    cohorts = pl.DataFrame(flags, schema=[
        ("adducts", pl.List(pl.Utf8)), ("sodium", pl.Boolean), ("chloride", pl.Boolean),
        ("ramped_ce", pl.Boolean), ("missing_ce", pl.Boolean), ("multi_acquisition", pl.Boolean),
    ], orient="row")
    return panel_bags.hstack(cohorts).with_columns(
        heavy=pl.col("mass") >= 550., halogen=pl.col("truth_formula").str.contains(r"Br|Cl"),
    )


def open_panel(
    name: str, inputs: Inputs, data: Path = Path("data"), *, max_cuts: int = 2, load_native_features: bool = True,
) -> Panel:
    """Bind the five Forward-v4.0 lanes and preserve their native scorer rows."""
    if name not in PANELS:
        raise ValueError(f"unknown signed physics panel {name}")
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    archive = data / FORWARD
    release = read(inputs.bind(archive / "scores.json", FORWARD_SHA))
    if release["binding"]["checkpoint"]["sha256"] != FORWARD_CHECKPOINT or set(release["panels"]) != set(PANELS):
        raise ValueError("unexpected Forward-v4.0 baseline release")
    marker = read(inputs.bind(archive / f"{name}.json", release["panels"][name]))
    if (marker["binding"]["panel"] != name
            or any(marker["binding"][k] != v for k, v in release["binding"].items())):
        raise ValueError(f"{name}: baseline lane disagrees with release")
    stage = data / STAGES / ("eval" if name == "w1" else "eval-bounded") / name
    layout = read(inputs.bind(stage / "manifest.json", marker["binding"]["stage"]))
    if layout["panel"] != name or layout["format"] != "path-ion-eval-input-v1":
        raise ValueError(f"{name}: malformed physical stage")
    ordinals = ("cell_index.npy", "i_mol.npy", "i_spec.npy")
    for file in ("rows.parquet", "bags.parquet", *ordinals):
        if receipt.file_identity(stage / file) != layout["outputs"][file]:
            raise ValueError(f"{name}: physical stage changed: {file}")
    rows = pl.read_parquet(stage / "rows.parquet")
    ledger = pl.read_parquet(stage / "bags.parquet")
    cell, mol, scan = (np.asarray(np.load(stage / f, mmap_mode="r", allow_pickle=False)) for f in ordinals)
    if (len(rows) != marker["rows"] or len(ledger) != layout["counts"]["bags"]
            or not len(cell) == len(mol) == len(scan) == marker["instances"]
            or not np.array_equal(rows["cell_index"].to_numpy(), np.arange(len(rows)))
            or cell.min() < 0 or cell.max() >= len(rows) or not np.array_equal(rows["row"].to_numpy()[cell], mol)):
        raise ValueError(f"{name}: inconsistent physical ordinals")

    bindings = layout["bindings"]
    graph_path, = (Path(p) for p in bindings if p.endswith("/packed/packed.json"))
    inputs.bind(graph_path, bindings[str(graph_path)])
    graph = GraphFragments(PackedStore(graph_path.parent), max_cuts=max_cuts)
    n_atoms = graph.store.atom_off
    if mol.min() < 0 or mol.max() >= len(n_atoms) - 1 or (n_atoms[mol + 1] <= n_atoms[mol]).any():
        raise ValueError(f"{name}: candidate lacks a physical graph")
    packed_scan = Path(layout["spectra"])
    witness = packed_scan / "ce.npy", layout["spectra_stamps"]["ce.npy"]
    evidence = next((Path(p) for p in bindings if p.endswith("/evidence.json")), None)
    if evidence is not None:
        proof = read(inputs.bind(evidence, bindings[str(evidence)]))
        for file in PACKED_FILES:
            if file != "packed.json":  # Later metadata is bound by the stage digest above.
                match_identity(graph_path.parent / file, proof["table_files"][f"packed/{file}"], witness)

    sidecar = data / FEATURES / ("np500-table" if name == "np500-k128" else name) / "manifest.json"
    link = read(inputs.bind(sidecar, marker["binding"]["peaks"]))
    raw_path = Path(link["raw_path"])
    if Path(link["packed_path"]).resolve() != packed_scan.resolve():
        raise ValueError(f"{name}: inconsistent peak and stage scan spaces")
    for file, stamp in link["raw"].items():
        match_identity(raw_path / file, stamp, witness)
    raw = SpectrumStore(raw_path)
    if scan.min() < 0 or scan.max() >= len(raw) or list(raw.adducts.names) != layout["adducts"]:
        raise ValueError(f"{name}: inconsistent raw scan ordinals or adduct vocabulary")
    selected = np.unique(scan)
    for field in ("ce", "adduct_id", "domain_id"):
        file = f"{field}.npy"
        match_identity(packed_scan / file, layout["spectra_stamps"][file], witness)
        archived = np.load(packed_scan / file, mmap_mode="r", allow_pickle=False)
        if not np.array_equal(getattr(raw, field)[selected], archived[selected], equal_nan=True):
            raise ValueError(f"{name}: physical {field} changed")
    for file in ("ce.npy", "meta.parquet", "adducts.txt"):
        inputs.bind(raw_path / file)
    bags = _slices(_panel_bags(data, name, inputs, bindings, ledger, archive, release), raw)
    forward = pl.read_parquet(inputs.bind(archive / f"{name}.parquet", marker["output"]))
    forward = forward.select(*[pl.col(c).cast(rows.schema[c], strict=True) for c in PHYSICAL],
                             pl.col("forward_v3_ll").alias("forward_v4"), "scan_count")
    exact_identity(rows, forward, PHYSICAL, f"{name} Forward-v4.0")
    counts = np.bincount(cell, minlength=len(rows))
    rows = rows.join(forward, on=PHYSICAL, validate="1:1", maintain_order="left")
    if not np.array_equal(counts, rows["scan_count"].to_numpy()) or not rows["forward_v4"].is_finite().all():
        raise ValueError(f"{name}: Forward-v4.0 score coverage changed")
    physical = {file: receipt.file_identity(graph_path.parent / file) for file in PACKED_FILES}
    native = NativePeakFeatures.open(sidecar, packed_scan) if load_native_features else None
    spectra = Spectra(raw, native)
    return Panel(name, bags, rows, graph, spectra, cell, mol, scan, physical)
