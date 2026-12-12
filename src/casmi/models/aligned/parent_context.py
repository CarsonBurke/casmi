"""Fit-only four-slot parent tapes for the aligned molecule writer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.aligned.pack import ROLE_TRAIN, WriterPack
from casmi.aligned.writer import N_ELEMENTS

ARMS = ("measured", "db", "mixed")
FIT = 1
SELECTION = 2
MEASURED = 1
DATABASE = 2
SLOTS = 4
SPELLING_ARRAYS = ("m_sp", "sp_off", "sp_tok", "m_formula")
ANALOG_ARRAYS = ("adduct_carrier", "clean_lib", "cc_off", "cc_mz", "cc_w", "train_nb", "train_sim",
                 "m_mass", "m_e180", "m_canon_len")


def require_array_identities(root: Path, proof: dict, names: tuple[str, ...]) -> None:
    """Match the producer's physical-file witness before reading the mmap arrays."""
    for name in names:
        path = (root / f"{name}.npy").resolve(strict=True)
        s = path.stat()
        observed = {"path": str(path), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns,
                    "ino": s.st_ino, "dev": s.st_dev}
        if proof.get(name) != observed:
            raise ValueError(f"parent source array differs from its fit receipt: {path}")


@dataclass(frozen=True)
class ParentFit:
    """The recipe pins an independently admitted fit tape and one of its arms."""

    path: Path
    sha256: str
    arm: str

    def __post_init__(self) -> None:
        if self.arm not in ARMS or not self.sha256:
            raise ValueError("parent context requires a measured, db or mixed arm and a pinned fit receipt")

    def verify(self, pack: WriterPack, analog_store: Path) -> dict:
        """Verify the fit and carrier embargo before opening any parent arrays."""
        meta_path = self.path / "meta.json"
        if receipt.file_digest(meta_path)["sha256"] != self.sha256:
            raise ValueError("parent fit receipt does not match the recipe SHA-256")
        meta = json.loads(meta_path.read_text())
        config = meta["config"]
        if (meta.get("format") != "c3-mixed-fit-pack-v2" or config.get("scope") != "fit-selection"
                or config.get("arms") != list(ARMS) or config.get("width") != SLOTS
                or not pack.guard or config.get("writer_pack_cohort_sha256") != pack.guard["cohort_sha256"]):
            raise ValueError("parent context requires the matching guarded writer fit cohort")
        analog_meta = analog_store / "meta.json"
        inputs = meta["inputs"]
        closure = inputs.get("copy_closure", {})
        if (not closure.get("v3_proof", {}).get("sha256") or not closure.get("root_count")
                or closure.get("c3_guard_rows", {}).get("sha256") != pack.guard["inputs"]["guard_rows"]["sha256"]):
            raise ValueError("parent tape does not bind the full registered physical copy closure")
        for key, name in (("fit_guard", "fit_guard.json"), ("pack_molecules", "molecules.parquet"),
                          ("pack_spectra", "spectra.parquet"), ("roles", "s_role.npy"), ("vocab", "vocab.json")):
            require_digest(pack.path / name, inputs[key])
        require_digest(analog_meta, inputs["analog_source"]["meta"])
        analog = json.loads(analog_meta.read_text())
        audit = analog["audit"]
        if (analog["version"] != "v4_clean_self_contained_modcos_modent"
                or Path(analog["pack"]).resolve() != pack.path.resolve()
                or analog["pack_cohort_sha256"] != pack.guard["cohort_sha256"]
                or any(analog[f"{name}_sha256"] != pack.guard["inputs"][name]["sha256"]
                       for name in ("guard_keys", "guard_rows"))
                or audit["legacy_v1_v2_used"] is not False
                or any(audit[name] != 0 for name in ("guarded_train_scans_in_cc", "forbidden_keys_in_clean_lib",
                                                     "train_nb_embargo_hits", "eval_analogs_embargo_hits"))):
            raise ValueError("parent fit carrier evidence does not satisfy the writer embargo")
        require_array_identities(analog_store, inputs["analog_source"]["bank"], ANALOG_ARRAYS)
        require_array_identities(pack.path, inputs["analog_source"]["spelling"], SPELLING_ARRAYS)
        return meta

    def open(self, pack: WriterPack, analog_store: Path) -> ParentArrays:
        meta = self.verify(pack, analog_store)
        files = {name: require_digest(self.path / name, meta["outputs"][name]) for name in (
            "slots.npy", "slot_kind.npy", "role.npy", "db_tok.npy", "db_off.npy", "db_formula.npy",
            "query_scan_off.npy", "query_scan_rows.npy",
        )}
        arr = {name.removesuffix(".npy"): np.load(path, mmap_mode="r", allow_pickle=False)
               for name, path in files.items()}
        return ParentArrays.checked(pack, self.arm, meta["config"]["max_scans"], **arr)


class ParentArrays(NamedTuple):
    slots: np.ndarray
    kind: np.ndarray
    db_tok: np.ndarray
    db_off: np.ndarray
    db_formula: np.ndarray
    mols: np.ndarray
    scan_off: np.ndarray
    scans: np.ndarray

    @classmethod
    def checked(cls, pack: WriterPack, arm: str, max_scans: int, *, slots, slot_kind, role, db_tok, db_off,
                db_formula, query_scan_off, query_scan_rows) -> ParentArrays:
        n = len(pack.m_formula)
        shape = (n, len(ARMS), SLOTS)
        if (slots.shape != shape or slots.dtype != np.int32 or slot_kind.shape != shape or slot_kind.dtype != np.uint8
                or role.shape != (n,) or role.dtype != np.uint8 or not np.isin(role, (0, FIT, SELECTION)).all()):
            raise ValueError("parent tape does not follow the writer molecule ordinals and four-slot layout")
        banks = np.asarray([[MEASURED] * SLOTS, [DATABASE] * SLOTS, [MEASURED, MEASURED, DATABASE, DATABASE]])
        if (not ((slot_kind == 0) | (slot_kind == banks)).all() or
                not (np.where(slot_kind == 0, slots == -1, slots >= 0)).all()):
            raise ValueError("parent tape tags do not match the three declared arm layouts")
        is_measured = slot_kind == MEASURED
        donor = slots[is_measured]
        target = np.nonzero(is_measured)[0]
        if (np.any(donor >= n) or np.any(donor == target) or
                np.any((role[target] == FIT) & (role[donor] == SELECTION))):
            raise ValueError("parent tape contains invalid or locally held measured donors")
        if (db_off.ndim != 1 or not len(db_off) or db_off.dtype != np.int64 or db_off[0] != 0
                or db_off[-1] != len(db_tok) or np.any(np.diff(db_off) <= 0) or db_tok.ndim != 1 or db_tok.dtype != np.uint8
                or np.any(db_tok >= len(pack.vocab.tokens)) or np.any(db_tok == pack.vocab.pad)
                or db_formula.shape != (len(db_off) - 1, N_ELEMENTS) or db_formula.dtype != np.int16
                or np.any(slots[slot_kind == DATABASE] >= len(db_off) - 1)):
            raise ValueError("parent tape has bad database tokens, formula rows or references")
        if (max_scans < 1 or query_scan_off.shape != (n + 1,) or query_scan_off.dtype != np.int64
                or query_scan_rows.ndim != 1 or query_scan_rows.dtype.kind not in "iu"
                or query_scan_off[0] != 0 or query_scan_off[-1] != len(query_scan_rows)):
            raise ValueError("parent tape does not identify the registered physical scans")
        counts = np.diff(query_scan_off)
        if (np.any(counts < 0) or np.any(counts > max_scans) or not np.array_equal(counts > 0, role > 0)
                or np.any(query_scan_rows < 0) or np.any(query_scan_rows >= len(pack.s_role))):
            raise ValueError("parent tape scan ranges disagree with its fit or selection roles")
        owners = np.repeat(np.arange(n), counts)
        if (not np.array_equal(pack.s_mol[query_scan_rows], owners)
                or not ((pack.s_role[query_scan_rows] & ROLE_TRAIN) > 0).all()
                or len(np.unique(query_scan_rows)) != len(query_scan_rows)):
            raise ValueError("parent tape contains repeated, mismatched or guarded acquisitions")
        selection = pack.queries.filter(set="s1")["mol"].to_numpy()
        keys = pack.molecules["key"].to_numpy()
        if np.isin(keys[role > 0], keys[selection]).any():
            raise ValueError("parent tape overlaps the guarded blind writer selection queries")
        fit = role == FIT
        if not fit.any():
            raise ValueError("parent tape contains no fit queries")
        idx = ARMS.index(arm)
        return cls(slots[:, idx], slot_kind[:, idx], db_tok, db_off, db_formula, np.flatnonzero(fit),
                   np.r_[0, np.cumsum(counts[fit])], query_scan_rows[fit[owners]])

    def draw(self, mol: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Use a common position shuffle and uniformly sampled count in every arm."""
        order = rng.permutation(SLOTS)
        keep = rng.permutation(SLOTS) < rng.integers(SLOTS + 1)
        return np.where(keep, self.slots[mol, order], -1), np.where(keep, self.kind[mol, order], 0)

    def fill_database(self, v: dict[str, np.ndarray], i: int, indices: np.ndarray, kind: np.ndarray) -> None:
        """Supply the database drawing and formula through context only."""
        for j in np.flatnonzero(kind == DATABASE):
            row = int(indices[j])
            a, b = self.db_off[row:row + 2]
            if b - a <= v["c_tok"].shape[2]:
                v["c_tok"][i, j, :b - a] = self.db_tok[a:b]
                v["c_formula"][i, j] = self.db_formula[row]
