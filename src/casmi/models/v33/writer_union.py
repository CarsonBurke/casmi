"""Strictly masked, development-only Writer V5 proposal replay.

The input release has no labels. Canonical keys and fingerprints are cached on
the exact emitted drawing before the run. Native rank orders the append only.
It is never supplied to the model. The ordinary candidate prefix is immutable.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import polars as pl

from casmi.chem import ELECTRON, formula_mass, parse_formula
from casmi.v32.input import CleanQueryBag, load_test_bags

RECEIPT_SHA256 = "bc7e722b36bea61ad8dd2b40dcf9bfd04816b0324f89cfc1764ecb4f08fb0998"
TEST_SHA256 = "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92"
PROJECTION_SHA256 = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
PROVENANCE = {
    "test_sha256": TEST_SHA256,
    "writer_offers_sha256": RECEIPT_SHA256,
    "exclusions_sha256": "74f36871c7280585c70f9c87b122a4921c6fc2626ae96fd768bfc668cf10bf2f",
    "catalogue_exclusions_sha256": "701d07a6beaff50040b18312e723a5a8146fac656841cfd259c435bf3bdd9f63",
}
FIELDS = {
    "molecule_id": pl.String,
    "rank": pl.UInt16,
    "metric_key": pl.String,
    "smiles": pl.String,
    "formula": pl.String,
    "exact_mass": pl.Float64,
}


def _checked(path: Path, sha: str) -> Path:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Writer replay input changed: {path}")
    return path


def _bag_hash(bags: Sequence[CleanQueryBag]) -> bytes:
    # Same length-framed, dtype-sensitive binding as the served slate.
    from casmi.v33.serve_pipeline import _hash_value

    h = hashlib.sha256()
    _hash_value(h, tuple(bags))
    return h.digest()


def _mass(formula: str) -> float:
    suffix = re.search(r"([+-])(\d*)$", formula)
    charge = 0 if suffix is None else (1 if suffix[1] == "+" else -1) * int(suffix[2] or 1)
    return formula_mass(parse_formula(formula)) - charge * ELECTRON


def _validate(counts: pl.DataFrame, offers: pl.DataFrame, ids: Sequence[str]) -> None:
    if dict(counts.schema) != {"molecule_id": pl.String, "count": pl.UInt16} or dict(offers.schema) != FIELDS:
        raise ValueError("Unexpected writer payload columns")
    if any(counts.null_count().row(0)) or any(offers.null_count().row(0)):
        raise ValueError("Null writer fields")
    if (
        counts["molecule_id"].to_list() != list(ids)
        or sorted(set(ids)) != list(ids)
        or not counts["molecule_id"].str.contains("^[a-f0-9]{20}$").all()
    ):
        raise ValueError("Changed writer roster")
    n = counts["count"].to_numpy().astype(np.int64)
    if not (
        np.all(n <= 16)
        and n.sum() == len(offers)
        and np.array_equal(np.repeat(np.asarray(ids), n), offers["molecule_id"].to_numpy())
        and np.array_equal(
            offers["rank"].to_numpy(), np.arange(1, len(offers) + 1) - np.repeat(n.cumsum() - n, n)
        )
        and offers["metric_key"].str.contains("^[A-Z]{14}$").all()
        and not offers.select("molecule_id", "metric_key").is_duplicated().any()
        and (offers["smiles"].str.len_bytes() > 0).all()
        and (offers["formula"].str.len_bytes() > 0).all()
    ):
        raise ValueError("Changed writer keys, counts or native order")
    masses = {f: _mass(f) for f in offers["formula"].unique()}
    if not all(
        math.isclose(masses[f], m, rel_tol=0.0, abs_tol=1e-9) and m > 0
        for f, m in offers.select("formula", "exact_mass").iter_rows()
    ):
        raise ValueError("Writer formula/mass mismatch")


FEATURE_SHA256 = "0c07d92e275630ecaf56c5e4f0ea6e81de676d77221f64b58e387e60ebad6dd3"
FEATURE_DTYPE = np.dtype([("molecule_id", "S20"), ("rank", "u1"), ("key", "S14"), ("fp", "u1", (256,))])


def _features(offers: pl.DataFrame, values: np.ndarray) -> np.ndarray:
    """The isolated process never consults a corpus cache for writer rows."""
    if (
        values.dtype != FEATURE_DTYPE
        or values.shape != (len(offers),)
        or not np.array_equal(values["molecule_id"], offers["molecule_id"].to_numpy().astype("S20"))
        or not np.array_equal(values["rank"], offers["rank"].to_numpy())
        or not np.array_equal(values["key"], offers["metric_key"].to_numpy().astype("S14"))
        or not values["fp"].any(axis=1).all()
    ):
        raise ValueError("Writer fingerprint or canonical key binding mismatch")
    return np.ascontiguousarray(values["fp"]).view(np.uint64)


@dataclass(frozen=True, slots=True)
class _Proposal:
    key: str
    smiles: str
    formula: str
    mass: float
    fp: bytes


@dataclass(frozen=True, slots=True)
class WriterOffers:
    """One immutable measured proposal list for each raw acquisition."""

    _queries: Mapping[str, tuple[_Proposal, ...]]
    _acquisitions: bytes
    _keys: Mapping[str, str]

    @classmethod
    def load(cls, folder: Path, test_parquet: Path) -> WriterOffers:
        record = json.loads(_checked(Path(folder) / "receipt.json", RECEIPT_SHA256).read_bytes())
        if record["version"] != 1 or record["decode"]["manifest"] != PROJECTION_SHA256:
            raise ValueError("Unexpected writer projection")
        bags = load_test_bags(_checked(Path(test_parquet), TEST_SHA256))
        ids = [bag.molecule_id for bag in bags]
        if len(ids) != 845:
            raise ValueError("Writer requires the full raw roster")

        def load(name: str):
            return pl.read_parquet(_checked(Path(folder) / name, record["outputs"][name]["sha256"]))

        counts, offers = load("counts.parquet"), load("offers.parquet")
        _validate(counts, offers, ids)
        path = _checked(Path(folder).parent / "raw-v5-features.npy", FEATURE_SHA256)
        fp = _features(offers, np.load(path, allow_pickle=False))
        seq = iter(
            zip(offers.select("metric_key", "smiles", "formula", "exact_mass").iter_rows(), fp, strict=True)
        )
        rows = {}
        for uid, n in counts.iter_rows():
            group = []
            for _ in range(n):
                (key, smiles, formula, mass), bits = next(seq)
                group.append(_Proposal(key, smiles, formula, mass, bits.tobytes()))
            rows[uid] = tuple(group)
        keys = dict(offers.select("smiles", "metric_key").iter_rows())
        return cls(MappingProxyType(rows), _bag_hash(bags), MappingProxyType(keys))

    def bind(self, bags: Sequence[CleanQueryBag], capture: Any, mk_fn: Callable):
        if (
            capture is None
            or not capture.masked
            or capture.export_dir is not None
            or capture.training_cache is not None
            or any(capture.provenance.get(k) != v for k, v in PROVENANCE.items())
        ):
            raise ValueError("Writer proposals require the exact globally masked replay without export")
        if (
            tuple(b.molecule_id for b in bags) != tuple(self._queries)
            or _bag_hash(bags) != self._acquisitions
        ):
            raise ValueError("Writer replay acquisition order or contents changed")

        def canonical(smi):
            return self._keys.get(smi) or mk_fn(smi)

        return canonical

    def append(self, uid: str, assembly: dict[str, Any], mk_fn: Callable, scorer: Any) -> list[str]:
        """Append the canonical set difference after every other proposal source."""
        group = self._queries[uid]
        if not group:
            return []
        base = assembly["cands"]
        source = {row["metric_key"] for row in base}
        issued = {mk_fn(row["smiles"]) for row in base}
        if None in issued or "" in issued:
            raise ValueError(f"{uid}: unkeyed incumbent candidate")
        novel = [p for p in group if p.key not in issued]
        if not novel:
            return []
        if any(p.key in source for p in novel):
            raise ValueError(f"{uid}: writer key collides with a different incumbent drawing")
        enc = assembly.get("spec2fp_enc")
        if scorer is None or enc is None:
            raise ValueError(f"{uid}: missing writer retrieval evidence")
        packed = np.frombuffer(b"".join(p.fp for p in novel), dtype=np.uint64).reshape(len(novel), 32)
        scores = np.asarray(scorer.score_fp_u64(enc, packed)).reshape(-1)
        if len(scores) != len(novel) or not np.isfinite(scores).all():
            raise ValueError(f"{uid}: invalid writer retrieval evidence")
        for p, s, fp in zip(novel, scores, packed, strict=True):
            base.append(
                {
                    "smiles": p.smiles,
                    "metric_key": p.key,
                    "formula": p.formula,
                    "exact_mass": p.mass,
                    "route": "writer",
                    "in_writer": 1.0,
                    "is_c3": 1.0,
                    "s_ret": float(s),
                    "_writer_fp": fp.view(np.uint8),
                }
            )
        assembly["n_c3"] += len(novel)
        return [p.smiles for p in novel]
