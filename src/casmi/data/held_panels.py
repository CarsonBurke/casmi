"""Training exclusion for held-out evaluation panels: which corpus spectra no model may train on.

The guard is bench's joint series guard (`data/bench/series-guard/v2`, docs/bench.md "Paired scoring and
promotion"; the lead's rule of 2026-11-20). It covers the Enveda and NP series panels. A training scan is dropped
when
  - its structure's key is in held-corpus.parquet: every truth, every measured corpus key at Morgan r2 Tanimoto
    >= .70 to a truth, and the measured members of specific held scaffolds (at least two cycles, at most 50 keys);
  - or its spec_id is in held-reference-scans.parquet: the held keys' scans and their registered copies.
The formula veto is not applied (the manifest's rule: formula_veto false). The panel's own
data/bench/enveda-series/v1/held-corpus.parquet is that veto, every corpus key sharing a formula with a series
member: 118k keys and 34% of kgroups' spectra. Same-formula structures that are not members are not the leak.
Structures stay: a held structure may still appear as a candidate (a rival without spectra). The rule is about
scans.

Each table is bound by its sha256 (the guard manifest's), so a rebuilt guard fails loudly instead of silently
moving what trains.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.spectra import CORPUS, ROOT


@dataclass(frozen=True)
class HeldPanel:
    path: Path
    corpus_sha256: str
    reference_sha256: str


SERIES_GUARD = HeldPanel(ROOT / "data/bench/series-guard/v2",
                         "16660aa27f9bffe836e8e7477cf103e30d2f0562d9c2fd84dc625ece502ee46b",
                         "08a5729208971021256e70d7f77ad9a9ffe173d7dc4cb32ef6c8780d2b522613")
PANELS = {"series-guard-v2": SERIES_GUARD}


def _bound(path: Path, sha256: str) -> Path:
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha256:
        raise ValueError(f"{path}: sha256 {got}, the exclusion binds {sha256}")
    return path


@dataclass(frozen=True)
class Exclusion:
    """What `panels` hold out of training: per corpus spectrum store row (`casmi.spectra.SpectrumStore`'s rows, which
    kgroups' member spectra index) whether the scan is held, and the held structures (corpus mol ids and keys)."""

    spectra: np.ndarray
    mols: np.ndarray
    keys: pl.Series


def exclusion(panels: tuple[str, ...] = tuple(PANELS), corpus: Path = CORPUS) -> Exclusion:
    meta = pl.read_parquet(corpus / "spectra_store" / "meta.parquet", columns=["spec_id", "mol_id"])
    keys = pl.read_parquet(corpus / "structures.parquet", columns=["mol_id", "key"])
    rows = meta.join(keys, on="mol_id", how="left", maintain_order="left")
    if rows["key"].null_count():
        raise ValueError(f"{rows['key'].null_count()} store rows have no corpus structure")
    held = pl.concat([pl.read_parquet(_bound(PANELS[n].path / "held-corpus.parquet", PANELS[n].corpus_sha256),
                                      columns=["mol_id", "key"]) for n in panels]).unique()
    if held.join(keys, on="mol_id", how="anti").height or (held.join(keys, on="mol_id")["key_right"] != held.join(
            keys, on="mol_id")["key"]).any():
        raise ValueError("a held structure's mol id is not its corpus record")
    scans = pl.concat([pl.read_parquet(_bound(PANELS[n].path / "held-reference-scans.parquet",
                                              PANELS[n].reference_sha256), columns=["spec_id"]) for n in panels])
    spectra = (rows["key"].is_in(held["key"].implode()) | rows["spec_id"].is_in(scans["spec_id"].implode())).to_numpy()
    return Exclusion(spectra=spectra, mols=np.sort(held["mol_id"].to_numpy()), keys=held["key"])
