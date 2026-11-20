"""Training exclusion for held-out evaluation panels: which corpus spectra and structures no model may train on.

The rule (the lead's, revised 2026-11-20) is bench's joint series guard, `data/bench/series-guard/v2`
(docs/bench.md "Paired scoring and promotion"). It covers the Enveda and NP series panels. A structure is held
when its key is in held-corpus.parquet (both panels' truths and every measured corpus key at Morgan r2, 2,048-bit
Tanimoto >= .70 to a truth) or its stereo-free Murcko scaffold is one of held-scaffolds.parquet's 1,318 specific
cores. A scan is held when its structure is held or held-reference-scans.parquet lists it. It costs 6.9% of c2's
fit scans. The formula vetoes are not applied: the panels' own held-corpus and held-reference-scans files
(`data/bench/{enveda,np}-series/v1/`) are those vetoes, every corpus key sharing a formula with a series member and
its scans. Same-formula structures that are not members are not the leak.

Every table is bound by its sha256, so a rebuilt guard fails loudly instead of silently moving what trains.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.spectra import CORPUS, ROOT

BENCH = ROOT / "data/bench"
# The corpus's stereo-free Murcko scaffolds per structure, the table bench's panels and guard were cut from (the
# guard manifest's "scaffolds" sha256).
SCAFFOLDS = (ROOT / "data/tmp/e2s_20261109/scaffolds_487733202f37cf89.parquet",
             "1521021fc04fdef8c20865cb998fcafa117b2c80eaf84dec76f3b09317ac13ad")


@dataclass(frozen=True)
class HeldSource:
    """One source of held structures: a corpus key table and a reference scan table (a guard), or a held scaffold
    table (a panel). Each a (path, sha256)."""

    corpus: tuple[Path, str] | None = None
    scans: tuple[Path, str] | None = None
    scaffolds: tuple[Path, str] | None = None


PANELS = {
    "series-guard-v2": HeldSource(
        corpus=(BENCH / "series-guard/v2/held-corpus.parquet",
                "16660aa27f9bffe836e8e7477cf103e30d2f0562d9c2fd84dc625ece502ee46b"),
        scans=(BENCH / "series-guard/v2/held-reference-scans.parquet",
               "08a5729208971021256e70d7f77ad9a9ffe173d7dc4cb32ef6c8780d2b522613"),
        scaffolds=(BENCH / "series-guard/v2/held-scaffolds.parquet",
                   "b5e38cfa6b5e9b8e97ae58fbba397f545a1ad38399b3eeb86a8a25a35a23717e")),
}
SERIES = "series-guard-v2"  # the rule above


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
    sources = [PANELS[n] for n in panels]
    held, scans = [], [pl.DataFrame(schema={"spec_id": pl.UInt32})]
    for src in sources:
        if src.corpus is not None:
            held.append(pl.read_parquet(_bound(*src.corpus), columns=["mol_id", "key"]))
        if src.scans is not None:
            scans.append(pl.read_parquet(_bound(*src.scans), columns=["spec_id"]))
    scaffolds = [pl.read_parquet(_bound(*s.scaffolds), columns=["scaffold"]) for s in sources if s.scaffolds]
    if scaffolds:
        held_sc = pl.concat(scaffolds)["scaffold"].unique()
        if (held_sc == "").any():
            raise ValueError("a held scaffold is empty (acyclic): it would hold every acyclic structure")
        sc = pl.read_parquet(_bound(*SCAFFOLDS), columns=["mol_id", "key", "scaffold"])
        held.append(sc.filter(pl.col("scaffold").is_in(held_sc.implode())).select("mol_id", "key"))
    held = pl.concat(held).unique() if held else pl.DataFrame(schema={"mol_id": pl.UInt32, "key": pl.String})
    joined = held.join(keys, on="mol_id", how="left")
    if joined["key_right"].null_count() or (joined["key_right"] != joined["key"]).any():
        raise ValueError("a held structure's mol id is not its corpus record")
    spectra = (rows["key"].is_in(held["key"].implode())
               | rows["spec_id"].is_in(pl.concat(scans)["spec_id"].implode())).to_numpy()
    return Exclusion(spectra=spectra, mols=np.sort(held["mol_id"].to_numpy()), keys=held["key"])
