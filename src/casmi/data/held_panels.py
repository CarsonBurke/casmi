"""Training exclusion for held-out evaluation panels: which corpus spectra and structures no model may train on.

The rule (the lead's, revised 2026-11-20) is bench's joint series guard, `data/bench/series-guard/v2`
(docs/bench.md "Paired scoring and promotion"). It covers the Enveda and NP series panels. A structure is held
when its key is in held-corpus.parquet (both panels' truths and every measured corpus key at Morgan r2, 2,048-bit
Tanimoto >= .70 to a truth) or its stereo-free Murcko scaffold is one of held-scaffolds.parquet's 1,318 specific
cores, or is one of the 51-owner supplement (`series-guard/weights-v3/held-owners.parquet`). A scan is held when its
structure is held or a reference table lists it: held-reference-scans.parquet, the Enveda and NP processed-copy
overlays (`{enveda,np}-series/processed-guard-v2/extra-reference-scans.parquet`) and the supplemental closure
(`weights-v3/held-reference-scans.parquet`); the guard's README fixes this union. A listed scan is found by its
spectrum_row, the physical row of the spectrum store's meta.parquet, and checked there against both of the guard's
identities, the release ID (spec_id: the same name means the physical row in data/aligned/wpack2, so no join uses
it alone) and the owner. A row past the store's end must be a scan the store does not hold. It costs 9.30% of c2's fit scans. The formula vetoes are not applied: the panels' own held-corpus and held-reference-scans files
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
    """One source of held structures: corpus key tables (mol_id, key), reference scan tables (spectrum_row: the
    store's physical row; spec_id: its release ID; mol_id: its owner) and held scaffold tables. Each table a (path, sha256)."""

    corpus: tuple[tuple[Path, str], ...] = ()
    scans: tuple[tuple[Path, str], ...] = ()
    scaffolds: tuple[tuple[Path, str], ...] = ()


PANELS = {
    "series-guard-v2": HeldSource(
        corpus=((BENCH / "series-guard/v2/held-corpus.parquet",
                 "16660aa27f9bffe836e8e7477cf103e30d2f0562d9c2fd84dc625ece502ee46b"),
                (BENCH / "series-guard/weights-v3/held-owners.parquet",
                 "189ff21ebb7058e8d72fadccd9496e3fbef13a9ead6fc274af202c3c8636d3f1")),
        scans=((BENCH / "series-guard/v2/held-reference-scans.parquet",
                "08a5729208971021256e70d7f77ad9a9ffe173d7dc4cb32ef6c8780d2b522613"),
               (BENCH / "enveda-series/processed-guard-v2/extra-reference-scans.parquet",
                "23f829ba85c552ca607894b1a49fd75cd8a84868dc07ad98b6079f15aa89bca2"),
               (BENCH / "np-series/processed-guard-v2/extra-reference-scans.parquet",
                "aa4c003853114ec8443b8b5115cdf0422a0e6145e340a025768e0625822c7e5d"),
               (BENCH / "series-guard/weights-v3/held-reference-scans.parquet",
                "4dfdbee83caf695e2b510ff9ab0579542126f4b7e47d9564677ef6a84656a5b3")),
        scaffolds=((BENCH / "series-guard/v2/held-scaffolds.parquet",
                    "b5e38cfa6b5e9b8e97ae58fbba397f545a1ad38399b3eeb86a8a25a35a23717e"),)),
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
    kgroups' member spectra index) whether the scan is held, and the held structures: corpus mol ids of those in the
    corpus, keys of all (the competition metric key)."""

    spectra: np.ndarray
    mols: np.ndarray
    keys: pl.Series


def _store_rows(scans: pl.DataFrame, meta: pl.DataFrame, path: Path) -> np.ndarray:
    """The store rows of a reference scan table's scans, each checked against its release ID and owner there; a row
    past the store's end must be a scan the store does not hold (the guard was cut from a larger release)."""
    row = scans["spectrum_row"].cast(pl.Int64).to_numpy()
    inside = row < meta.height
    at = meta[row[inside]]
    if ((at["spec_id"] != scans.filter(pl.Series(inside))["spec_id"]).any()
            or (at["mol_id"] != scans.filter(pl.Series(inside))["mol_id"]).any()):
        raise ValueError(f"{path}: a spectrum_row's release ID or owner differs from the store's")
    if scans.filter(pl.Series(~inside))["spec_id"].is_in(meta["spec_id"].implode()).any():
        raise ValueError(f"{path}: a scan past the store's end is in the store at another row")
    return row[inside]


def exclusion(panels: tuple[str, ...] = tuple(PANELS), corpus: Path = CORPUS, *, bench: Path | None = None) -> Exclusion:
    """Read the release guard from the registered data root, including from an isolated worktree."""
    def bound(source: tuple[Path, str], root: Path = BENCH) -> Path:
        path, sha256 = source
        if bench is not None:
            path = (bench if root == BENCH else bench.parent) / path.relative_to(root)
        return _bound(path, sha256)

    meta = pl.read_parquet(corpus / "spectra_store" / "meta.parquet", columns=["spec_id", "mol_id"])
    keys = pl.read_parquet(corpus / "structures.parquet", columns=["mol_id", "key"])
    rows = meta.join(keys, on="mol_id", how="left", maintain_order="left")
    if rows["key"].null_count():
        raise ValueError(f"{rows['key'].null_count()} store rows have no corpus structure")
    sources = [PANELS[n] for n in panels]
    held, listed = [], np.zeros(meta.height, bool)
    for src in sources:
        held += [pl.read_parquet(bound(t), columns=["mol_id", "key"]) for t in src.corpus]
        for t in src.scans:
            scans = pl.read_parquet(bound(t), columns=["spectrum_row", "spec_id", "mol_id"])
            listed[_store_rows(scans, meta, t[0])] = True
    scaffolds = [pl.read_parquet(bound(t), columns=["scaffold"]) for s in sources for t in s.scaffolds]
    if scaffolds:
        held_sc = pl.concat(scaffolds)["scaffold"].unique()
        if (held_sc == "").any():
            raise ValueError("a held scaffold is empty (acyclic): it would hold every acyclic structure")
        sc = pl.read_parquet(bound(SCAFFOLDS, ROOT / "data"), columns=["mol_id", "key", "scaffold"])
        held.append(sc.filter(pl.col("scaffold").is_in(held_sc.implode())).select("mol_id", "key"))
    held = pl.concat(held).unique() if held else pl.DataFrame(schema={"mol_id": pl.UInt32, "key": pl.String})
    # A held structure outside the corpus (bench's supplement owners carry bench-local mol ids past the corpus's) is
    # held by key alone; one inside must be its corpus record.
    joined = held.join(keys, on="mol_id", how="left")
    if (joined["key_right"] != joined["key"]).any():
        raise ValueError("a held structure's mol id is not its corpus record")
    outside = joined.filter(pl.col("key_right").is_null())["mol_id"]
    if outside.len() and outside.min() <= keys["mol_id"].max():
        raise ValueError(f"held mol id {outside.min()} is in the corpus's id range but has no corpus record")
    in_corpus = joined.filter(pl.col("key_right").is_not_null())
    spectra = rows["key"].is_in(held["key"].implode()).to_numpy() | listed
    return Exclusion(spectra=spectra, mols=np.sort(in_corpus["mol_id"].unique().to_numpy()), keys=held["key"].unique())
