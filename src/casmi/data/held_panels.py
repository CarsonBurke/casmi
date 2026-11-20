"""Training exclusion for held-out evaluation panels: which corpus spectra and structures no model may train on.

The rule (the lead's, revised 2026-11-20) is bench's joint series guard, `data/bench/series-guard/v2`
(docs/bench.md "Paired scoring and promotion"). It covers the Enveda and NP series panels. A structure is held
when its key is in held-corpus.parquet (both panels' truths and every measured corpus key at Morgan r2, 2,048-bit
Tanimoto >= .70 to a truth) or its stereo-free Murcko scaffold is one of held-scaffolds.parquet's 1,318 specific
cores, or is one of the guard's 51-owner supplement (weights-v3/held-owners.parquet: analogues the corrected fit
audit found; 23 have no corpus record and are held by key alone). A scan is held when its structure is held, or
held-reference-scans.parquet, either panel's processed-guard-v2 copy overlay (extra-reference-scans.parquet:
processed re-deposits found by spectral match) or the supplement's closure (weights-v3/held-reference-scans.parquet)
lists it. Scans join on the guard's spec_id, the release ID the spectrum store's meta.parquet stores (its
spectrum_row is the store's physical row; never join it to another pack's spec_id). It costs 6.9% of c2's fit
scans. The formula vetoes are not applied: the panels' own held-corpus and held-reference-scans files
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
    """One source of held structures: key tables of held structures (mol_id, key; a structure without a corpus
    record, `has_corpus_row` false, is held by key alone), reference scan tables (spec_id) and a held scaffold table
    (scaffold). Each a (path, sha256)."""

    corpus: tuple[tuple[Path, str], ...] = ()
    scans: tuple[tuple[Path, str], ...] = ()
    scaffolds: tuple[Path, str] | None = None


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
    kgroups' member spectra index) whether the scan is held; the held corpus structures' mol ids; every held metric
    key (corpus or not); and the held corpus structures' formulas (`ktrain.Groups.load` re-keys their lists)."""

    spectra: np.ndarray
    mols: np.ndarray
    keys: pl.Series
    formulas: pl.Series


def exclusion(panels: tuple[str, ...] = tuple(PANELS), corpus: Path = CORPUS) -> Exclusion:
    meta = pl.read_parquet(corpus / "spectra_store" / "meta.parquet", columns=["spec_id", "mol_id"])
    structures = pl.read_parquet(corpus / "structures.parquet", columns=["mol_id", "key", "formula"])
    keys = structures.select("mol_id", "key")
    rows = meta.join(keys, on="mol_id", how="left", maintain_order="left")
    if rows["key"].null_count():
        raise ValueError(f"{rows['key'].null_count()} store rows have no corpus structure")
    sources = [PANELS[n] for n in panels]
    held, scans = [], [pl.DataFrame(schema={"spec_id": pl.UInt32})]
    outside = [pl.Series("key", [], pl.String)]  # held keys without a corpus record
    for src in sources:
        for table in src.corpus:
            t = pl.read_parquet(_bound(*table))
            known = t["has_corpus_row"] if "has_corpus_row" in t.columns else pl.repeat(True, t.height, eager=True)
            recorded = t["mol_id"].is_in(keys["mol_id"].implode())
            if (known != recorded).any():
                raise ValueError(f"{table[0]}: has_corpus_row disagrees with the corpus")
            held.append(t.filter(known).select("mol_id", "key"))
            outside.append(t.filter(~known)["key"])
        scans += [pl.read_parquet(_bound(*s), columns=["spec_id"]) for s in src.scans]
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
    held_keys = pl.concat([held["key"], *outside]).unique().sort()
    spectra = (rows["key"].is_in(held_keys.implode())
               | rows["spec_id"].is_in(pl.concat(scans)["spec_id"].implode())).to_numpy()
    formulas = structures.join(held, on="mol_id", how="semi")["formula"].unique().sort()
    return Exclusion(spectra=spectra, mols=np.sort(held["mol_id"].to_numpy()), keys=held_keys, formulas=formulas)
