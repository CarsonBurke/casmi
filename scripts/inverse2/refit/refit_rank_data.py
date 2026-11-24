"""Guard and provenance for the historical W1 donor refit.

Bench's scripts/bench/refit_rank_data.py at bench 092700a, verbatim apart from import paths. Only `CandidateGuard.read`
and `structure_chunk` are used here; `CandidateGuard.prepare` imports refit_rank_graph, which was not copied.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from casmi.cache import CACHE, cached_values
from casmi.data.held_panels import (
    BENCH,
    CLEAN_SERIES,
    PANELS,
    SCAFFOLDS,
    SERIES,
    WHOLE_SOURCE,
    Exclusion,
    exclusion,
)
from casmi.eval.candidates import _hill, metric_keys
from casmi.receipt import file_digest

KEYS = ("qid", "ik14")
DRAWINGS = (*KEYS, "smiles")
EMBARGO = Path("splits/panel_enveda_ext_frozen.parquet")
EMBARGO_SHA = "36e61d184bb2d7cc8ae1785b61437c55f6b028a1ea03f5647a85c869f854441a"
DONOR_POOLS = ("np", "pub")
# Count ring labels outside brackets, including %nn and %(nnn). Each closed cycle needs two labels.
RING_LABEL = r"%\([0-9]+\)|%[0-9]{2}|[0-9]"


def read_manifest(path: Path) -> dict:
    result = json.loads(path.read_text())
    if result.get("format") != 1:
        raise ValueError(f"unrecognised refit receipt format: {path}")
    return result


def require_file(path: Path, signature: dict) -> Path:
    if file_digest(path) != signature:
        raise ValueError(f"refit input changed after signing: {path}")
    return path


def output(directory: Path, name: str) -> Path:
    receipt = read_manifest(directory / "manifest.json")
    return require_file(directory / name, receipt["outputs"][name])


def guard_paths(data: Path) -> dict[str, Path]:
    src = PANELS[SERIES]
    return {
        "embargo": data / EMBARGO,
        "corpus": data / "corpus/structures.parquet",
        "library": data / "library/structures.parquet",
        "spectra": data / "corpus/spectra_store/meta.parquet",
        "scaffolds": data / SCAFFOLDS[0].relative_to(BENCH.parent),
        "series_manifest": data / "bench/series-guard/v2/manifest.json",
        "series_supplement": data / "bench/series-guard/weights-v3/report.json",
        **{str(p.relative_to(BENCH)): data / "bench" / p.relative_to(BENCH)
           for p, _ in (*src.corpus, *src.scans, *src.scaffolds)},
        **whole_source_paths(data),
    }


def whole_source_paths(data: Path) -> dict[str, Path]:
    source = PANELS[WHOLE_SOURCE]
    pairs = (source.manifest, *source.keys, *source.corpus, *source.scans)
    return {str(p.relative_to(BENCH)): data / "bench" / p.relative_to(BENCH) for p, _ in pairs}


def whole_source_signatures(data: Path) -> dict:
    source = PANELS[WHOLE_SOURCE]
    paths = whole_source_paths(data)
    out = {}
    for path, expected in (source.manifest, *source.keys, *source.corpus, *source.scans):
        name = str(path.relative_to(BENCH))
        sig = file_digest(paths[name])
        if sig["sha256"] != expected:
            raise ValueError(f"the whole-source guard changed: {paths[name]}")
        out[name] = sig
    return out


def formulas(rows: pl.DataFrame) -> pl.DataFrame:
    names = rows["formula"].drop_nulls().unique()
    return rows.join(pl.DataFrame({"formula": names, "hill": pl.Series([_hill(f) for f in names], dtype=pl.String)}),
                     on="formula", how="left", maintain_order="left")


def heavy_formula() -> pl.Expr:
    """Metric InChIKey14 can equate protonation states. Compare their heavy-element counts for the key prefilter."""
    return pl.col("hill").str.replace(r"H[0-9]*([A-Z]|$)", "${1}")


@dataclass(frozen=True)
class WholeSourceGuard:
    keys: pl.Series
    drawings: pl.DataFrame

    @classmethod
    def read(cls, data: Path, references: pl.DataFrame | None = None) -> WholeSourceGuard:
        paths = whole_source_paths(data)
        signatures = whole_source_signatures(data)
        source = PANELS[WHOLE_SOURCE]
        manifest = paths[str(source.manifest[0].relative_to(BENCH))]
        signed = read_manifest(manifest)
        name = "source-ledger.parquet"
        ledger = require_file(manifest.parent / name, signed["outputs"][name])
        keys = pl.concat([pl.read_parquet(paths[str(p.relative_to(BENCH))], columns=["key"])["key"]
                          for p, _ in (*source.keys, *source.corpus)]).unique()
        for name, sig in signatures.items():
            if Path(name).name != "manifest.json" and signed["outputs"][Path(name).name] != sig:
                raise ValueError(f"registered whole-source table differs from its manifest: {name}")
        ledger = (pl.read_parquet(ledger, columns=["key", "normalized_smiles", "supported_formula"])
                  .select("key", smiles=pl.col("normalized_smiles"), hill=pl.col("supported_formula"))
                  .drop_nulls(["key", "smiles"]).unique())
        if references is None:
            references = pl.read_parquet(data / "library/structures.parquet", columns=["key", "formula", "smiles"])
        measured = formulas(references.filter(pl.col("key").is_in(keys.implode()))).select("key", "smiles", "hill")
        drawings = pl.concat([measured, ledger]).unique()
        if (set(drawings["key"]) != set(keys) or keys.null_count()
                or drawings.group_by("smiles").agg(pl.n_unique("key"))["key"].max() != 1):
            raise ValueError("the whole-source key guard and normalized drawings disagree")
        missing = drawings.filter(pl.col("hill").is_null())["smiles"].unique()
        if len(missing):
            # Unsupported model elements still have a heavy composition for an exact identity prefilter.
            parsed = []
            for s in missing:
                mol = Chem.MolFromSmiles(s)
                if mol is None or (hill := _hill(rdMolDescriptors.CalcMolFormula(mol))) is None:
                    raise ValueError("no heavy composition for a signed whole-source identity")
                parsed.append(hill)
            drawings = drawings.join(pl.DataFrame({"smiles": missing, "fallback": parsed}), on="smiles", how="left")
            drawings = drawings.with_columns(hill=pl.coalesce("hill", "fallback")).drop("fallback")
        return cls(keys, drawings.with_columns(heavy=heavy_formula()))

    def blocked(self) -> pl.Expr:
        return pl.col("key").is_in(self.keys.implode()).fill_null(False)


def structure_chunk(smiles: list[str]) -> list[tuple[str | None, str | None]]:
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    fields = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            fields.append((None, None))
        else:
            Chem.RemoveStereochemistry(mol)
            try:
                core = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=False)
            except (RuntimeError, ValueError):
                core = None
            fields.append((core, _hill(rdMolDescriptors.CalcMolFormula(mol))))
    return fields


@dataclass(frozen=True)
class CandidateGuard:
    measured: pl.DataFrame
    held: pl.Series
    held_formulas: pl.Series
    core_held: pl.Series
    external: pl.DataFrame
    cache: Path
    held_drawings: pl.DataFrame | None = None
    whole_source: WholeSourceGuard | None = None

    @classmethod
    def read(cls, data: Path, signatures: dict | None = None) -> CandidateGuard:
        paths = guard_paths(data)
        if signatures is not None:
            for name, path in paths.items():
                require_file(path, signatures[name])
        if file_digest(paths["embargo"])["sha256"] != EMBARGO_SHA:
            raise ValueError("the separate Enveda Zenodo confirmation embargo changed")
        external = formulas(pl.read_parquet(paths["embargo"], columns=["key", "formula"]).unique()).select("key", "hill")
        if external.null_count().row(0) != (0, 0):
            raise ValueError("invalid Enveda Zenodo embargo identity or formula")
        source = PANELS[SERIES]
        held = pl.concat([pl.read_parquet(paths[str(p.relative_to(BENCH))], columns=["key"])
                          for p, _ in source.corpus])["key"].unique()
        cores = pl.concat([pl.read_parquet(paths[str(p.relative_to(BENCH))], columns=["scaffold", "rings"])
                           for p, _ in source.scaffolds])
        if cores.is_empty() or (cores["rings"] < 2).any() or (cores["scaffold"] == "").any():
            raise ValueError("refit scaffold guard must contain specific multicycle cores")
        measured = pl.read_parquet(paths["corpus"], columns=["mol_id", "key", "smiles", "formula"])
        measured = measured.join(pl.read_parquet(paths["scaffolds"], columns=["mol_id", "key", "scaffold"]),
                                 on=["mol_id", "key"], validate="1:1")
        if measured["smiles"].n_unique() != measured.height:
            raise ValueError("one measured drawing maps to multiple corpus identities")
        held = pl.concat([held, measured.filter(pl.col("scaffold").is_in(cores["scaffold"].implode()))["key"]]).unique()
        references = pl.read_parquet(paths["library"], columns=["key", "formula", "smiles"])
        recorded = references.filter(pl.col("key").is_in(held.implode()))
        if recorded["key"].n_unique() != held.len():
            raise ValueError("held normalized identities are missing known formulas")
        series = formulas(recorded).select("key", "hill", "smiles")
        if series["hill"].null_count():
            raise ValueError("held normalized identities have invalid formulas")
        external_drawings = external.join(references.select("key", "smiles"), on="key", how="left", validate="m:1")
        whole = WholeSourceGuard.read(data, references)
        drawings = pl.concat([pl.concat([series, external_drawings]).with_columns(heavy=heavy_formula()),
                              whole.drawings.select("key", "hill", "smiles", "heavy")])
        return cls(measured.select("smiles", "key", "scaffold"), held, drawings["heavy"].unique(),
                   cores["scaffold"].unique(), external, data / "cache" / CACHE.name, drawings.select("smiles", "heavy"), whole)

    def whole_source_only(self) -> CandidateGuard:
        """Keep only the additive protection when filtering a proved series+Zenodo roster."""
        whole = self.whole_source
        if whole is None:
            raise ValueError("no whole-source guard is bound")
        return replace(self, held=self.held.clear(), core_held=self.core_held.clear(), external=self.external.clear(),
                       held_formulas=whole.drawings["heavy"].unique(), held_drawings=whole.drawings.select("smiles", "heavy"))

    def prepare(self, candidates: pl.DataFrame, workers: int,
                topology: tuple[np.ndarray, pl.Series] | None = None) -> pl.DataFrame:
        """Select expensive lookups with necessary matches on the packed graph and skeleton stores."""
        rows = formulas(candidates.unique()).select("smiles", "hill").unique()
        if rows["smiles"].null_count() or rows["smiles"].n_unique() != rows.height:
            raise ValueError("a physical candidate drawing has missing SMILES or conflicting neutral formulas")
        rows = rows.join(self.measured, on="smiles", how="left", validate="1:1").with_columns(heavy=heavy_formula())
        if self.whole_source is not None:
            literal = self.whole_source.drawings.select("smiles", source_key="key").unique()
            rows = rows.join(literal, on="smiles", how="left", validate="1:1")
            if (rows["key"] != rows["source_key"]).any():
                raise ValueError("a signed whole-source drawing differs from its measured metric key")
            rows = rows.with_columns(key=pl.coalesce("key", "source_key")).drop("source_key")
        multicycle = pl.col("smiles").str.replace_all(r"\[[^\]]*\]", "").str.count_matches(RING_LABEL) >= 4
        blocked = pl.col("hill").is_in(self.external["hill"].implode()).fill_null(False)
        if self.whole_source is not None:
            blocked = blocked | self.whole_source.blocked()
        core = pl.col("scaffold").is_null() & multicycle & ~blocked
        if not len(self.core_held):
            core = pl.lit(False)
        key = (pl.col("key").is_null() & ~blocked &
               (pl.col("heavy").is_null() | pl.col("heavy").is_in(self.held_formulas.implode())))
        if self.held_drawings is not None:
            from scripts.inverse2.refit.refit_rank_graph import graph_filters

            rows = graph_filters(self.cache.parent, rows, core, key, self.core_held, self.held_drawings, workers, topology)
        else:
            rows = rows.with_columns(different_core=pl.lit(False), different_key=pl.lit(False))
        return rows.with_columns(need_fields=pl.col("hill").is_null() | (core & ~pl.col("different_core")),
                                 need_key=key & ~pl.col("different_key"))

    def assess(self, candidates: pl.DataFrame, workers: int) -> pl.DataFrame:
        """Veto held normalized identities and specific cores. Count witnessed measured Morgan coverage.

        Isomeric spelling can change the standard ik14. Use the metric key, narrowing the necessary key calls
        by the candidate's neutral formula. The series formula is a prefilter for key lookup only. All candidates
        with enough rings are eligible for the scaffold lookup, irrespective of their formula.
        """
        return self.resolve(self.prepare(candidates, workers), workers)

    def resolve(self, rows: pl.DataFrame, workers: int, *, key_lookup=None) -> pl.DataFrame:
        """Resolve the drawings that remain possible matches after indexed screening."""
        need_fields = rows.filter(pl.col("need_fields"))
        if need_fields.height:
            fields = cached_values(self.cache / "murcko_stereo_free_v1", need_fields["smiles"].to_list(), structure_chunk,
                                   {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, workers, chunk=512)
            rows = rows.join(fields, on="smiles", how="left", validate="1:1").with_columns(
                scaffold=pl.coalesce("scaffold", "parsed_scaffold"), hill=pl.coalesce("hill", "parsed_hill"))
        need_key = rows.filter(pl.col("need_key") & pl.col("key").is_null() &
                               (pl.col("hill").is_null() | heavy_formula().is_in(self.held_formulas.implode())))
        if need_key.height:
            key_lookup = metric_keys if key_lookup is None else key_lookup
            keys = key_lookup(need_key["smiles"].to_list(), workers, cache=self.cache / "metric_keys_nostereo")
            rows = rows.join(keys.rename({"key": "normalized"}), on="smiles", how="left", validate="1:1").with_columns(
                key=pl.coalesce("key", "normalized"))
        unresolved_key = (pl.col("need_key") & pl.col("key").is_null() &
                          (pl.col("hill").is_null() | heavy_formula().is_in(self.held_formulas.implode())))
        return rows.select(
            "smiles",
            series_identity=pl.col("key").is_in(self.held.implode()).fill_null(False),
            series_scaffold=pl.col("scaffold").is_in(self.core_held.implode()).fill_null(False),
            external=(pl.col("key").is_in(self.external["key"].implode()) |
                      pl.col("hill").is_in(self.external["hill"].implode())).fill_null(False),
            whole_source=self.whole_source.blocked() if self.whole_source is not None else pl.lit(False),
            unresolved=(pl.col("need_fields") & pl.col("scaffold").is_null()) | unresolved_key,
            measured=pl.col("key").is_in(self.measured["key"].implode()).fill_null(False),
        )


REASONS = ("series_identity", "series_scaffold", "external", "whole_source", "unresolved")


def veto() -> pl.Expr:
    return pl.any_horizontal(*(pl.col(reason) for reason in REASONS))


def donor_queries(queries: pl.DataFrame, meta: pl.DataFrame, held: Exclusion,
                  external: pl.DataFrame, whole_source: WholeSourceGuard | None = None) -> tuple[pl.DataFrame, dict]:
    """Preserve physical qids and intact acquisition bags. Check the underlying corpus ordinals and owners."""
    donors = formulas(queries.filter(pl.col("pool").is_in(DONOR_POOLS)))
    if (donors["qid"].n_unique() != donors.height or donors["key"].n_unique() != donors.height
            or donors["key"].null_count() or donors["hill"].null_count()):
        raise ValueError("archive donors need unique qids, normalized identities and valid neutral formulas")
    scans = donors.select("qid", "mol_id", "spectra").explode("spectra", empty_as_null=False).drop_nulls("spectra")
    src = scans["spectra"].to_numpy()
    if ((src < 0).any() or (src >= meta.height).any() or len(held.spectra) != meta.height
            or (meta[src]["mol_id"].cast(scans.schema["mol_id"]) != scans["mol_id"]).any()
            or (donors["spectra"].list.len().fill_null(0) == 0).any()
            or scans["spectra"].n_unique() != scans.height):
        raise ValueError("donor acquisitions do not index the registered corpus uniquely by owner")
    scan_veto = scans.filter(pl.Series(held.spectra[src]))["qid"].unique()
    selected = donors.with_columns(
        measured_veto=(pl.col("key").is_in(held.keys.implode()) |
                       pl.col("mol_id").is_in(pl.Series(held.mols).cast(donors.schema["mol_id"]).implode())),
        copy_veto=pl.col("qid").is_in(scan_veto.implode()),
        external_veto=pl.col("key").is_in(external["key"].implode()) | pl.col("hill").is_in(external["hill"].implode()),
        whole_source_veto=whole_source.blocked() if whole_source is not None else pl.lit(False),
    )
    keep = ~pl.any_horizontal("measured_veto", "copy_veto", "external_veto", "whole_source_veto")
    included = selected.filter(keep).select(queries.columns).sort("qid")
    report = (selected.with_columns(keep.alias("included")).group_by("pool", "cls")
              .agg(pl.len().alias("initial"), *(pl.col(c).sum() for c in
                   ("measured_veto", "copy_veto", "external_veto", "whole_source_veto", "included")))
              .sort("pool", "cls").to_dicts())
    return included, {"donor_cells": report, "queries": included.height, "scans": included["spectra"].list.len().sum()}


def freeze(data: Path, out: Path, previous: Path | None = None) -> dict:
    from casmi.queries import read_queries
    from casmi.rank import fold_table, folds_of, read_fold_map

    paths = guard_paths(data)
    paths["historical_queries"] = data / "splits/queries.parquet"
    signatures = {name: file_digest(path) for name, path in paths.items()}
    guard = CandidateGuard.read(data)
    held = exclusion(CLEAN_SERIES, corpus=data / "corpus", bench=data / "bench")
    whole = guard.whole_source
    if set(guard.held) | set(whole.keys) != set(held.keys):
        raise ValueError("candidate and measured guards disagree on the training key protection")
    donors, report = donor_queries(read_queries(paths["historical_queries"]),
                                  pl.read_parquet(paths["spectra"], columns=["mol_id"]), held, guard.external, whole)
    parent = None
    if previous is None:
        folds = fold_table(donors["qid"].to_numpy(), 5)
    else:
        parent = file_digest(previous / "manifest.json")
        old = read_manifest(previous / "manifest.json")
        if any(signatures.get(name) != sig for name, sig in old["inputs"].items()):
            raise ValueError("old donor fold map does not bind the same antecedent inputs")
        old_donors = pl.read_parquet(output(previous, "queries.parquet"))
        if not old_donors.join(donors.select("qid"), on="qid", how="semi", maintain_order="left").equals(donors):
            raise ValueError("the new bags are not a physical subset of the old fold map")
        folds = read_fold_map(output(previous, "fold-map.parquet")).join(
            donors.select("qid"), on="qid", how="semi", maintain_order="left")
        folds_of(donors["qid"].to_numpy(), folds, 5)
    donors.write_parquet(out / "queries.parquet")
    folds.write_parquet(out / "fold-map.parquet")
    protected = {name: signatures[name] for name in whole_source_paths(data)}
    return {"inputs": signatures, "guard": CLEAN_SERIES, "whole_source": protected,
            "series_formula_veto": False, "parent": parent, **report}
