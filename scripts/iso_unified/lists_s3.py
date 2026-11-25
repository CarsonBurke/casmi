"""Project a guarded Stage 3 slate onto the existing Omni kinetic store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_mass, parse_adduct, parse_formula
from casmi.compile_cache import grant
from casmi.eval.candidates import metric_keys
from scripts.analog_ctx.coverage import checked
from scripts.analog_ctx.eval_pack import guarded_anb

OMNI = Path("tmp/omni_np_20261124")
MEASURED = Path("tmp/spec2fp_20261124/population")
KEYS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
ANALOGS = Path("tmp/analog_ctx_20261124/training-refs")
GUARD = Path("tmp/simdata_20261124/guard-v2")
KMINE = Path("e2s/kmine2")
WRONG_CAP = 12
GENERATED_CAP = 7
MAX_CANDIDATES = 64
MAX_SCANS = 3


def load_signed(path: Path) -> dict:
    return json.loads(path.read_text())


def member_scan_rows(members: pl.DataFrame, fit_rows: pl.Series, with_analog: pl.DataFrame) -> pl.DataFrame:
    """Retain only certified physical fits, with stable measured scan selection."""
    scans = (members.select("mol_id", "spectra").explode("spectra", empty_as_null=False)
             .filter(pl.col("spectra").is_in(fit_rows.implode()))
             .join(with_analog, on=["mol_id", "spectra"], how="left", validate="1:1")
             .with_columns(order=pl.col("spectra").hash(seed=20261124))
             .sort(["mol_id", "preferred", "order", "spectra"], descending=[False, True, False, False],
                   nulls_last=True).group_by("mol_id", maintain_order=True).head(MAX_SCANS))
    return scans.group_by("mol_id", maintain_order=True).agg("spectra").rename({"spectra": "fit_spectra"})


def false_formula_pairs(anchors: pl.DataFrame, formulas: pl.DataFrame, ppm: float = 10.) -> pl.DataFrame:
    """Use theoretical ion masses within the observed pivot precursor interval."""
    bank = formulas.unique("formula").sort(["mass", "formula"])
    masses = bank["mass"].to_numpy()
    names = bank["formula"].to_list()
    groups = bank["group"].to_numpy()
    owners, neighbors, deltas = [], [], []
    for a in anchors.select("mol_id", "formula", "precursor_mz", "adduct").iter_rows(named=True):
        ion = parse_adduct(a["adduct"]) if a["adduct"] else None
        if ion is None or a["precursor_mz"] is None or not np.isfinite(a["precursor_mz"]) or a["precursor_mz"] <= 0:
            continue
        observed = a["precursor_mz"]
        tol = observed * ppm * 1e-6
        lo, hi = np.searchsorted(masses, (ion.neutral_mass(observed - tol), ion.neutral_mass(observed + tol)),
                                 side="left")
        candidates = []
        for k in range(lo, min(hi + 1, len(masses))):
            if names[k] == a["formula"]:
                continue
            error = (ion.ion_mz(masses[k]) - observed) * 1e6 / observed
            if abs(error) <= ppm:
                candidates.append((abs(error), int(groups[k]), error))
        for _, group, error in sorted(candidates)[:WRONG_CAP]:
            owners.append(a["mol_id"])
            neighbors.append(group)
            deltas.append(error)
    return pl.DataFrame({"mol_id": owners, "donor_group": neighbors, "precursor_ppm": deltas},
                        schema={"mol_id": pl.Int64, "donor_group": pl.Int64, "precursor_ppm": pl.Float64})


def chemistry_mass(text: str) -> float:
    try:
        return formula_mass(parse_formula(text))
    except (ValueError, KeyError):
        return float("nan")


def rival_rows(anchors: pl.DataFrame, bank: pl.DataFrame, edited: pl.DataFrame) -> pl.DataFrame:
    """Combine exact same-formula, C3 and mass-window opportunities with fixed caps."""
    columns = ["mol_id", "row", "key", "formula", "kind", "origin", "precursor_ppm"]
    same = (anchors.select("group", "mol_id", "truth_key")
            .join(bank, on="group").filter(pl.col("key") != pl.col("truth_key"))
            .with_columns(origin=pl.lit("same_formula"), precursor_ppm=pl.lit(None, pl.Float64)))
    representative = bank.select("group", "formula").unique().with_columns(
        mass=pl.col("formula").map_elements(chemistry_mass, return_dtype=pl.Float64)).filter(pl.col("mass").is_finite())
    nearest = false_formula_pairs(anchors, representative)
    # Take distinct formulas first. Each formula can contribute at most two packed independent candidates.
    small_bank = (bank.sort("group", "row").group_by("group", maintain_order=True).head(2)
                  .rename({"group": "donor_group"}))
    wrong = nearest.join(small_bank, on="donor_group").with_columns(origin=pl.lit("mass_window"))
    wrong = (wrong.with_columns(error=pl.col("precursor_ppm").abs())
             .sort("mol_id", "error", "donor_group", "row").group_by("mol_id", maintain_order=True).head(WRONG_CAP))
    return pl.concat([edited.select(columns), wrong.select(columns), same.select(columns)], how="vertical_relaxed")


def make_slates(anchors: pl.DataFrame, rivals: pl.DataFrame, max_candidates: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    anchors = anchors.sort("mol_id").with_row_index("bag_id").with_columns(
        bag_has_truth=(pl.col("truth_key").hash(seed=20261124) % 10 >= 3),
    )
    chosen = (rivals.join(anchors.select("mol_id", "truth_key", "bag_has_truth", "bag_id", "group",
                                         truth_formula="formula"), on="mol_id", validate="m:1")
              .filter(pl.col("key") != pl.col("truth_key"))
              .unique(["bag_id", "key"], keep="first", maintain_order=True).with_columns(
                  slot=pl.int_range(pl.len()).over("bag_id"),
                  width=pl.len().over("bag_id").clip(upper_bound=max_candidates)))
    chosen = chosen.filter((pl.col("width") >= 2) &
                           (pl.col("slot") < pl.col("width") - pl.col("bag_has_truth").cast(pl.Int64)))
    anchors = anchors.join(chosen.select("bag_id").unique(), on="bag_id", how="semi")
    fields = ["bag_id", "group", "row", "key", "formula", "kind", "origin", "precursor_ppm", "is_true", "truth_formula"]
    truths = anchors.filter("bag_has_truth").select(
        "bag_id", "group", row="list_row", key="truth_key", formula="formula", kind=pl.lit(0),
        origin=pl.lit("truth"), precursor_ppm=pl.lit(None, pl.Float64), is_true=pl.lit(True), truth_formula="formula")
    lists = pl.concat([chosen.with_columns(is_true=pl.lit(False)).select(fields), truths], how="vertical_relaxed")
    lists = (lists.with_columns(order=pl.struct("bag_id", "key").hash(seed=25124))
             .sort("bag_id", "order", "key").with_columns(
                 rank=pl.int_range(pl.len(), dtype=pl.UInt16).over("bag_id"),
                 is_wrong_formula=(pl.col("formula") != pl.col("truth_formula")),
                 is_generated=pl.col("origin").is_in(["switch1", "reach_self"]),
                 logw=pl.lit(0., pl.Float32), near=pl.lit(-1, pl.Int32),
             ).drop("order", "truth_formula"))
    bags = anchors.select("bag_id", "mol_id", "group", "truth_key", "precursor_mz", "adduct", truth_formula="formula",
                          spectra="fit_spectra", bag_has_truth="bag_has_truth", split=pl.lit("fit"),
                          pair_id=pl.col("bag_id"), qid=pl.col("mol_id"))
    return bags, lists


def certifications(data: Path) -> tuple[dict, pl.Series, pl.DataFrame, pl.Series]:
    paths = data / OMNI
    positive = paths / "fit-v3/manifest.json"
    rival = paths / "rivals-v1/manifest.json"
    prepared = paths / "input-v1/manifest.json"
    fit = load_signed(positive)
    provenance = load_signed(prepared)
    guard = load_signed(data / GUARD / "manifest.json")
    for name, src in (("positive", positive), ("rivals", rival)):
        checked(src, provenance["inputs"][name])
    bad = fit["report"]["overlap"]
    if any(bad.values()):
        raise ValueError(f"positive projection has nonzero guard overlap: {bad}")
    veto = pl.read_parquet(checked(positive.parent / "blocked-keys.parquet",
                                   fit["outputs"]["blocked-keys.parquet"]))["metric_key"]
    synth = pl.read_parquet(checked(data / GUARD / "synthetic-excluded-keys.parquet",
                                   guard["outputs"]["synthetic-excluded-keys.parquet"]))["metric_key"]
    allowed = load_signed(data / MEASURED / "population.json")
    checked(data / GUARD / "manifest.json", allowed["guard"])
    guarded_scans = pl.read_parquet(checked(data / MEASURED / "fit.parquet", allowed["outputs"]["fit.parquet"]),
                                    columns=["spec_row"])["spec_row"].cast(pl.Int64)
    source = checked(positive.parent / "members.parquet", fit["outputs"]["members.parquet"])
    members = pl.read_parquet(source)
    binding = {k: receipt.file_digest(p) for k, p in {
        "positive": positive, "rivals": rival, "prepared": prepared, "scan_population": data / MEASURED / "population.json"}.items()}
    return binding, pl.concat([veto, synth]).unique(), members, guarded_scans


def known_edits(data: Path, anchors: pl.DataFrame, veto: pl.Series, pool: pl.DataFrame,
                groups: pl.DataFrame, inputs: dict) -> pl.DataFrame:
    """Admit a product only where an archived route identifies its actual parent."""
    shapes = (pool.select("row", "group", "smiles", packed_key="key")
              .join(groups, on="group", validate="m:1").select("row", "smiles", "packed_key", "formula").unique())
    # Source slots share exact topology with the corresponding geometry, even if formerly used through
    # an unrelated retrieval route. Select the physical row by drawing first, then check its key.
    switch_path = data / "decoys/switch1.parquet"
    self_path = data / "decoys/reach/splits/self.parquet"
    inputs["switch_parent_rows"] = receipt.file_digest(switch_path)
    inputs["reach_self_parent_rows"] = receipt.file_digest(self_path)
    anc = anchors.select("mol_id", truth_formula="formula", truth_key="truth_key")
    switch = (pl.scan_parquet(switch_path).filter(
        pl.col("same_formula") & pl.col("mol_id").is_in(anchors["mol_id"].implode()))
        .select(pl.col("mol_id").cast(pl.Int64), "smiles", "formula").collect(engine="streaming")
        .join(shapes.sort("row").unique(["formula", "smiles"], keep="first", maintain_order=True),
              on=["formula", "smiles"], validate="m:1")
        .with_columns(route=pl.lit("switch1")))
    own = (pl.scan_parquet(self_path).filter(
        (pl.col("seed") == -1) & pl.col("mol_id").is_in(anchors["mol_id"].implode()) &
        (pl.col("key").str.len_chars() == 14))
        .select(pl.col("mol_id").cast(pl.Int64), packed_key="key").unique().collect(engine="streaming")
        .join(anc.select("mol_id", formula="truth_formula"), on="mol_id", validate="m:1")
        .join(shapes.sort("row").unique(["formula", "packed_key"], keep="first", maintain_order=True),
              on=["formula", "packed_key"], validate="m:1").with_columns(route=pl.lit("reach_self")))
    candidates = (pl.concat([switch.select("mol_id", "row", "smiles", "formula", "packed_key", "route"),
                             own.select("mol_id", "row", "smiles", "formula", "packed_key", "route")])
                  .join(anc, on="mol_id", validate="m:1")
                  .filter((pl.col("formula") == pl.col("truth_formula")) &
                          (pl.col("packed_key").str.len_chars() == 14) &
                          ~pl.col("packed_key").is_in(veto.implode()) & (pl.col("packed_key") != pl.col("truth_key")))
                  .with_columns(tie=pl.struct("mol_id", "row").hash(seed=20261124))
                  .sort("mol_id", "route", "tie").unique(["mol_id", "packed_key"], keep="first", maintain_order=True)
                  .group_by("mol_id", maintain_order=True).head(GENERATED_CAP))
    exact = metric_keys(candidates["smiles"].unique().to_list(), grant()).rename({"key": "canonical_key"})
    candidates = (candidates.join(exact, on="smiles", validate="m:1", maintain_order="left")
                  .filter((pl.col("canonical_key") == pl.col("packed_key")) &
                          ~pl.col("canonical_key").is_in(veto.implode())))
    return candidates.select("mol_id", "row", key="canonical_key", formula="formula", kind=pl.lit(4),
                             origin=pl.col("route"), precursor_ppm=pl.lit(None, pl.Float64))


def edge_plan(bags: pl.DataFrame, lists: pl.DataFrame, source: Path, out: Path, reuse_limit: int) -> dict:
    """Project exact existing cost counts and record genuinely new molecule/scan pairs."""
    items = (lists.select("bag_id", "row").join(bags.select("bag_id", "spectra"), on="bag_id", validate="m:1")
             .explode("spectra", empty_as_null=False))
    keys = np.unique((items["row"].to_numpy().astype(np.int64) << 32) | items["spectra"].to_numpy().astype(np.int64))
    with np.load(source, allow_pickle=False) as old:
        complete = old["keys"]
        if complete.size and int(complete.max() >> 32) >= reuse_limit:
            raise ValueError("archived counts address a graph outside the witnessed row prefix")
        at = np.searchsorted(complete, keys)
        found = ((at < len(complete)) & (complete[at.clip(max=len(complete) - 1)] == keys)
                 if complete.size else np.zeros(len(keys), bool))
        np.savez(out / "known_edges.npz", keys=keys[found], edges=old["edges"][at[found]])
    np.save(out / "missing_edges.npy", keys[~found], allow_pickle=False)
    return {"pairs": len(keys), "counted": int(found.sum()), "missing": int((~found).sum())}


def spectral_channels(data: Path, bags: pl.DataFrame, lists: pl.DataFrame, hits: pl.DataFrame,
                      pool: pl.DataFrame, inputs: dict) -> pl.DataFrame:
    pivots = bags.select("bag_id", pl.col("mol_id").alias("anchor_owner"), pl.col("spectra").list.first().alias("pivot"))
    donors = (hits.rename({"qid": "anchor_owner", "query_row": "pivot"})
              .join(pivots, on=["anchor_owner", "pivot"], validate="m:m").drop("anchor_owner", "pivot")
              .rename({"bag_id": "qid"}))
    direct = (donors.group_by("qid", "metric_key").agg(lib_sim_max=pl.col("sim").max())
              .rename({"qid": "bag_id", "metric_key": "key"}))
    lists = lists.join(direct, on=["bag_id", "key"], how="left", validate="m:1", maintain_order="left")
    if not donors.height:
        return lists.with_columns(ana_wmean=pl.lit(None, pl.Float32), writer_pmi=pl.lit(None, pl.Float32))
    covered = lists.with_row_index("i").join(
        donors.select(bag_id="qid").unique(), on="bag_id", how="semi").select("i", "row", qid="bag_id", mkey="key")
    base = data / KMINE / "smiles.parquet"
    inputs["packed_base_spellings"] = receipt.file_digest(base)
    base_rows = pl.read_parquet(base, columns=["row", "smiles"])
    appended = pool.select("row", "smiles").unique(["row", "smiles"]).join(
        base_rows.select("row"), on="row", how="anti")
    # A packed row with ambiguous spellings has no auxiliary score.
    appended = appended.filter(pl.len().over("row") == 1)
    mappings = pl.concat([base_rows, appended], how="vertical_relaxed")
    candidates = (covered.join(mappings, on="row", validate="m:1")
                  .sort("qid", "i").select("i", "qid", "mkey", "smiles"))
    analog = np.full(len(lists), np.nan, np.float32)
    if len(candidates):
        analog[candidates["i"].to_numpy()] = guarded_anb(candidates, donors, grant())
    return lists.with_columns(pl.Series("ana_wmean", analog, nan_to_null=True),
                              writer_pmi=pl.lit(None, pl.Float32))


def expanded_edits(sidecar: Path, store: Path, anchors: pl.DataFrame, veto: pl.Series
                   ) -> tuple[Path, pl.DataFrame, pl.DataFrame, dict]:
    from casmi.e2s.kpack import rows_id
    from casmi.omni.startup import file_identity

    bind = sidecar / "manifest.json"
    manifest = load_signed(bind)
    basis = manifest["stores"]
    if Path(basis["parent_packed"]).resolve() != store.resolve() or rows_id(store) != basis["parent_packed_meta"]["rows_id"]:
        raise ValueError("the edit extension has a different source graph namespace")
    augmented = Path(basis["packed"])
    if receipt.file_digest(augmented / "packed.json") != receipt.file_digest(checked(
            sidecar / "packed/packed.json", manifest["outputs"]["packed/packed.json"])):
        raise ValueError("the packed extension changed")
    if rows_id(augmented) != rows_id(store):
        raise ValueError("the packed extension renumbered the inherited graph rows")
    if {f.name: file_identity(f) for f in augmented.iterdir() if f.is_file()} != manifest["packed_files"]:
        raise ValueError("the physical extended graph store changed")
    source = checked(sidecar / "edits.parquet", manifest["outputs"]["edits.parquet"])
    edits = pl.read_parquet(source)
    roster = edits.join(anchors.select("mol_id", "group", "truth_key", truth_formula="formula"),
                        on="mol_id", how="left", validate="m:1")
    if roster.filter((pl.col("truth_key").is_null() | (pl.col("truth_formula") != pl.col("formula")) |
                      (pl.col("truth_key") == pl.col("key")) | pl.col("key").is_in(veto.implode()) |
                      (pl.col("origin") != "switch1") | (pl.col("kind") != 4)).fill_null(True)).height:
        raise ValueError("a direct switch edit does not match the active guarded roster")
    spill = roster.select("row", "group", "key", "smiles", src=pl.lit("edit"))
    return augmented, edits.drop("smiles"), spill, receipt.file_digest(bind)


def guard_edit_drawings(data: Path, edits: pl.DataFrame, pool: pl.DataFrame,
                        inputs: dict) -> tuple[pl.DataFrame, dict]:
    """Direct lineage is necessary. Screen its actual product geometry against the registered series too."""
    from casmi.cache import CACHE, cached_values
    from casmi.data.held_panels import BENCH, PANELS, SERIES
    from scripts.bench.refit_inverse import bound
    from scripts.bench.refit_rank_data import structure_chunk
    from scripts.omni_np.fitrows import CORE_FEATURES, CORE_STORE, NOVEL, half_core_holds

    pairs = edits.select("row", "key").unique()
    spellings = pool.select("row", "key", "smiles").join(pairs, on=("row", "key"), how="semi").unique()
    spellings = (pairs.join(spellings, on=("row", "key"), how="left", validate="1:m")
                 .filter(pl.len().over("row", "key") == 1).drop_nulls("smiles"))
    drawings = spellings.select("smiles", metric_key="key").unique()
    if drawings.is_empty():
        raise ValueError("no direct edit supplies an exact physical product spelling")
    scaffold_path, sha = PANELS[SERIES].scaffolds[0]
    scaffold = bound(data / "bench" / scaffold_path.relative_to(BENCH), sha)
    cut_dir = data / CORE_STORE
    rival_meta = load_signed(checked(data / OMNI / "rivals-v1/manifest.json", inputs["rivals"]))
    published = {Path(p).relative_to("data"): digest for p, digest in rival_meta["inputs"].items()}
    cut_files = sorted(p for p in published if p.parent == CORE_STORE and p.name.startswith("cuts_"))
    if [p.relative_to(data) for p in sorted(cut_dir.glob("cuts_*.parquet"))] != cut_files:
        raise ValueError("the local core shards do not match the signed guard generation")
    witnesses = [scaffold.relative_to(data), NOVEL, CORE_FEATURES, *cut_files]
    for rel in witnesses:
        checked(data / rel, published[rel])
    cut_held, unknown, cuts = half_core_holds(data, drawings)
    if cuts != [data / p for p in cut_files]:
        raise ValueError("the core shard generation changed during edit screening")
    held = pl.read_parquet(scaffold, columns=["scaffold"])["scaffold"]
    fields = cached_values(data / "cache" / CACHE.name / "murcko_stereo_free_v1", drawings["smiles"].unique().to_list(),
                           structure_chunk, {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, grant(), chunk=512)
    graph_veto = (drawings.join(fields, on="smiles", how="left", validate="m:1")
                  .filter(pl.col("parsed_scaffold").is_null() | pl.col("parsed_hill").is_null() |
                          pl.col("parsed_scaffold").is_in(held.implode()))["metric_key"].unique())
    safe = (spellings.with_columns(pl.col("key").is_in(cut_held.implode()).alias("half_core"),
                                  pl.col("key").is_in(graph_veto.implode()).alias("scaffold_veto"))
            .join(fields.select("smiles", "parsed_hill"), on="smiles", how="left", validate="m:1"))
    checked_edits = edits.join(safe.select("row", "key", "parsed_hill", "half_core", "scaffold_veto"),
                               on=("row", "key"), how="left", validate="m:1", maintain_order="left")
    relevant = (~pl.col("half_core") & ~pl.col("scaffold_veto") & (pl.col("formula") == pl.col("parsed_hill")))
    kept = checked_edits.filter(relevant).select(edits.columns)
    inputs["edit_series"] = {str(rel): published[rel] for rel in witnesses}
    return kept, {"candidate_rows_before": len(edits), "candidate_rows_after": len(kept),
                  "distinct_drawings_examined": len(drawings), "missing_drawings": len(pairs) - len(spellings),
                  "core_veto_keys": len(cut_held), "unknown_cut_drawings": unknown, "scaffold_veto_keys": len(graph_veto)}


def build(data: Path, out: Path, max_candidates: int, reuse: Path | None = None,
          edit_pack: Path | None = None) -> dict:
    binding, veto, members, guarded_scans = certifications(data)
    ref_base = data / ANALOGS
    ref_manifest = load_signed(ref_base / "training-refs.json")
    q = pl.read_parquet(checked(ref_base / "queries.parquet", ref_manifest["outputs"]["queries.parquet"]))
    q = q.select(pl.col("mol_id").cast(pl.Int64), "spectra").explode("spectra").with_columns(preferred=pl.lit(True))
    hits = pl.read_parquet(checked(ref_base / "hits.parquet", ref_manifest["outputs"]["hits.parquet"]))
    binding["analog_training_reference"] = receipt.file_digest(ref_base / "training-refs.json")
    guard = load_signed(data / GUARD / "manifest.json")
    blocked_ref = pl.read_parquet(checked(data / GUARD / "outer-keys.parquet", guard["outputs"]["outer-keys.parquet"]))
    if ref_manifest["guard"] != load_signed(data / MEASURED / "population.json")["extra_embargo"]:
        raise ValueError("the analog reference artifact was not built with the same joint acquisition embargo")
    if hits["metric_key"].is_in(blocked_ref["metric_key"].implode()).any():
        raise ValueError("a certified analog donor carries an outer query key")
    mapped = hits.join(pl.read_parquet(ref_base / "queries.parquet").select("qid", truth_key="metric_key"),
                       on="qid", validate="m:1")
    if mapped["metric_key"].eq(mapped["truth_key"]).any():
        raise ValueError("a query identity supplied an analog to itself")

    corpus = pl.read_parquet(checked(data / KEYS, guard["inputs"][str(KEYS)]),
                             columns=["mol_id", "metric_key", "formula"]).cast({"mol_id": pl.Int64})
    anchors = (members.filter(pl.col("spectra").list.len() > 0)
               .join(corpus.rename({"metric_key": "truth_key", "formula": "cert_formula"}), on="mol_id", validate="1:1")
               .filter((pl.col("truth_key").str.len_chars() == 14) & ~pl.col("truth_key").is_in(veto.implode()))
               .join(member_scan_rows(members, guarded_scans, q), on="mol_id", validate="1:1"))
    if anchors.select((pl.col("formula") != pl.col("cert_formula")).fill_null(True).any()).item():
        raise ValueError("member formula is different from its audited corpus formula")
    meta = pl.read_parquet(checked(data / "corpus/spectra_store/meta.parquet",
                                 guard["inputs"]["corpus/spectra_store/meta.parquet"]),
                           columns=["precursor_mz", "adduct", "mol_id"]).with_row_index("pivot").rename({"mol_id": "scan_owner"})
    anchors = (anchors.with_columns(pivot=pl.col("fit_spectra").list.first().cast(pl.UInt32))
               .join(meta, on="pivot", validate="1:1"))
    scans = (anchors.select("mol_id", "fit_spectra").explode("fit_spectra", empty_as_null=False)
             .with_columns(pivot=pl.col("fit_spectra").cast(pl.UInt32))
             .join(meta.select("pivot", "scan_owner"), on="pivot", how="left", validate="m:1"))
    if scans["mol_id"].ne(scans["scan_owner"]).fill_null(True).any():
        raise ValueError("a selected scan is attached to another owner")
    sources = data / OMNI / "rivals-v1"
    rival_manifest = load_signed(sources / "manifest.json")
    formula_groups = pl.read_parquet(data / KMINE / "groups.parquet", columns=["group", "formula"])
    binding["group_formulas"] = receipt.file_digest(data / KMINE / "groups.parquet")
    bank = (pl.read_parquet(checked(sources / "lists.parquet", rival_manifest["outputs"]["lists.parquet"]))
            .select("group", "row", "kind", "key").join(formula_groups, on="group", validate="m:1")
            .filter(~pl.col("key").is_in(veto.implode())))
    # Depend only on selected guarded positive formula groups with independent same-formula reserve.
    anchors = anchors.join(bank.select("group").unique(), on="group", how="semi")
    verified_truths = (pl.read_parquet(checked(sources / "cands.parquet", rival_manifest["outputs"]["cands.parquet"]))
                       .filter(pl.col("kind") == 0).select("group", mol_id="owner", list_row="row", truth_key="key"))
    anchors = anchors.join(verified_truths, on=["group", "mol_id", "list_row", "truth_key"], how="semi")
    store = data / KMINE / "packed"
    parent_store = store
    pools = pl.read_parquet(data / KMINE / "pool.parquet", columns=["row", "group", "key", "src", "smiles"])
    binding["kmine_pool"] = receipt.file_digest(data / KMINE / "pool.parquet")
    generated = known_edits(data, anchors, veto, pools, formula_groups, binding)
    if edit_pack is not None:
        store, extra, spellings, binding["edit_extension"] = expanded_edits(edit_pack, store, anchors, veto)
        generated = (pl.concat([extra.select(generated.columns), generated], how="vertical_relaxed")
                     .unique(["mol_id", "key"], keep="first", maintain_order=True)
                     .group_by("mol_id", maintain_order=True).head(GENERATED_CAP))
        pools = pl.concat([pools, spellings.select(pools.columns)], how="vertical_relaxed")
    generated, edit_guard = guard_edit_drawings(data, generated, pools, binding)
    store_meta = load_signed(store / "packed.json")
    bags, lists = make_slates(anchors, rival_rows(anchors, bank, generated), max_candidates)
    lists = spectral_channels(data, bags, lists, hits, pools, binding)
    labels = (lists.group_by("bag_id").agg(n=pl.len(), n_true=pl.col("is_true").sum(),
                                          unique_keys=pl.col("key").n_unique())
              .join(bags.select("bag_id", "bag_has_truth"), on="bag_id", validate="1:1"))
    outlier = labels.filter((pl.col("n") != pl.col("unique_keys")) | (pl.col("n") > max_candidates)
                            | (pl.col("n_true") != pl.col("bag_has_truth").cast(pl.UInt32)))
    if len(labels) != len(bags) or len(outlier) or lists["key"].is_in(veto.implode()).any():
        raise ValueError("the sealed roster violates exact-key limits or label/ABSENT invariants")
    mass = lists.filter("is_wrong_formula")["precursor_ppm"].to_numpy()
    if not np.isfinite(mass).all() or (abs(mass) > 10).any():
        raise ValueError("saved wrong-formula rows fall outside precursor tolerance")
    n_rows = len(np.load(store / "atom_off.npy", mmap_mode="r")) - 1
    if lists["row"].min() < 0 or lists["row"].max() >= n_rows:
        raise ValueError(f"a Stage 3 candidate is outside {n_rows} packed molecules")
    edges = data / OMNI / "input-v1/edges.npz"
    reuse_limit = load_signed(parent_store / "packed.json")["molecules"]
    if reuse is not None:
        prior = load_signed(reuse / "edges.json")
        previous = load_signed(checked(reuse / "manifest.json", prior["roster"]))
        prev_store = previous["stores"]
        previous_path = Path(prev_store["packed"]).resolve()
        if (prior["rows_id"] != store_meta["rows_id"] or Path(prev_store["spectra"]).resolve() != (data / KMINE / "spectra").resolve()
                or previous_path not in (store.resolve(), parent_store.resolve())):
            raise ValueError("reused counts belong to another packed graph or spectrum namespace")
        checked(previous_path / "packed.json", previous["inputs"]["packed_graph"])
        if previous_path == store.resolve():
            if previous["inputs"].get("edit_extension") != binding.get("edit_extension"):
                raise ValueError("reused counts have a different packed graph suffix")
            reuse_limit = store_meta["molecules"]
        edges = checked(reuse / "edges.npz", prior["output"])
    bagfile, listfile = out / "bags.parquet", out / "lists_s3.parquet"
    bags.write_parquet(bagfile)
    lists.write_parquet(listfile)
    count = edge_plan(bags, lists, edges, out, reuse_limit)
    binding["known_geometry"] = receipt.file_digest(edges)
    binding["packed_graph"] = receipt.file_digest(store / "packed.json")
    coverage = {"lib": lists["lib_sim_max"].is_not_null().sum(), "analog": lists["ana_wmean"].is_not_null().sum(), "writer": 0}
    stats = {"bags": len(bags), "rows": len(lists), "absent": len(bags.filter(~pl.col("bag_has_truth"))),
             "candidates": lists.group_by("origin").len().to_dicts(),
             "bag_width": labels["n"].quantile(.5), "chemistry_channels": coverage,
             "distinct_acquisitions": bags["spectra"].explode().n_unique(), "edge_plan": count, "edit_guard": edit_guard}
    return {"format": "iso-unified-lists-s3-v1", "stats": stats, "inputs": binding,
            "stores": {"packed": str(store), "parent_packed": str(parent_store),
                       "spectra": str(data / KMINE / "spectra"), "packed_meta": store_meta},
            "outputs": {path.name: receipt.file_digest(path) for path in out.iterdir()},
            "sources": receipt.source_digests()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    p.add_argument("--reuse-edges", type=Path, help="verified prior binary kinetic count projection")
    p.add_argument("--edit-pack", type=Path, help="direct-parent switch graph extension")
    args = p.parse_args()
    if not 2 <= args.max_candidates <= 128:
        p.error("--max-candidates must be between 2 and 128")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lists-s3-", dir=args.out.parent) as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        with usage.Scope() as scope:
            manifest = build(args.data.resolve(), stage, args.max_candidates, args.reuse_edges, args.edit_pack)
        manifest["usage"] = scope.report()
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(args.out)
    print(json.dumps(manifest["stats"], indent=2), flush=True)


if __name__ == "__main__":
    main()
