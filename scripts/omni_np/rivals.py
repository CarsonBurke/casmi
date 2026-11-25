"""Prepare verified same-formula rival lists over the existing kmine2 packed rows."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import CACHE, cached_values
from casmi.chem import metric_keys
from casmi.compile_cache import grant
from casmi.data.held_panels import BENCH, PANELS, SERIES
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.e2s.kgroups import NEAREST, NP_KIND, REACH_DB, REACH_GEN, TRUTH, UNIFORM
from casmi.e2s.kpack import rows_id
from casmi.e2s.ktrain import held_groups
from casmi.forward.refit import signed
from casmi.omni.data import MINED
from scripts.bench.refit_inverse import AUDIT, CORPUS_KEYS_SHA, bound
from scripts.bench.refit_rank_data import structure_chunk
from scripts.omni_np.fitrows import CORE_FEATURES, NOVEL, half_core_holds, packed_keys

GROUPS = "e2s/kgroups"
SUPPORT = "e2s/kmine2"
SEL = "e2s/ksel"
SCAN_META = "corpus/spectra_store/meta.parquet"
OLD_S2 = "tmp/gemini_20261124/stage2/lists_s2.parquet"
NP_PALETTE = "tmp/simdata_20261124/pool-v2"
FORMAT = 1
RIVALS = 40
GUARD_SLACK = 10
NP_QUOTA = 12
MEASURED_QUOTA = 8
OWNER_ROOM = 6

DIRECT_POOL_SOURCES = ("near", "uniform", "slice")
DIRECT_LIST_KINDS = (NEAREST, NP_KIND, UNIFORM)
POOL_FIELDS = ("group", "row", "kind", "key", "src", "owner", "krow", "prow", "smiles", "featurised", "drawn")


def loads_fit(out: Path, donor: bool = False) -> tuple[pl.DataFrame, pl.Series, np.ndarray]:
    manifest = json.loads((out / "manifest.json").read_text())

    def path(name: str) -> Path:
        return signed(out / name, manifest["outputs"][name])

    return (pl.read_parquet(path("donor-members.parquet" if donor else "members.parquet")),
            pl.read_parquet(path("blocked-keys.parquet"))["metric_key"],
            np.load(path("blocked-owners.npy"), allow_pickle=False))


def independent_producer() -> pl.Expr:
    """Identify truly independent catalogue draws from the original producers."""
    direct_lists = (pl.col("src") == "list") & pl.col("kind").is_in(DIRECT_LIST_KINDS)
    direct_pool = pl.col("src").is_in(DIRECT_POOL_SOURCES) & (pl.col("kind") == MINED)
    return ((direct_lists | direct_pool) & ~pl.col("drawn")).fill_null(False)


def admit_producers(pool: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Filter routes whose legacy row identifies an acquisition group but lacks full generator lineage."""
    src, kind = pl.col("src"), pl.col("kind")
    counts = pool.select(
        rejected_legacy_edit_rows=(src == "edit").sum(),
        rejected_legacy_reach_db_rows=((src == "list") & (kind == REACH_DB)).sum(),
        rejected_legacy_reach_generated_rows=((src == "list") & (kind == REACH_GEN)).sum(),
    ).row(0, named=True)
    safe = pool.filter(independent_producer())
    counts["rejected_other_unverified_producer_rows"] = len(pool) - len(safe) - sum(counts.values())
    return safe, counts


def from_held_near_group(groups: pl.Series) -> pl.Expr:
    """Legacy pooled nearest draws used every source-group anchor and retained no individual lineage."""
    return (pl.col("src") == "near") & pl.col("group").is_in(groups.implode())


def resolve_pool(pool: pl.DataFrame, packed: pl.DataFrame, blocked: pl.Series, owners: np.ndarray,
                 n_base: int, n_rows: int) -> tuple[pl.DataFrame, dict]:
    """Use the physical spelling for each base row and the exact-key draw receipt for a unique appended spelling."""
    row = pl.col("row")
    if pool.select((row.is_null() | ~row.is_between(0, n_rows - 1)).any()).item():
        raise ValueError("pool refers to an out-of-range packed row")
    base = (pool.filter(row < n_base)
            .join(packed, on="row", how="left", validate="m:1", suffix="_packed"))
    wrong_source = (pl.col("src") != "list") | (pl.col("krow") != row) | (
        pl.col("smiles") != pl.col("smiles_packed"))
    if base.select(wrong_source.fill_null(True).any()).item():
        raise ValueError("a base pool row does not address its packed drawing")
    base = base.rename({"key": "stored_key"}).drop("smiles_packed")
    appended = pool.filter(row >= n_base)
    valid_route = (pl.col("src").is_in(DIRECT_POOL_SOURCES) & (pl.col("owner") == -1) &
                   (pl.col("prow") >= 0) & (pl.col("krow") == -1))
    if appended.select((~valid_route.fill_null(False)).any()).item():
        raise ValueError("an appended pool row lacks its expected measured or catalogue provenance")
    conflicts = (appended.group_by("row").agg(
        drawings=pl.col("smiles").n_unique(), keys=pl.col("key").n_unique())
        .filter((pl.col("drawings") != 1) | (pl.col("keys") != 1)))
    appended = (appended.join(conflicts.select("row"), on="row", how="anti")
                .with_columns(metric_key=pl.col("key")).rename({"key": "stored_key"}))
    merged = pl.concat((base, appended.select(base.columns)))
    missing = pl.col("smiles").is_null() | (pl.col("smiles") == "") | (
        pl.col("metric_key").str.len_chars() != 14).fill_null(True)
    ancestry = ((pl.col("src") == "list") &
                ((pl.col("owner") < 0) | pl.col("owner").is_in(pl.Series(owners).implode()))).fill_null(True)
    embargo = (pl.col("metric_key").is_in(blocked.implode()) |
               pl.col("stored_key").is_in(blocked.implode()).fill_null(False))
    kept = merged.filter(~(missing | ancestry | embargo))
    return kept, {"bad_packed_aliases": len(conflicts), "unresolved_rows": merged.filter(missing).height,
                  "held_owner_rows": merged.filter(ancestry).height, "held_key_rows": merged.filter(embargo).height}


def truth_projection(base_cands: pl.DataFrame, packed: pl.DataFrame, active: pl.DataFrame,
                     held: np.ndarray, blocked: pl.Series) -> pl.DataFrame:
    """Keep fit truths and the trainer's S2 group sentinels, all keyed by the packed drawing."""
    truth = base_cands.filter(pl.col("kind") == TRUTH)
    fit = truth.join(active.select("group", owner="mol_id", truth_key="metric_key", list_row="list_row"),
                     on=["group", "owner"], how="inner", validate="1:1")
    if fit.select(((pl.col("row") != pl.col("list_row")) | pl.col("key").is_in(blocked.implode())).any()).item():
        raise ValueError("a fit truth addresses a different list drawing or a held identity")
    fit = fit.drop("list_row")
    s2 = truth.filter(pl.col("group").is_in(pl.Series(held).implode())).with_columns(
        truth_key=pl.lit(None, dtype=pl.String))
    out = (pl.concat((fit, s2)).join(packed.select("row", "metric_key"), on="row", how="left", validate="m:1"))
    invalid = ((pl.col("metric_key").str.len_chars() != 14).fill_null(True) |
               (pl.col("truth_key").is_not_null() & (pl.col("metric_key") != pl.col("truth_key"))) |
               (pl.col("truth_key").is_not_null() & pl.col("metric_key").is_in(blocked.implode())))
    if out.filter(invalid).height:
        raise ValueError("a projected truth does not match its audited exact drawing key")
    # The held group's truth keys may be used to block lists, but its rows are never in a training unit.
    return out.with_columns(key=pl.col("metric_key")).select(base_cands.columns).sort("group", "owner")


def physical_lanes(data: Path, members: pl.DataFrame) -> pl.DataFrame:
    """Count public and Enveda-180 lane availability from the signed physical member scans."""
    meta = pl.read_parquet(data / SCAN_META, columns=["mol_id", "lib"])
    scans = members["spectra"].explode(empty_as_null=False).to_numpy()
    at = np.repeat(np.arange(len(members)), members["spectra"].list.len().to_numpy())
    if not len(scans) or (scans < 0).any() or scans.max() >= len(meta):
        raise ValueError("expanded rival roles require valid physical spectra")
    scan_meta = meta[scans]
    if not np.array_equal(scan_meta["mol_id"].to_numpy(), members["mol_id"].to_numpy()[at]):
        raise ValueError("expanded training scans do not address their certified owners")
    e180 = (scan_meta["lib"] == "enveda-180").to_numpy()
    has_e180 = np.bincount(at[e180], minlength=len(members)) > 0
    has_public = np.bincount(at[~e180], minlength=len(members)) > 0
    if not np.array_equal(has_e180, members["e180"].to_numpy()) or not np.array_equal(has_public, ~has_e180):
        raise ValueError("the signed donor role mixes public and Enveda-180 acquisitions")
    return members.with_columns(pl.Series("has_e180", has_e180), pl.Series("has_public", has_public))


def measured_bank(active: pl.DataFrame, groups: pl.DataFrame, packed: pl.DataFrame,
                  blocked: pl.Series, prior: pl.DataFrame | None = None) -> pl.DataFrame:
    """Offer already packed independent measured rivals to other fit groups of the same formula."""
    available = (active.group_by("formula", "metric_key", "row", maintain_order=True)
                 .agg(pl.col("np_member").any()))
    bank = available.unique(
        ["formula", "metric_key"], keep="first", maintain_order=True)
    bank = (bank.sort("formula", "np_member", "metric_key").with_columns(
        at=pl.int_range(pl.len()).over("formula", "np_member"))
        .filter(pl.col("at") < pl.when(pl.col("np_member")).then(NP_QUOTA + OWNER_ROOM)
                .otherwise(MEASURED_QUOTA + OWNER_ROOM)).drop("at"))
    eligible_groups = groups.select("group", "formula")
    bank = bank.join(eligible_groups, on="formula")
    if prior is not None:
        # Keep the previous measured candidates only where they now also have an independently active
        # physical owner. This restores rows displaced from the per-formula prefix after corpus expansion.
        roles = ["row", "metric_key", "formula"]
        retained = (prior.join(available, on=roles, how="inner", validate="m:1")
                    .join(eligible_groups, on=["group", "formula"], how="semi"))
        bank = pl.concat((bank, retained.select(bank.columns))).unique(["group", "row"])
    bank = bank.join(packed, on=["row", "metric_key"], how="inner", validate="m:1").filter(
        ~pl.col("metric_key").is_in(blocked.implode()))
    return bank.with_columns(
        src=pl.lit("measured"), kind=pl.lit(MINED, pl.Int64), owner=pl.lit(-1, pl.Int64),
        catalogue_np=pl.col("np_member"), drawn=pl.lit(False),
    ).select("group", "row", "metric_key", "smiles", "src", "kind", "owner", "catalogue_np", "drawn")


def nominate(candidates: pl.DataFrame, limit: int | pl.Expr = RIVALS, reserve_extra: bool = False) -> pl.DataFrame:
    """Allocate independent NP and measured opportunities before other same-formula isomers."""
    rows = candidates.with_columns(
        bucket=(pl.when(pl.col("np_member")).then(pl.lit("np"))
                .when(pl.col("measured")).then(pl.lit("measured")).otherwise(pl.lit("other"))),
        hard=(pl.col("src") == "near") | (pl.col("kind") == NEAREST),
    )
    # Prefer evidenced NP, measured, and chemically close candidates before the cache pointer.
    priority_columns = ["np_member", "measured", "hard", "cached"]
    if "prior_group" in rows.columns:
        priority_columns.insert(0, "prior_group")
    rows = (rows.sort("group", *priority_columns, "row", "owner", "src",
                      descending=[False, *([True] * len(priority_columns)), False, False, False])
            .unique(["group", "metric_key"], keep="first", maintain_order=True)
            .with_columns(within=pl.int_range(pl.len()).over("group", "bucket")))
    quotas = {"np": NP_QUOTA, "measured": MEASURED_QUOTA, "other": 0}
    if reserve_extra:
        quotas = quotas | {"np": NP_QUOTA + 4, "measured": MEASURED_QUOTA + 2}
    quota = pl.col("bucket").replace_strict(quotas)
    previous = pl.col("prior_group") if "prior_group" in rows.columns else pl.lit(False)
    rows = rows.with_columns(
        priority=(pl.when(previous).then(-1)
                  .when((pl.col("bucket") == "np") & (pl.col("within") < quota)).then(0)
                  .when((pl.col("bucket") == "measured") & (pl.col("within") < quota)).then(1)
                  .when(pl.col("hard")).then(2).otherwise(3)))
    rows = (rows.sort("group", "priority", "cached", "row", descending=[False, False, True, False])
            .filter(pl.int_range(pl.len()).over("group") < limit))
    first = pl.int_range(pl.len()).over("group", "owner", "kind") == 0
    return rows.with_columns(
        near=pl.when((pl.col("owner") >= 0) & (pl.col("src") == "list") &
                     (pl.col("kind") == NEAREST) & first)
        .then(pl.col("owner")).otherwise(-1),
        logw=pl.lit(0., pl.Float32),
    )


def build(data: Path, fit: Path, out: Path, workers: int, limit: int, *,
          prior: pl.DataFrame | None = None) -> tuple[dict, list[Path]]:
    """Build lists with a rival cap, or with a full-context width if a checked prior proof is supplied."""
    members, blocked, blocked_owners = loads_fit(fit, donor=prior is not None)
    base, source, sel = (data / p for p in (GROUPS, SUPPORT, SEL))
    store = json.loads((source / "store.json").read_text())
    n_base, n_rows = store["base_records"], store["records"]
    if rows_id(source / "packed") != store["rows_id"]:
        raise ValueError("the pool uses a different packed row order")
    order = np.load(source / "order.npy", mmap_mode="r", allow_pickle=False)
    if len(order) != n_rows or not np.array_equal(order[:n_base], np.arange(n_base)):
        raise ValueError("kmine2 does not preserve the kgroups base row prefix")
    held = held_groups(sel, base)
    member_truths = pl.read_parquet(base / "cands.parquet")
    corpus_path = bound(data / AUDIT / "corrected_corpus_metric_keys.parquet", CORPUS_KEYS_SHA)
    structures = data / "corpus/structures.parquet"
    catalogue_rows = pl.read_parquet(structures, columns=["mol_id", "mass"])
    corpus = (pl.read_parquet(corpus_path, columns=["mol_id", "metric_key"])
              .join(catalogue_rows, on="mol_id", validate="1:1").cast({"mol_id": pl.Int64}))
    masks = data / "e2s/isomers"
    anchor = np.load(masks / "anchors/own.npy", mmap_mode="r", allow_pickle=False)[corpus["mol_id"].to_numpy()]
    flags = np.load(masks / "flags.npy", mmap_mode="r", allow_pickle=False)
    corpus = corpus.with_columns(np_member=pl.Series((anchor >= 0) & ((flags[np.maximum(anchor, 0)] &
                                                                      (COCONUT | LOTUS)) != 0)))
    active = (members.filter((pl.col("spectra").list.len() > 0) &
                             ~pl.col("group").is_in(pl.Series(held).implode()))
              .join(corpus, on="mol_id", how="left", validate="1:1"))
    if active.select((pl.col("metric_key").is_null() | pl.col("metric_key").is_in(blocked.implode()) |
                      pl.col("mol_id").is_in(pl.Series(blocked_owners).implode())).any()).item():
        raise ValueError("an active member is unresolved or held")
    listed = active.join(member_truths.filter(pl.col("kind") == TRUTH).select("group", mol_id="owner"),
                         on=["group", "mol_id"], how="semi")
    # Equivalent owners contribute measurements independently. Keep only one truth column per metric key
    # in a donor unit so their alternate drawings never become competing targets.
    distinct = (listed.with_columns(usable_scans=pl.col("spectra").list.len())
                .sort("group", "metric_key", "usable_scans", "mol_id", descending=[False, False, True, False])
                .unique(["group", "metric_key"], keep="first", maintain_order=True))
    if prior is not None:
        distinct = physical_lanes(data, distinct)
    else:
        distinct = distinct.with_columns(has_e180=pl.col("e180"), has_public=~pl.col("e180"))
    group_cells = (distinct.group_by("group").agg(
        formula=pl.col("formula").first(), formula_count=pl.col("formula").n_unique(),
        n_members=pl.len(), n_e180=pl.col("has_e180").sum(), n_public=pl.col("has_public").sum(),
        n_np=pl.col("np_member").sum(), n_scans=pl.col("spectra").list.len().sum(),
        mass=pl.col("mass").first())
        .filter((pl.col("n_e180") >= 2) | (pl.col("n_public") >= 2)))
    if group_cells.is_empty() or group_cells["formula_count"].ne(1).any():
        raise ValueError("the fit requires nonempty same-formula donor support")
    groups = group_cells.drop("formula_count").with_columns(
        mass_band=(pl.when(pl.col("mass") >= 650).then(pl.lit(">=650"))
                   .when(pl.col("mass") >= 500).then(pl.lit("500-649")).otherwise(pl.lit("<500"))),
        cell=(pl.when(pl.col("n_public") == 0).then(pl.lit("e180"))
              .when(pl.col("n_e180") == 0).then(pl.lit("public")).otherwise(pl.lit("mixed"))),
    )
    packed = (pl.read_parquet(base / "smiles.parquet").join(
        packed_keys(base / "smiles.parquet").rename({"packed_key": "metric_key"}), on="row", validate="1:1"))
    if len(packed) != n_base:
        raise ValueError("kgroups drawings do not cover the base store")
    cands = truth_projection(member_truths, packed, distinct, held, blocked)
    cands.write_parquet(out / "cands.parquet")
    viable = groups["group"]
    raw = (pl.scan_parquet(source / "pool.parquet").select(*POOL_FIELDS)
           .filter(pl.col("group").is_in(viable.implode()) & pl.col("featurised") & (pl.col("kind") != TRUTH))
           .collect(engine="streaming"))
    independent, producer_counts = admit_producers(raw)
    raw_count = len(raw)
    del raw
    blocked_near_groups = members.filter(pl.col("mol_id").is_in(pl.Series(blocked_owners).implode()))["group"].unique()
    held_near = from_held_near_group(blocked_near_groups)
    removed_near = independent.select(held_near.sum()).item()
    independent = independent.filter(~held_near)
    owners = independent.filter(pl.col("src") == "list").select("group", "owner").unique()
    if owners.join(members.select("group", owner="mol_id"), on=["group", "owner"], how="anti").height:
        raise ValueError("a legacy direct list candidate names an owner outside its source group")
    rows, report = resolve_pool(independent, packed, blocked, blocked_owners, n_base, n_rows)
    del independent
    provenance = rows["prow"].to_numpy()
    if provenance.max(initial=-1) >= len(flags):
        raise ValueError("pool catalogue rows belong to another isomer store")
    rows = rows.with_columns(pl.Series("catalogue_np",
        (provenance >= 0) & ((flags[np.maximum(provenance, 0)] & (COCONUT | LOTUS)) != 0)))
    rows = rows.with_columns(catalogue_np=pl.col("catalogue_np") | (pl.col("kind") == NP_KIND))
    rows = pl.concat((rows.select("group", "row", "metric_key", "smiles", "src", "kind", "owner", "catalogue_np", "drawn"),
                      measured_bank(active, groups, packed, blocked, prior)))
    del packed
    alias = (rows.select("row", "metric_key", "smiles").unique().group_by("row").len()
             .filter(pl.col("len") != 1))
    if alias.height:
        raise ValueError("selected packed row has ambiguous actual spellings or metric keys")
    own = active.select("group", "metric_key").unique()
    # Veto every clean original group member's key, including members whose drawing will be solo-only.
    rows = rows.join(own, on=["group", "metric_key"], how="anti")
    known_np = rows.filter("catalogue_np")["metric_key"].unique()
    palette = data / NP_PALETTE
    pm = json.loads((palette / "manifest.json").read_text())
    np_file = signed(palette / "np-catalogue.parquet", pm["outputs"]["np-catalogue.parquet"])
    known_np = pl.concat((known_np, corpus.filter("np_member")["metric_key"],
                          pl.read_parquet(np_file, columns=["metric_key"])["metric_key"])).unique()
    known_measured = corpus["metric_key"].unique()
    # Stage2 membership is a geometry reuse hint. Its inherited near values and scores are never loaded.
    cached = pl.read_parquet(data / OLD_S2, columns=["group", "row"]).cast({"group": pl.Int64, "row": pl.Int64})
    rows = (rows.join(cached.unique().with_columns(cached=pl.lit(True)), on=["group", "row"],
                      how="left", validate="m:1").with_columns(
        cached=pl.col("cached").fill_null(False), np_member=pl.col("metric_key").is_in(known_np.implode()),
        measured=pl.col("metric_key").is_in(known_measured.implode())))
    supply = len(rows)
    cap: int | pl.Expr = limit
    rows = rows.join(groups.select("group", "formula", "n_members"), on="group", validate="m:1")
    if prior is not None:
        cap = limit - pl.col("n_members").cast(pl.Int64)
        if groups["n_members"].max() >= limit:
            raise ValueError("no same-formula rival room in a full-context group")
        proof = ["row", "metric_key", "formula"]
        rows = (rows.join(prior.select(proof).unique().with_columns(prior_drawing=pl.lit(True)),
                          on=proof, how="left", validate="m:1")
                .join(prior.with_columns(prior_group=pl.lit(True)), on=["group", *proof],
                      how="left", validate="m:1")
                .with_columns(pl.col("prior_drawing", "prior_group").fill_null(False)))
        # The positive receipt verifies exact half-cores for both physical spellings for these owners.
        certified_core = pl.concat((active.select("row", "metric_key"),
                                    active.select(row="list_row", metric_key="metric_key"))).unique()
        rows = (rows.join(certified_core.with_columns(member_core=pl.lit(True)),
                          on=["row", "metric_key"], how="left", validate="m:1")
                .with_columns(pl.col("member_core").fill_null(False)))
    else:
        rows = rows.with_columns(prior_drawing=pl.lit(False), member_core=pl.lit(False))
    # Audit a bounded prefix so held-out screening never needs the entire source pool re-featured.
    rows = nominate(rows, cap + GUARD_SLACK, reserve_extra=True).drop(
        "bucket", "hard", "within", "priority", "near", "logw")
    before_series = len(rows)
    pending = rows.filter(~(pl.col("prior_drawing") | pl.col("member_core"))).select("smiles", "metric_key").unique()
    cut_held, missing_cuts, cut_inputs = half_core_holds(data, pending)
    rows = rows.filter(~pl.col("metric_key").is_in(cut_held.implode()))
    after_cuts = len(rows)
    scaffold_path, sha = PANELS[SERIES].scaffolds[0]
    scaffold_file = bound(data / "bench" / scaffold_path.relative_to(BENCH), sha)
    held_scaffolds = pl.read_parquet(scaffold_file, columns=["scaffold"])["scaffold"]
    check = rows.filter(~pl.col("prior_drawing")).select("smiles", "metric_key").unique()
    drawings = check["smiles"].unique().to_list()
    fields = cached_values(data / "cache" / CACHE.name / "murcko_stereo_free_v1", drawings, structure_chunk,
                           {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, workers, chunk=512)
    rejected = (fields.filter(pl.col("parsed_scaffold").is_null() | pl.col("parsed_hill").is_null() |
                              pl.col("parsed_scaffold").is_in(held_scaffolds.implode()))
                .join(check, on="smiles")["metric_key"].unique())
    rows = (rows.filter(~pl.col("metric_key").is_in(rejected.implode()))
            .join(fields.select("smiles", "parsed_hill"), on="smiles", how="left", validate="m:1"))
    resolved_formula = pl.col("prior_drawing") | (pl.col("parsed_hill") == pl.col("formula")).fill_null(False)
    formula_out = rows.filter(~resolved_formula).height
    rows = rows.filter(resolved_formula).drop("parsed_hill", "formula")
    chosen = nominate(rows, cap)
    if chosen.is_empty():
        raise ValueError("no safe same-formula rivals available")
    overlap = {
        "uncertified_producer_rows": chosen.filter(
            ~(independent_producer() | ((pl.col("src") == "measured") & ~pl.col("drawn")))).height,
        "held_group_pooled_near_rows": chosen.filter(held_near).height,
        "held_keys": int(chosen["metric_key"].is_in(blocked.implode()).sum()),
        "held_parent_rows": int(chosen["owner"].is_in(pl.Series(blocked_owners).implode()).sum()),
        "clean_z_veto_keys": int(chosen["metric_key"].is_in(cut_held.implode()).sum()),
        "held_scaffold_or_unknown_keys": int(chosen["metric_key"].is_in(rejected.implode()).sum()),
        "group_truth_keys": chosen.join(own, on=["group", "metric_key"], how="semi").height,
    }
    if any(overlap.values()):
        raise ValueError(f"an embargoed identity, parent or exact truth entered a rival list: {overlap}")
    appended = (chosen.filter((pl.col("row") >= n_base) & ~pl.col("prior_drawing"))
                .select("metric_key", "smiles").unique())
    computed = np.char.decode(metric_keys(appended["smiles"], workers), "ascii")
    if not np.array_equal(computed, appended["metric_key"].to_numpy()):
        raise ValueError("an appended rival's packed spelling disagrees with its canonical metric key")
    chosen.rename({"metric_key": "key", "hard": "near_proxy"}).select(
        "group", "row", "kind", "key", "near", "logw", "np_member", "measured", "near_proxy"
    ).write_parquet(out / "lists.parquet")
    tally = chosen.group_by("group").agg(
        n_rivals=pl.len(), np_rivals=pl.col("np_member").sum(), measured_rivals=pl.col("measured").sum(),
        near_rivals=pl.col("hard").sum(), deletion_marks=(pl.col("near") >= 0).sum(),
        cached_rivals=pl.col("cached").sum())
    by_group = groups.join(tally, on="group", how="left", validate="1:1").fill_null(
        0, matches_supertype=True).sort("group")
    by_group.write_parquet(out / "composition.parquet")
    summary = dict(report | producer_counts, packed_rows=store["rows_id"], overlap=overlap, raw_pool_rows=raw_count,
                   selected_by_producer=chosen.group_by("src", "kind").len().sort("src", "kind").to_dicts(),
                   rejected_held_group_pooled_near_rows=removed_near,
                   equivalent_truth_columns_pruned=len(listed) - len(distinct),
                   initial_supply=supply, before_series=before_series, preaudit_limit=limit + GUARD_SLACK,
                   exact_appended_drawings_verified=len(appended), candidate_drawings_cut_audited=len(pending),
                   candidate_drawings_scaffold_audited=len(drawings),
                   prior_certified_rows=int(chosen["prior_drawing"].sum()),
                   previous_group_rows_restored=(int(chosen["prior_group"].sum()) if prior is not None else 0),
                   candidate_width_max=int(by_group.select((pl.col("n_rivals") + pl.col("n_members")).max()).item()),
                   full_context_groups=int(by_group.filter(pl.col("n_rivals") + pl.col("n_members") == limit).height)
                   if prior is not None else None,
                   cut_or_unknown_rows=before_series - after_cuts, missing_cut_drawings=missing_cuts,
                   scaffold_or_unknown_rows=after_cuts - len(rows) - int(formula_out),
                   different_formula_rows=int(formula_out), selected=len(chosen), audit_groups=len(groups),
                   selected_groups=len(tally), no_rival_groups=len(groups) - len(tally),
                   np_groups=int(by_group["np_rivals"].gt(0).sum()),
                   np_rival_share=chosen["np_member"].mean(), measured_share=chosen["measured"].mean(),
                   old_list_overlap=chosen["cached"].mean(),
                   nonstage2_candidate_pair_ceiling=int(by_group.select(
                       ((pl.col("n_rivals") - pl.col("cached_rivals")) * pl.col("n_scans")).sum()).item()),
                   strata=(by_group.with_columns(np_acquisitions=pl.col("n_np").gt(0))
                           .group_by("np_acquisitions", "cell", "mass_band").agg(
                               pl.len().alias("groups"), pl.col("n_rivals").sum(), pl.col("np_rivals").sum(),
                               pl.col("measured_rivals").sum(), pl.col("near_rivals").sum(),
                               pl.col("deletion_marks").sum()).sort("np_acquisitions", "cell", "mass_band").to_dicts()),
                   producer_scope="Direct database nearest, NP and uniform routes and independent measured bank. "
                                  "Legacy edits and both reach classes are excluded because their actual seed routes "
                                  "are absent even where the final drawing is an exact database row.",
                   near_scope="Pooled catalogue-nearest proposals are withheld for groups with any blocked owner. "
                              "Native kgroups nearest proposals retain a verified direct, unblocked owner.",
                   membership="Exact-key union of signed NP palette, measured COCONUT/LOTUS anchors, "
                              "and evidenced NP pool catalogue rows or kgroups NP draws",
                   geometry_scope="Old list membership by (group,row) is a reuse hint. Verify exact pair counts "
                                  "for the realized step plan before training.")
    paths = [fit / "manifest.json", base / "members.parquet", base / "cands.parquet", base / "smiles.parquet",
             sel / "s2.parquet", source / "store.json", source / "order.npy", source / "pool.parquet",
             corpus_path, structures, masks / "anchors/own.npy", masks / "flags.npy",
             scaffold_file, palette / "manifest.json", np_file, data / OLD_S2, data / CORE_FEATURES,
             data / NOVEL, *cut_inputs]
    if prior is not None:
        paths.extend((data / SCAN_META, fit / "donor-members.parquet"))
    return summary, paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--fitrows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rivals", type=int, default=RIVALS)
    args = parser.parse_args()
    if not 1 <= args.rivals <= 64 - OWNER_ROOM:
        parser.error("choose at most 58 rivals to leave room for the six group truths")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp:
        staged = Path(tmp)
        summary, files = build(args.data, args.fitrows, staged, grant(), args.rivals)
        report = {"format": FORMAT, "summary": summary, "limit": args.rivals,
                  "packed_rows": summary["packed_rows"], "overlap": summary["overlap"], "fitrows": receipt.file_digest(args.fitrows / "manifest.json"),
                  "inputs": {str(p): receipt.file_digest(p) for p in files},
                  "outputs": {p.name: receipt.file_digest(p) for p in staged.iterdir()},
                  "source": receipt.source_digests(), "usage": scope.report()}
        receipt.write(staged / "manifest.json", report)
        staged.rename(args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
