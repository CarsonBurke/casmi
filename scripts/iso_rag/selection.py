"""Certify an independent Stage 3 selection/calibration query roster and native reuse plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.data.mirrors import groups
from casmi.forward.refit import require_reference_prefix
from scripts.bench.series_copies import MIN_PEAKS
from scripts.iso_rag.c1_census import (
    ANALOG,
    ATLAS,
    GUARD,
    LIBRARY,
    META,
    OMNI_FIT,
    checked,
    output,
    read,
    replay_candidates,
    source_snapshots,
)
from scripts.iso_rag.reference_guard import copy_components

S2 = Path("e2s/ksel/s2.parquet")
KMINE = Path("e2s/kmine2")
OMNI = OMNI_FIT.parent
MAX_SCANS = 3
N_INHERITED_GROUPS = 500


def inherited_groups(members: pl.DataFrame, rivals: pl.Series, base_held: pl.Series) -> np.ndarray:
    """Replay the frozen inherited group draw, before any new selection labels are read."""
    eligible = (members.filter(~pl.col("group").is_in(base_held.implode()) & (pl.col("spectra").list.len() > 0))
                .group_by("group").len().filter((pl.col("len") >= 2) & pl.col("group").is_in(rivals.implode()))
                ["group"].sort().to_numpy())
    if len(eligible) < N_INHERITED_GROUPS:
        raise ValueError("the inherited IsoFormer group selection is incomplete")
    return np.sort(np.random.default_rng(0).permutation(eligible)[:N_INHERITED_GROUPS])


def inherited_veto(bags: pl.DataFrame, candidates: pl.DataFrame, held_groups: np.ndarray):
    """Keep all inherited selection keys vetoed from fit, including cross-formula candidates."""
    is_validation = pl.col("group").is_in(pl.Series(held_groups).implode())
    previous = bags.filter(is_validation)
    fit_ids = bags.filter(~is_validation)["bag_id"]
    veto = previous.select(pl.col("truth_key").alias("metric_key")).unique().sort("metric_key")
    crossed = (candidates.filter(pl.col("bag_id").is_in(fit_ids.implode())
                                 & pl.col("key").is_in(veto["metric_key"].implode()))
               .select("bag_id", "row", "key").unique().sort("bag_id", "row"))
    return previous.height, veto, crossed


def reserve_decisions(
    reserve: pl.DataFrame, keys: pl.DataFrame, source_rows: np.ndarray, fit_rows: np.ndarray,
    synthetic_excluded: pl.Series, closure: np.ndarray,
) -> pl.DataFrame:
    """Quarantine source prior-variant owners and related acquisition components."""
    protected = keys.filter(pl.col("metric_key").is_in(synthetic_excluded.implode())
                            | pl.col("key").is_in(synthetic_excluded.implode()))["mol_id"]
    source_protected = reserve["mol_id"].is_in(protected.implode()).to_numpy()
    component = closure[source_rows]
    protected_copy = np.isin(component, np.unique(component[source_protected])) & ~source_protected
    fit_copy = np.isin(component, np.unique(closure[fit_rows]))
    return reserve.with_columns(
        synthetic_only_key=pl.Series(source_protected), synthetic_only_copy=pl.Series(protected_copy),
        fit_copy=pl.Series(fit_copy), kept_for_lane=pl.Series(~(source_protected | protected_copy | fit_copy)),
    )


def partition_roster(roster: pl.DataFrame, copies: np.ndarray) -> pl.DataFrame:
    """Assign whole formula/copy components to one of two predeclared lanes."""
    if roster.height < 2 or not roster["mol_id"].is_unique().all() or not roster["metric_key"].is_unique().all():
        raise ValueError("one distinct corrected owner per query is required")
    roster = roster.sort("metric_key").with_row_index("qid")
    scopes = pl.concat([
        roster.select("qid", scope=pl.concat_str(pl.lit("formula:"), "formula")),
        (roster.select("qid", "spectra").explode("spectra", empty_as_null=False)
         .with_columns(scope=pl.Series(copies[roster["spectra"].explode(empty_as_null=False).to_numpy()]))
         .select("qid", scope=pl.concat_str(pl.lit("copy:"), "scope"))),
    ])
    edges = scopes.with_columns(root=pl.col("qid").min().over("scope")).filter(pl.col("qid") != pl.col("root"))
    component = groups(roster.height, edges["qid"].to_numpy(), edges["root"].to_numpy())
    tab = roster.with_columns(component=pl.Series(component.astype(np.int64)))
    by_component = (tab.group_by("component").len()
                    .with_columns(order=pl.col("component").hash(seed=20261124))
                    .sort("len", "order", descending=[True, False]))
    assigned = {}
    sizes = {"selection": 0, "calibration": 0}
    for label, count in by_component.select("component", "len").iter_rows():
        lane = min(sizes, key=sizes.get)
        sizes[lane] += count
        assigned[label] = lane
    if min(sizes.values()) == 0:
        raise ValueError("the reserved formula/copy closure cannot support two independent lanes")
    return tab.with_columns(
        lane=pl.Series([assigned[x] for x in component]),
    ).sort("qid")


def native_graph_inputs(data: Path, slab: dict) -> tuple[Path, list[Path]]:
    """Verify the actual graph generation and any signed physical row extension."""
    native_store = Path(slab["stores"]["packed"])
    native_graph = checked(native_store / "packed.json", slab["inputs"]["packed_graph"])
    graph_meta = read(native_graph)
    if graph_meta != slab["stores"]["packed_meta"]:
        raise ValueError("the native packed graph no longer binds the signed slate")
    base_store = (data / KMINE / "packed").resolve()
    drawing_ledgers = [
        checked(data / KMINE / name, slab["inputs"][stamp]) for name, stamp in (
            ("pool.parquet", "kmine_pool"), ("smiles.parquet", "packed_base_spellings"),
        )
    ]
    if native_store.resolve() == base_store:
        return native_graph, drawing_ledgers
    split = checked(native_store.parent / "manifest.json", slab["inputs"]["edit_extension"])
    extension = read(split)
    stores = extension["stores"]
    if (Path(stores["packed"]).resolve() != native_store.resolve()
            or Path(stores["parent_packed"]).resolve() != base_store
            or stores["packed_meta"] != graph_meta
            or stores["parent_packed_meta"] != read(base_store / "packed.json")):
        raise ValueError("the signed kinetic extension does not bind the base row space")
    checked(native_graph, extension["outputs"]["packed/packed.json"])
    drawing_ledgers.append(output(split.parent, extension, "edits.parquet"))
    return native_graph, drawing_ledgers


def reuse_plan(data: Path, path: Path, slab: dict, roster: pl.DataFrame, candidates: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    """Recognize exact-drawing reuse and count signed rival keys by formula."""
    native_graph, drawing_ledgers = native_graph_inputs(data, slab)
    graph_limit = read(native_graph)["molecules"]
    atom_off = np.load(native_graph.parent / "atom_off.npy", mmap_mode="r", allow_pickle=False)
    if len(atom_off) != graph_limit + 1:
        raise ValueError("the packed atom offsets do not address the signed native row order")
    source = pl.concat([
        pl.scan_parquet(x).filter(pl.col("smiles").is_in(roster["smiles"].implode()))
        .select("row", "smiles").collect(engine="streaming") for x in drawing_ledgers
    ]).unique()
    source = source.filter((pl.col("row") >= 0) & (pl.col("row") < graph_limit))
    if source.height:
        row = source["row"].to_numpy()
        source = source.filter(pl.Series(atom_off[row + 1] > atom_off[row]))
    exact = (source.join(roster.select("qid", "smiles"), on="smiles", how="inner", validate="m:m")
             .sort("qid", "row").unique("qid", keep="first", maintain_order=True).select("qid", "row"))
    same_formula = (candidates.filter(pl.col("origin").is_in(["same_formula", "mass_window", "truth"]))
                    .filter(~pl.col("key").is_in(roster["metric_key"].implode()))
                    .group_by("formula").agg(pl.col("key").n_unique().alias("known_rival_keys")))
    reuse = (roster.select("qid", "metric_key", "formula", "lane").join(exact, on="qid", how="left", validate="1:1")
             .join(same_formula, on="formula", how="left", validate="m:1")
             .with_columns(pl.col("known_rival_keys").fill_null(0)).sort("qid"))
    spectra_dir = Path(slab["stores"]["spectra"])
    kept = np.load(spectra_dir / "kept.npy", mmap_mode="r", allow_pickle=False)
    off = np.load(spectra_dir / "off.npy", mmap_mode="r", allow_pickle=False)
    qrows = roster["spectra"].explode(empty_as_null=False).to_numpy()
    if len(kept) + 1 != len(off) or (qrows >= len(kept)).any():
        raise ValueError("native packed spectra has the wrong physical row space")
    reusable = kept[qrows] & (off[qrows + 1] > off[qrows])
    return {
        "native_truth_graphs_exact": exact.height,
        "native_truth_graphs_to_pack": roster.height - exact.height,
        "native_selected_scans_reused": int(reusable.sum()),
        "native_selected_scans_to_pack": int((~reusable).sum()),
        "queries_with_at_least_2_signed_rivals": reuse.filter(pl.col("known_rival_keys") >= 2).height,
        "queries_with_at_least_32_signed_rivals": reuse.filter(pl.col("known_rival_keys") >= 32).height,
        "inputs": {"native_pack": receipt.file_digest(native_graph),
                   "native_drawings": {str(p): receipt.file_digest(p) for p in drawing_ledgers},
                   "native_scan_offsets": receipt.file_digest(spectra_dir / "off.npy"),
                   "native_slate": receipt.file_digest(path / "manifest.json")},
    }, reuse


def prepare(data: Path, slate_path: Path, out: Path, replay_limit: int) -> dict:
    guard_path, fit_path = data / GUARD / "manifest.json", data / OMNI_FIT / "manifest.json"
    guard, fit, slab = read(guard_path), read(fit_path), read(slate_path / "manifest.json")
    if guard["format"] != 2 or any(fit["report"]["overlap"].values()):
        raise ValueError("incompatible signed joint guard or nonzero Omni-NP fit exposure")
    checked(fit_path, slab["inputs"]["positive"])
    checked(guard_path, fit["inputs"]["guard"])
    native_path = output(slate_path, slab, "bags.parquet")
    lpath = output(slate_path, slab, "lists_s3.parquet")
    bags = pl.read_parquet(native_path, columns=["bag_id", "group", "truth_key", "mol_id", "spectra"])
    candidates = pl.read_parquet(lpath, columns=["bag_id", "row", "key", "formula", "origin"])
    members = pl.read_parquet(output(fit_path.parent, fit, "members.parquet"), columns=["mol_id", "group", "spectra"])
    manifest_rivals = checked(data / OMNI / "rivals-v1/manifest.json", slab["inputs"]["rivals"])
    rivals = pl.read_parquet(output(manifest_rivals.parent, read(manifest_rivals), "lists.parquet"), columns=["group", "key"])
    s2 = pl.read_parquet(checked(data / S2, fit["inputs"][str(S2)]), columns=["group"])["group"].unique()
    inherited_n, veto, crossed = inherited_veto(bags, candidates, inherited_groups(members, rivals["group"], s2))

    atlas = pl.read_parquet(checked(data / ATLAS, guard["inputs"][str(ATLAS)]),
                            columns=["mol_id", "metric_key", "key", "smiles", "formula"])
    corpus = pl.read_parquet(checked(data / META, guard["inputs"][str(META)]),
                             columns=["mol_id", "spec_id", "lib", "adduct_id", "high_res", "n_peaks"])
    analog_path = data / ANALOG
    mirror = read(analog_path)["guard"]["mirrors"]
    refs = pl.read_parquet(checked(data / LIBRARY / "meta.parquet", mirror["serving_meta"]),
                           columns=["mol_id", "spec_id", "mode", "precursor_mz"])
    require_reference_prefix(corpus, refs)
    source_rows = np.load(output(guard_path.parent, guard, "selection-scans.npy"), allow_pickle=False)
    if (source_rows.ndim != 1 or len(source_rows) != guard["selection_scans"] or len(np.unique(source_rows)) != len(source_rows)
            or not len(source_rows) or source_rows.min() < 0 or source_rows.max() >= len(corpus)):
        raise ValueError("invalid selection row namespace")
    reserve = corpus[source_rows].with_columns(spec_row=pl.Series(source_rows))
    reserve_keys = atlas.filter(pl.col("mol_id").is_in(reserve["mol_id"].cast(pl.Int64).unique().implode()))
    reserve = reserve.with_columns(pl.col("mol_id").cast(pl.Int64))
    if (reserve_keys["metric_key"].str.len_bytes().fill_null(0).ne(14).any()
            or reserve_keys.height != reserve["mol_id"].n_unique()
            or reserve_keys["metric_key"].n_unique() != reserve_keys.height):
        raise ValueError("reserve owners do not resolve to unique corrected metric keys")
    held = pl.read_parquet(output(guard_path.parent, guard, "outer-keys.parquet"))["metric_key"]
    synthetic = pl.read_parquet(output(guard_path.parent, guard, "synthetic-excluded-keys.parquet"))["metric_key"]
    known_fit_members = atlas.filter(pl.col("mol_id").is_in(members["mol_id"].implode()))
    known_fit_scans = members["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()
    native_scans = bags["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()
    fit_rows = np.union1d(known_fit_scans, native_scans)
    if (np.intersect1d(source_rows, fit_rows).size or reserve_keys["metric_key"].is_in(held.implode()).any()
            or reserve_keys["key"].is_in(held.implode()).any()
            or reserve_keys["metric_key"].is_in(known_fit_members["metric_key"].implode()).any()
            or reserve_keys["metric_key"].is_in(rivals["key"].implode()).any()
            or reserve_keys["metric_key"].is_in(candidates["key"].implode()).any()
            or reserve["mol_id"].is_in(members["mol_id"].implode()).any()):
        raise ValueError("reserved selection identities or acquisitions intersect the fit or outer guard")

    exact, registered, registered_inputs = source_snapshots(data, refs, mirror)
    direct, budget, replay_inputs = replay_candidates(
        data, refs, source_rows, np.union1d(fit_rows, source_rows), replay_limit,
    )
    witnesses = direct.select("query_row", "reference_row").to_numpy()
    closure = copy_components(exact, np.concatenate((registered, witnesses), axis=0))
    reserve = reserve_decisions(reserve, reserve_keys, source_rows, fit_rows, synthetic, closure)
    choices = (reserve.filter("kept_for_lane").with_columns(pick=pl.col("spec_row").hash(seed=20261124)).sort("mol_id", "pick", "spec_row")
               .group_by("mol_id", maintain_order=True).head(MAX_SCANS)
               .group_by("mol_id", maintain_order=True).agg(spectra=pl.col("spec_row").sort()))
    roster = partition_roster(reserve_keys.join(choices, on="mol_id", how="inner", validate="1:1"), closure)
    reuse, plan = reuse_plan(data, slate_path, slab, roster, candidates)
    reserved_closure = np.flatnonzero(np.isin(closure, np.unique(closure[source_rows])))
    out.mkdir()
    roster.write_parquet(out / "roster.parquet")
    reserve_keys.select("metric_key").sort("metric_key").write_parquet(out / "reserved-keys.parquet")
    veto.write_parquet(out / "inherited-veto-keys.parquet")
    crossed.write_parquet(out / "inherited-veto-rows.parquet")
    plan.write_parquet(out / "native-reuse.parquet")
    direct.write_parquet(out / "copy-witnesses.parquet")
    reserve.write_parquet(out / "scan-decisions.parquet")
    np.save(out / "reserved-copy-rows.npy", reserved_closure, allow_pickle=False)
    return {
        "format": "iso-rag-selection-v1",
        "scope": ("independent of frozen Omni-NP fit at corrected metric key and physical acquisition/copy level; "
                  "joint registered outer embargo and formula/copy-disjoint selection and calibration"),
        "source_owners": reserve_keys.height,
        "source_scans": len(source_rows),
        "synthetic_only_keys_quarantined": reserve.filter("synthetic_only_key")["mol_id"].n_unique(),
        "synthetic_only_key_scans_quarantined": int(reserve["synthetic_only_key"].sum()),
        "synthetic_only_copy_scans_quarantined": int(reserve["synthetic_only_copy"].sum()),
        "fit_copy_scans_quarantined": int(reserve["fit_copy"].sum()),
        "remaining_public_or_e180_scans": int(reserve["kept_for_lane"].sum()),
        "retained_scans_below_containment_peak_floor": reserve.filter(
            pl.col("kept_for_lane") & (pl.col("n_peaks") < MIN_PEAKS)
        ).height,
        "registered_exact_copy_min_peaks": mirror["n_min"],
        "direct_containment_min_peaks": MIN_PEAKS,
        "copy_veto_library_rows": len(reserved_closure),
        "lanes": roster.group_by("lane").agg(pl.len().alias("queries"), pl.col("formula").n_unique().alias("formulas"),
                                             pl.col("spectra").list.len().sum().alias("scans")).sort("lane").to_dicts(),
        "inherited_validation_bags": inherited_n,
        "inherited_fit_veto_rows": crossed.height,
        "inherited_fit_veto_keys": crossed["key"].n_unique(),
        "copy_replay": budget,
        "native": reuse,
        "inputs": {"guard": receipt.file_digest(guard_path), "fit": receipt.file_digest(fit_path),
                   "rivals": receipt.file_digest(manifest_rivals), "analog_index": receipt.file_digest(analog_path),
                   "strict_slate": receipt.file_digest(slate_path / "manifest.json"),
                   "registry": registered_inputs, "replay": replay_inputs},
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.iterdir())},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--slate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-copy-windows", type=int, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f"output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".selection-") as tmp:
        stage = Path(tmp) / "panel"
        with usage.Scope() as scope:
            result = prepare(args.data.resolve(), args.slate.resolve(), stage, args.max_copy_windows)
        result["usage"] = scope.report()
        receipt.write(stage / "manifest.json", result)
        stage.rename(args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
