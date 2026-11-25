"""Read Stage 3's certified candidate and acquisition bags without changing membership."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import PackedSpectra, PackedStore, rows_id
from casmi.e2s.ktrain import CostTables, Groups, within
from casmi.isoformer.data import SplitData, fit_unit_batches
from casmi.omni import data as odata


def _checked(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != digest:
        raise ValueError(f"Stage 3 artifact changed after certification: {path}")
    return path


def stage3_binding(root: Path, edges: Path, *, fit_exclusions: Path | None = None,
                   raw_spectra_store: Path | None = None) -> dict:
    """Bind the signed list roster, its native geometry and the physical row namespaces."""
    roster_path = root / "manifest.json"
    roster = json.loads(roster_path.read_text())
    edge_path = edges.with_suffix(".json")
    edge_manifest = json.loads(edge_path.read_text())
    if (roster.get("format") != "iso-unified-lists-s3-v1" or "edit_guard" not in roster["stats"]
            or "edit_series" not in roster["inputs"]):
        raise ValueError("Stage 3 requires the certified direct-parent, series-guarded lists")
    packed = Path(roster["stores"]["packed"])
    query_store = Path(roster["stores"]["spectra"])
    row_namespace = roster["stores"]["packed_meta"]["rows_id"]
    geometry = roster["stats"]["edge_plan"]
    roster_digest = receipt.file_digest(roster_path)
    if (edge_manifest["roster"] != roster_digest or edge_manifest["rows_id"] != row_namespace
            or edge_manifest["keys"] != geometry["pairs"] or edge_manifest["widest"] > 32
            or rows_id(packed) != row_namespace):
        raise ValueError("Stage 3 geometry addresses a different candidate or acquisition namespace")
    _checked(packed / "packed.json", roster["inputs"]["packed_graph"])
    _checked(edges, edge_manifest["output"])
    for name in ("bags.parquet", "lists_s3.parquet"):
        _checked(root / name, roster["outputs"][name])
    binding = {"roster": roster_digest, "geometry": receipt.file_digest(edge_path), "packed": str(packed),
            "spectra": str(query_store), "rows_id": row_namespace, "table": roster["outputs"],
            "members": receipt.file_digest(query_store.parent / "members.parquet"),
            "counts": roster["stats"]}
    if fit_exclusions is not None:
        binding["fit_exclusions"] = receipt.file_digest(fit_exclusions)
    if raw_spectra_store is not None:
        binding["raw_spectra_store"] = {name: receipt.file_digest(raw_spectra_store / name)
                                        for name in ("meta.parquet", "peak_off.npy")}
    return binding


def _present_lists(bags: pl.DataFrame, candidates: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    if (bags["bag_id"].n_unique() != bags.height or bags["mol_id"].n_unique() != bags.height
            or bags.filter((pl.col("split") != "fit") | (pl.col("spectra").list.len() == 0)
                           | (pl.col("spectra").list.n_unique() != pl.col("spectra").list.len())).height):
        raise ValueError("Stage 3 fit bags need unique owners and physical acquisitions")
    wanted = bags.select("bag_id", "bag_has_truth", target_group="group", target_key="truth_key")
    rows = candidates.join(wanted, on="bag_id", validate="m:1")
    labels = rows.group_by("bag_id").agg(
        n=pl.len(), keys=pl.col("key").n_unique(), drawings=pl.col("row").n_unique(), n_truth=pl.col("is_true").sum(),
        rank_count=pl.col("rank").n_unique(), valid=pl.all_horizontal(
            pl.col("row") >= 0, pl.col("key").str.len_chars() == 14, pl.col("group") == pl.col("target_group"),
            pl.col("is_true") == (pl.col("key") == pl.col("target_key")),
            pl.col("is_true") == (pl.col("kind") == odata.TRUTH), pl.col("logw") == 0,
        ).fill_null(False).all(), present=pl.col("bag_has_truth").first())
    if (rows.height != candidates.height or labels.height != bags.height
            or labels.filter(~pl.col("valid") | ~pl.col("n").is_between(2, 64)
                             | (pl.col("n") != pl.col("keys")) | (pl.col("n") != pl.col("drawings"))
                             | (pl.col("n") != pl.col("rank_count"))
                             | (pl.col("n_truth") != pl.col("present").cast(pl.UInt32))).height):
        raise ValueError("Stage 3 candidates violate the sealed exact-key or truth-presence contract")
    return (bags.filter("bag_has_truth").sort("bag_id"),
            rows.filter("bag_has_truth").select(candidates.columns).sort("bag_id", "rank"))


def _structures(bags: pl.DataFrame, candidates: pl.DataFrame, members: pl.DataFrame) -> tuple[Groups, odata.Lists]:
    """Use native CSR containers with one list and one owner per exact Stage 3 bag."""
    roster = bags.join(members, on=["mol_id", "group"], validate="1:1", maintain_order="left")
    if roster.height != bags.height:
        raise ValueError("Stage 3 owners do not match the packed structure roster")
    n = roster.height
    widths = candidates.group_by("bag_id", maintain_order=True).len()["len"].to_numpy()
    offsets = np.r_[0, np.cumsum(widths, dtype=np.int64)]
    owns = roster["mol_id"].to_numpy()
    target = candidates["is_true"].to_numpy()
    columns = np.nonzero(target)[0]
    row = candidates["row"].to_numpy()
    if not np.array_equal(row[columns], roster["list_row"].to_numpy()):
        raise ValueError("signed target row disagrees with the packed measured owner")
    kind = candidates["kind"].to_numpy()
    owner = np.where(target, np.repeat(owns, widths), -1)
    g = Groups(mol_id=owns, row=roster["row"].to_numpy(), list_row=row[columns], group=roster["group"].to_numpy(),
               is_r=np.ones(n, bool), held=np.zeros(n, bool), e180=roster["e180"].to_numpy(),
               spec_off=np.r_[0, np.cumsum(roster["spectra"].list.len().to_numpy(), dtype=np.int64)],
               spec=roster["spectra"].explode(empty_as_null=False).to_numpy(), truth_pos=columns - offsets[:-1],
               g_off=offsets, l_row=row, l_kind=kind, l_owner=owner, l_drawn=np.zeros(len(row), bool))
    lists = odata.Lists.of_groups(g, np.full(len(row), -1, np.int64))
    return g, lists


def _inner_split(bags: pl.DataFrame, candidates: pl.DataFrame, n_val_groups: int, seed: int
                 ) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    formulas, ids = np.unique(bags["truth_formula"].to_numpy(), return_inverse=True)
    if not 0 < n_val_groups < len(formulas):
        raise ValueError("the Stage 3 formula split must leave fit and validation groups")
    val_groups = np.sort(np.random.default_rng(seed).choice(len(formulas), size=n_val_groups, replace=False))
    is_val = np.isin(ids, val_groups)
    hold = bags.filter(pl.Series(is_val))
    use = (pl.col("bag_id").is_in(hold["bag_id"].implode()) | ~pl.col("key").is_in(hold["truth_key"].implode()))
    filtered = candidates.filter(use)
    widths = filtered.group_by("bag_id").len()
    if widths.height != bags.height or int(widths["len"].min()) < 2:
        raise ValueError("the inner exact-key guard removed the last rival of a Stage 3 bag")
    return filtered, ids, is_val, val_groups


def _observed(root: Path, spectra_path: Path, n_val_groups: int, seed: int,
              fit_exclusions: Path | None = None):
    bag_file, list_file = root / "bags.parquet", root / "lists_s3.parquet"
    sealed_bags = pl.read_parquet(bag_file, columns=[
        "bag_id", "mol_id", "group", "truth_key", "truth_formula", "spectra", "bag_has_truth", "split",
    ])
    bags, candidates = _present_lists(sealed_bags, pl.read_parquet(
        list_file, columns=["bag_id", "group", "row", "key", "kind", "is_true", "rank", "logw"],
    ))
    if fit_exclusions is not None:
        blocked = pl.read_parquet(fit_exclusions, columns=["bag_id"]).cast(sealed_bags.select("bag_id").schema)
        if (blocked["bag_id"].n_unique() != blocked.height or blocked["bag_id"].null_count()
                or blocked.join(sealed_bags.select("bag_id"), on="bag_id", how="anti").height):
            raise ValueError("fit exclusions do not address distinct certified Stage 3 bags")
        bags = bags.join(blocked, on="bag_id", how="anti", maintain_order="left")
        candidates = candidates.join(blocked, on="bag_id", how="anti", maintain_order="left")
    members = pl.read_parquet(spectra_path.parent / "members.parquet", columns=["mol_id", "group", "row", "list_row", "e180"])
    filtered, ids, is_val, val_groups = _inner_split(bags, candidates, n_val_groups, seed)
    g, lists = _structures(bags, filtered, members)
    return replace(g, group=ids), lists, is_val, val_groups, len(candidates) - len(filtered)


def load_stage3_splits(root: Path, *, edges_path: Path, n_val_groups: int, seed: int,
                       fit_exclusions: Path | None = None, raw_spectra_store: Path | None = None) -> SplitData:
    binding = stage3_binding(root, edges_path, fit_exclusions=fit_exclusions,
                             raw_spectra_store=raw_spectra_store)
    spectra_path = Path(binding["spectra"])
    if fit_exclusions is not None:
        _checked(fit_exclusions, binding["fit_exclusions"])
    g, lists, is_val, val_groups, removed = _observed(root, spectra_path, n_val_groups, seed, fit_exclusions)
    store, spectra = PackedStore(Path(binding["packed"])), PackedSpectra.load(spectra_path)
    if g.spec.min() < 0 or g.spec.max() >= len(spectra.kept) or not np.asarray(spectra.kept)[g.spec].all():
        raise ValueError("certified Stage 3 acquisitions are outside the packed spectrum rows")
    ct = CostTables(store, spectra, edges_path)
    train, val = replace(g, held=is_val), replace(g, held=~is_val)
    print(f"Stage 3 signed bags: {len(g.group):,} present / {binding['counts']['absent']:,} absent; "
          f"fit {(~is_val).sum():,}, validation {is_val.sum():,}, removed {removed:,} "
          "fit rival rows at validation truth keys", flush=True)
    return SplitData(train, lists, val, lists, store, spectra, ct, odata.store_peak_counts(spectra, raw_spectra_store), val_groups)


def _signed_units(g: Groups, order: np.ndarray) -> odata.UnitStream:
    ns = np.diff(g.spec_off)[order]
    nc = np.diff(g.g_off)[order]
    scans = np.repeat(g.spec_off[order], ns) + within(ns)
    cols = np.repeat(g.g_off[order], nc) + within(nc)
    return odata.UnitStream(group=g.group[order], m_off=np.arange(len(order) + 1), member=order,
                            truth=g.truth_pos[order], deleted=np.zeros(len(order), bool),
                            spec_off=np.r_[0, np.cumsum(ns)], spec=g.spec[scans],
                            c_off=np.r_[0, np.cumsum(nc)], col=cols)


def pack_stage3_batches(g: Groups, lists: odata.Lists, ct: CostTables, *, epoch: int, seed: int, max_units: int,
                        rank_pairs: int, rebalance: bool = False, delete_share: float = 0.0):
    """Fit physical batches without mining, cross-bag candidates, or replacement acquisitions."""
    if delete_share:
        raise ValueError("Stage 3 certified fit units do not delete or inject truths")
    use = ~g.held
    if rebalance:
        shard = (g.group - 2 * epoch) % 5
        use &= ~g.e180 | (shard <= 1)
    order = np.random.default_rng(seed + epoch).permutation(np.flatnonzero(use))
    units = _signed_units(g, order)
    cands = int(units.n.max(initial=2))
    return fit_unit_batches(units, lists, ct, max_units=max_units, rank_pairs=rank_pairs, cands=cands,
                            members=1, require_geometry=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the complete signed Stage 3 fit projection")
    parser.add_argument("--strict-pack", required=True, type=Path)
    parser.add_argument("--n-val-groups", default=256, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    manifest = args.strict_pack / "manifest.json"
    roster = json.loads(manifest.read_text())
    spectra = Path(roster["stores"]["spectra"])
    files = {name: _checked(args.strict_pack / name, roster["outputs"][name])
             for name in ("bags.parquet", "lists_s3.parquet")}
    with usage.Scope() as scope:
        g, lists, val, groups, removed = _observed(args.strict_pack, spectra, args.n_val_groups, args.seed)
        widths = np.diff(lists.g_off)
        scans = np.diff(g.spec_off)
        fit = ~val
        counts = {"present_bags": len(g.group), "absent_bags": roster["stats"]["absent"], "fit_bags": int(fit.sum()),
                  "val_bags": int(val.sum()), "fit_pairs": int((widths[fit] * scans[fit]).sum()),
                  "val_pairs": int((widths[val] * scans[val]).sum()), "fit_rows": int(widths[fit].sum()),
                  "val_rows": int(widths[val].sum()), "removed_inner_veto": removed,
                  "max_cols": int(widths.max()), "val_formulas": groups.tolist(), "seed": args.seed}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, receipt.receipt({"roster": manifest, "members": spectra.parent / "members.parquet", **files},
                  {**counts, "scope": scope.report()}))
    print(json.dumps({k: v for k, v in counts.items() if k != "val_formulas"}), flush=True)


if __name__ == "__main__":
    main()
