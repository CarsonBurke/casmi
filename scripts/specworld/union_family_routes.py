"""Close the signed V4 copy components under corpus Murcko scaffold families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.data.mirrors import groups

FORMAT = "casmi.specworld.union-v4-family-routes.v1"
OUT = Path("tmp/ranker_union_20261128/family-routes")
FOLDS = 4
# This is a pinned artifact format. Reading it needs no Engine A fit or chemistry imports.
COPY_FORMAT = "casmi.omni.engine-a.query-folds.v1"
COPY_ROUTES = Path("tmp/omni_engine_a_20261125/folds")
SCAFFOLDS = Path("tmp/aligned_20261116/agents/novel-eval/corpus_murcko.parquet")
COPY_RECEIPT_SHA256 = "a8ed22c7518283ff3952fb654d6dd9b62d1a23d902abbc6b82be4eb217da9f80"
SCAFFOLD_SHA256 = "8026c25cd8a1abf0779109b38fd71958f909839813bc1b74233c179b672a453b"


def assign(scans: pl.DataFrame, keys: pl.DataFrame, scaffolds: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Assign whole copy/scaffold components, balancing their physical scan counts."""
    owners = scans.group_by("mol_id", "metric_key").len(name="scans")
    roles = (
        keys.select("metric_key", group="component_key")
        .join(owners, on="metric_key", how="inner", validate="1:1")
        .join(scaffolds, on="mol_id", how="left", validate="1:1")
        .sort("metric_key")
        .with_row_index("node")
    )
    if (roles.is_empty() or len(roles) != len(keys) or len(roles) != len(owners)
            or any(roles.null_count().row(0))):
        raise ValueError("the signed owner/key roster and scaffold archive disagree")

    key = roles["metric_key"].to_numpy()
    copy_key = roles["group"].to_numpy()
    copy_parent = np.searchsorted(key, copy_key)
    if np.any(copy_parent == len(key)) or not np.array_equal(key[copy_parent], copy_key):
        raise ValueError("an Engine A copy component representative is absent")
    scaffold_edges = (
        roles.filter(pl.col("scaffold") != "")
        .select("node", first=pl.col("node").min().over("scaffold"))
        .filter(pl.col("node") != pl.col("first"))
    )
    node = roles["node"].to_numpy()
    copied = node != copy_parent
    components = groups(
        len(roles),
        np.concatenate((node[copied], scaffold_edges["node"].to_numpy())),
        np.concatenate((copy_parent[copied], scaffold_edges["first"].to_numpy())),
    )
    roots, owners_per_component = np.unique(components, return_counts=True)
    scans_per_component = np.zeros(len(roles), dtype=np.int64)
    np.add.at(scans_per_component, components, roles["scans"].to_numpy())
    component_order = np.argsort(-scans_per_component[roots], kind="stable")
    root_fold = np.zeros(len(roles), dtype=np.uint8)
    fold_load = np.zeros(FOLDS, dtype=np.int64)
    for root in roots[component_order]:
        fold = int(fold_load.argmin())
        root_fold[root] = fold
        fold_load[fold] += scans_per_component[root]
    if not fold_load.all():
        raise ValueError("too few independent components for the four V4 folds")

    roster = roles.select(
        "metric_key", pl.col("mol_id").alias("qid"), "group",
        family=pl.when(pl.col("scaffold") != "")
        .then(pl.concat_str(pl.lit("murcko:"), "scaffold"))
        .otherwise(pl.concat_str(pl.lit("acyclic:"), "metric_key")),
        component_key=pl.Series(key[components], dtype=pl.String),
        fold=pl.Series(root_fold[components]),
    )
    routed = (
        scans.drop("fold")
        .join(roster.select("metric_key", pl.col("qid").alias("mol_id"), "fold"),
              on=["mol_id", "metric_key"], validate="m:1", maintain_order="left")
    )
    split_groups = roster.group_by("group").agg(pl.col("fold").n_unique()).filter(pl.col("fold") != 1).height
    split_families = roster.group_by("family").agg(pl.col("fold").n_unique()).filter(pl.col("fold") != 1).height
    shared_roots = routed.select("copy_root", "fold").filter(pl.col("copy_root").is_duplicated())
    split_roots = shared_roots.group_by("copy_root").agg(pl.col("fold").n_unique()).filter(pl.col("fold") != 1).height
    overlap = {"group_fold_splits": split_groups, "family_fold_splits": split_families, "copy_root_fold_splits": split_roots}
    if len(routed) != len(scans) or any(overlap.values()):
        raise ValueError("physical scan parity or family/copy fold closure failed")

    owner_load = np.bincount(root_fold[components], minlength=FOLDS)
    component_load = np.bincount(root_fold[roots], minlength=FOLDS)
    return routed, roster, {
        "counts": {
            "scans": len(routed), "owners": len(roster), "metric_keys": len(roster),
            "acyclic_owners": roles["scaffold"].eq("").sum(),
            "families": roster["family"].n_unique(), "copy_components": roster["group"].n_unique(),
            "components": len(roots),
        },
        "folds": [
            {"fold": fold, "scans": int(fold_load[fold]), "owners": int(owner_load[fold]),
             "components": int(component_load[fold])}
            for fold in range(FOLDS)
        ],
        "largest_component_owners": int(owners_per_component.max()),
        "largest_component_scans": int(scans_per_component.max()),
        "overlap": overlap,
    }


def build(data: Path, stage: Path) -> dict:
    copy_dir = data / COPY_ROUTES
    copy_manifest = copy_dir / "manifest.json"
    archive = data / SCAFFOLDS
    bindings = {"copy_manifest": receipt.file_digest(copy_manifest), "scaffolds": receipt.file_digest(archive)}
    if bindings["copy_manifest"]["sha256"] != COPY_RECEIPT_SHA256 or bindings["scaffolds"]["sha256"] != SCAFFOLD_SHA256:
        raise ValueError("the pinned Engine A receipt or Murcko archive changed")
    copy = json.loads(copy_manifest.read_text())
    if copy["format"] != COPY_FORMAT or any(copy["overlap"].values()) or any(copy["inherited_v4_overlap"].values()):
        raise ValueError("the Engine A receipt does not qualify as a copy-closed V4 source")
    for name in ("routes.parquet", "keys.parquet"):
        bindings[name] = receipt.file_digest(copy_dir / name)
        if bindings[name] != copy["outputs"][name]:
            raise ValueError(f"the signed Engine A input {name} changed")

    scans = pl.read_parquet(copy_dir / "routes.parquet")
    keys = pl.read_parquet(copy_dir / "keys.parquet")
    scaffolds = pl.read_parquet(archive, columns=["mol_id", "scaffold"])
    routed, roster, report = assign(scans, keys, scaffolds)
    for name in ("scans", "owners", "metric_keys"):
        if report["counts"][name] != copy["counts"][name]:
            raise ValueError(f"the routed V4 {name} count changed")
    routed.write_parquet(stage / "routes.parquet")
    roster.write_parquet(stage / "keys.parquet")
    return report | {
        "format": FORMAT,
        "scope": "V4 recipient folds; each producer still needs a separately signed exposure receipt",
        "family": "canonical stereo-free Murcko scaffold of the corpus representative; each acyclic key starts alone",
        "assignment": "descending physical scan count, lexicographic component and lowest fold ordinal break ties",
        "qid": "signed V4 corpus mol_id",
        "inputs": bindings,
        "inherited_v4_overlap": copy["inherited_v4_overlap"],
        "source": receipt.source_digests(),
        "outputs": {name: receipt.file_digest(stage / name) for name in ("routes.parquet", "keys.parquet")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.data / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp)
        with usage.Scope() as scope:
            report = build(args.data, stage)
        receipt.write(stage / "manifest.json", report | {"usage": scope.report()})
        stage.rename(out)
    print(json.dumps({name: report[name] for name in ("counts", "folds", "overlap")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
