"""Open ranker-union's sealed SpecReader roster for Arm A without building proposals."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.specworld.data import check_unsealed

FORMAT = "casmi-specreader-v4-hard-negatives-v1"
POOLS = {"catalogue": 1, "writer": 2, "edits": 4}
ROOT = Path("tmp/ranker_union_20261128")
V4 = Path("tmp/omni_np_v4_20261125/corpus")


@dataclass(frozen=True)
class FoldRoster:
    owners: pl.DataFrame
    negatives: pl.DataFrame
    owner_offsets: np.ndarray
    binding: dict


def check_offsets(owners, negatives):
    """Verify that each signed owner range addresses exactly its deduplicated slate."""
    counts = owners["negative_count"].to_numpy().astype(np.int64)
    offsets = np.r_[0, counts.cumsum()]
    actual = owners["negative_offset"].to_numpy()
    if (offsets[-1] != len(negatives) or not np.array_equal(actual, offsets[:-1])
            or not np.array_equal(np.repeat(owners["qid"].to_numpy(), counts), negatives["qid"].to_numpy())):
        raise ValueError("negative offsets do not describe exact owner ranges")
    if (negatives.select("qid", "metric_key").is_duplicated().any()
            or not negatives.select("qid", "metric_key").equals(negatives.select("qid", "metric_key").sort("qid", "metric_key"))):
        raise ValueError("negative keys must be deduplicated and in canonical order per owner")
    flags = negatives["source_flags"].to_numpy()
    if not np.all((flags > 0) & (flags <= 7)):
        raise ValueError("negative row has an unrecognized or empty proposal source")
    return offsets


def open_fold(data: Path, folder: Path, fold: int, *, development: bool = False) -> FoldRoster:
    """Check the published producer receipts, every physical owner and the forbidden exact keys."""
    if fold not in range(4) or (development and fold != 0):
        raise ValueError("development input is restricted to V4 fold 0")
    stamp = check_unsealed(folder / "manifest.json")
    info = json.loads(stamp.read_text())
    if info.get("format") != FORMAT or info.get("fold") != fold or info.get("source_flags") != POOLS:
        raise ValueError("unrecognized shared SpecReader fold")
    sources = set(info["sources"])
    if not sources or not sources <= POOLS.keys() or (not development and sources != POOLS.keys()):
        raise ValueError("the real fit requires all three admitted sources in each fold")
    signed = info["inputs"]

    def input_file(path):
        path = check_unsealed(path)
        return require_digest(path, signed[str(path)])

    route_path = input_file(data / ROOT / "family-routes/manifest.json")
    route = json.loads(route_path.read_text())
    if any(route["overlap"].values()) or any(route["inherited_v4_overlap"].values()):
        raise ValueError("the roster must use the family- and copy-closed V4 routes")
    role_ref = require_digest(input_file(route_path.with_name("keys.parquet")), route["outputs"]["keys.parquet"])
    roles = pl.read_parquet(role_ref, columns=["qid", "metric_key", "fold"]).filter(pl.col("fold") == fold).sort("qid")

    fit_path = input_file(data / V4 / "manifest.json")
    fit = json.loads(fit_path.read_text())
    physical = require_digest(input_file(fit_path.with_name("members.parquet")), fit["outputs"]["members.parquet"])
    truth = pl.read_parquet(physical, columns=["mol_id", "formula"]).rename({"mol_id": "qid"})
    expected = roles.join(truth, on="qid", how="left", validate="1:1", maintain_order="left")
    veto_path = require_digest(input_file(fit_path.with_name("blocked-keys.parquet")), fit["outputs"]["blocked-keys.parquet"])
    blocked = pl.read_parquet(veto_path, columns=["metric_key"])

    def output_file(name):
        return pl.read_parquet(require_digest(check_unsealed(folder / name), info["outputs"][name]))

    owners = output_file("owners.parquet")
    negatives = output_file("negatives.parquet")
    if (len(owners) != info["owners"] or len(negatives) != info["negatives"]
            or expected["formula"].null_count()
            or not owners.select("qid", metric_key="truth_key", fold="fold", formula="formula").equals(expected)):
        raise ValueError("shared negatives do not cover exactly their signed V4 fold")
    offsets = check_offsets(owners, negatives)
    expected_key = np.repeat(owners["truth_key"].to_numpy(), np.diff(offsets))
    expected_formula = np.repeat(owners["formula"].to_numpy(), np.diff(offsets))
    if (negatives["metric_key"].str.len_bytes().fill_null(0).ne(14).any()
            or negatives["smiles"].str.len_bytes().fill_null(0).eq(0).any()
            or np.any(negatives["metric_key"].to_numpy() == expected_key)
            or not np.array_equal(negatives["formula"].to_numpy(), expected_formula)
            or negatives.join(blocked, on="metric_key", how="semi").height):
        raise ValueError("shared negatives contain escaped formula, target or embargo identities")
    flags = negatives["source_flags"].to_numpy()
    for pool, bit in POOLS.items():
        where = (flags & bit) != 0
        observed = {"rows": int(where.sum()), "owners": negatives.filter(where)["qid"].n_unique()}
        if observed != info["sources"].get(pool, {"rows": 0, "owners": 0}):
            raise ValueError("producer source counts differ from admitted slate bits")
    return FoldRoster(owners, negatives, offsets, {
        "manifest": receipt.file_digest(stamp), "route": receipt.file_digest(route_path),
        "v4": receipt.file_digest(fit_path),
    })


NEAR_FIRST = Path("tmp/specreader_analog_20261128/near-first/candidate-stage")
NEAR_FIRST_FORMAT_KEYS = ("folds", "outputs", "native")


def near_first_validation(data: Path, stage: Path = NEAR_FIRST) -> pl.DataFrame:
    """Arm B's validation family anchors, closed under the signed family/copy components (Arm C's 6,154)."""
    info = json.loads(check_unsealed(data / stage / "manifest.json").read_text())
    anchors = pl.read_parquet(require_digest(check_unsealed(data / stage / "validation-owners.parquet"),
                                             info["outputs"]["validation-owners.parquet"]), columns=["qid"])
    route_path = check_unsealed(data / ROOT / "family-routes/manifest.json")
    route = json.loads(route_path.read_text())
    keys = pl.read_parquet(require_digest(check_unsealed(route_path.with_name("keys.parquet")),
                                          route["outputs"]["keys.parquet"]), columns=["qid", "component_key", "fold"])
    components = keys.join(anchors, on="qid", how="semi")["component_key"].unique()
    if len(anchors) != 4509 or keys.join(anchors, on="qid", how="semi").height != len(anchors):
        raise ValueError("near-first validation anchors left the signed V4 owners")
    return keys.filter(pl.col("component_key").is_in(components.implode())).select("qid", "fold").sort("qid")


def open_near_first(data: Path, fold: int, depth: int, validation_depth: int,
                    stage: Path = NEAR_FIRST) -> tuple[pl.DataFrame, dict]:
    """Arm B's near-first same-formula rivals as imported by Arm C, nearest `depth` per owner.

    Validation owners keep `validation_depth` so the bank also holds the nearest-63 proxy cell. `position` is the
    row in the sealed stage file and `rank` the near-first order (WL radius-2 Jaccard to the truth, descending)."""
    stamp = check_unsealed(data / stage / "manifest.json")
    info = json.loads(stamp.read_text())
    name = f"fold-{fold}.parquet"
    path = require_digest(check_unsealed(data / stage / name), info["outputs"][name])
    rows = pl.read_parquet(path).with_row_index("position").with_columns(pl.col("position").cast(pl.Int64))
    held = near_first_validation(data, stage).filter(pl.col("fold") == fold)["qid"]
    limit = pl.when(pl.col("qid").is_in(held.implode())).then(validation_depth).otherwise(depth)
    chosen = rows.filter(pl.col("rank") < limit).sort("qid", "metric_key")
    if chosen.select("qid", "metric_key").is_duplicated().any() or not chosen["source_flags"].is_between(1, 7).all():
        raise ValueError("near-first rivals must be key-deduplicated with recognized sources")
    return chosen, {"stage": receipt.file_digest(stamp), "file": info["outputs"][name], "depth": depth,
                    "validation_depth": validation_depth, "validation_owners": len(held)}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--fold", type=int, choices=range(4), required=True)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    roster = open_fold(args.data, args.folder, args.fold, development=args.development)
    print(json.dumps({"owners": len(roster.owners), "negatives": len(roster.negatives), **roster.binding}))


if __name__ == "__main__":
    main()
