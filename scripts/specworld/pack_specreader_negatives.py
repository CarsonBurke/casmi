"""Seal the shared training-only SpecReader negatives on the signed V4 owner routes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import IsomerStore
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.substructure_fold_roles import family_routes

SOURCES = {
    "catalogue": ("negatives.parquet", 1, "source_rank", "catalogue_rank", pl.UInt16),
    "writer": ("offers.parquet", 2, "source_rank", "writer_rank", pl.UInt16),
    "edits": ("negatives.parquet", 4, "edit_moves", "edit_moves", pl.UInt8),
}
SOURCE_FORMATS = {
    "catalogue": "casmi-specreader-v7-negatives-v1",
    "writer": "casmi-specreader-v4-writer-negatives-v1",
    "edits": "casmi.specworld.specreader-edit-negatives.v1",
}
KEY = ["qid", "metric_key"]
FORMAT = "casmi-specreader-v4-hard-negatives-v1"
ROUTES = Path("tmp/ranker_union_20261128/family-routes")
V4 = Path("tmp/omni_np_v4_20261125/corpus")
STORE = Path("e2s/isomers")


def admission(data: Path, inputs: Inputs) -> tuple[pl.DataFrame, pl.DataFrame]:
    routes, owners = family_routes(data / ROUTES, inputs)
    v4 = json.loads(inputs.bind(data / V4 / "manifest.json").read_text())
    members = pl.read_parquet(
        inputs.bind(data / V4 / "members.parquet", v4["outputs"]["members.parquet"]),
        columns=["mol_id", "formula"],
    )
    blocked = pl.read_parquet(inputs.bind(
        data / V4 / "blocked-keys.parquet", v4["outputs"]["blocked-keys.parquet"],
    ))
    owners = owners.join(members.rename({"mol_id": "qid"}), on="qid", how="left", validate="1:1")
    if (owners["formula"].null_count() or len(owners) != routes["counts"]["owners"]
            or owners.join(blocked, on="metric_key", how="semi").height):
        raise ValueError("the signed V4 owner and blocked-key rosters disagree")
    return owners, blocked


def _source(path: Path, name: str, inputs: Inputs, data: Path, fold: int, owners: int) -> pl.DataFrame:
    filename, bit, rank, label, dtype = SOURCES[name]
    manifest = json.loads(inputs.bind(path / "manifest.json").read_text())
    owner_count = manifest["counts"]["owners"] if name == "writer" else manifest["owners"]
    if (manifest["format"] != SOURCE_FORMATS[name] or manifest["fold"] != fold
            or owner_count != owners or (name == "catalogue" and manifest["complete"] is not True)
            or (name == "writer" and manifest["profile_size"] != 0)):
        raise ValueError(f"{name} receipt does not cover the full signed fold")
    for bound in (data / ROUTES / "manifest.json", data / V4 / "manifest.json",
                  data / V4 / "blocked-keys.parquet"):
        actual = str(bound.resolve())
        inputs.bind(bound, manifest["inputs"][actual])
    if name == "edits":
        drawing_index = (data / "e2s/kgroups/smiles.parquet").resolve()
        inputs.bind(drawing_index, manifest["inputs"][str(drawing_index)])
    source = pl.read_parquet(inputs.bind(path / filename, manifest["outputs"][filename]))
    if name == "catalogue":
        store_path = data / STORE
        metadata = (store_path / "meta.json").resolve()
        inputs.bind(metadata, manifest["inputs"][str(metadata)])
        store = IsomerStore(store_path, unmasked=True)
        drawings = source.select("isomer_row").unique().sort("isomer_row")
        rows = drawings["isomer_row"].to_numpy()
        if len(rows) and (rows[0] < 0 or rows[-1] >= len(store)):
            raise ValueError("catalogue nomination addresses an unknown drawing")
        source = source.join(
            drawings.with_columns(smiles=pl.Series(store.smiles(rows), dtype=pl.String)),
            on="isomer_row", how="left", validate="m:1",
        )
    return source.select(
        pl.col("qid").cast(pl.Int64), "metric_key", "smiles", "formula",
        pl.col(rank).cast(dtype).alias(label), pl.lit(bit, dtype=pl.UInt8).alias("source_flags"),
        *([
            pl.col("isomer_row").cast(pl.Int64),
            pl.col("catalogue_rank").cast(pl.UInt32).alias("catalogue_physical_rank"),
        ] if name == "catalogue" else []),
    )


def assemble(owners: pl.DataFrame, blocked: pl.DataFrame, sources: dict[str, pl.DataFrame]):
    if not sources or not sources.keys() <= SOURCES.keys():
        raise ValueError("expected at least one recognized source")
    frames = []
    coverage = {}
    truth = owners.select("qid", truth_key="metric_key", owner_formula="formula")
    for name in SOURCES:
        if name not in sources:
            continue
        rows = sources[name]
        if any(rows.null_count().row(0)) or rows.select(KEY).is_duplicated().any():
            raise ValueError(f"{name} has null or duplicate candidate rows")
        if rows.join(blocked, on="metric_key", how="semi").height:
            raise ValueError(f"{name} contains a V4 blocked exact key")
        checked = rows.join(truth, on="qid", how="left", validate="m:1")
        if checked.filter(
            pl.col("truth_key").is_null() | (pl.col("truth_key") == pl.col("metric_key"))
            | (pl.col("owner_formula") != pl.col("formula"))
            | (pl.col("metric_key").str.len_bytes() != 14) | (pl.col("smiles") == ""),
        ).height:
            raise ValueError(f"{name} changed the negative identity, owner or formula")
        coverage[name] = {"rows": len(rows), "owners": rows["qid"].n_unique()}
        frames.append(rows)

    combined = pl.concat(frames, how="diagonal")
    for _, _, _, label, dtype in SOURCES.values():
        if label not in combined.columns:
            combined = combined.with_columns(pl.lit(None, dtype=dtype).alias(label))
    for name, dtype in (("isomer_row", pl.Int64), ("catalogue_physical_rank", pl.UInt32)):
        if name not in combined.columns:
            combined = combined.with_columns(pl.lit(None, dtype=dtype).alias(name))
    packed = combined.group_by(KEY).agg(
        pl.col("formula").first(),
        pl.col("smiles").sort_by("source_flags").first(),
        pl.col("source_flags").sum().cast(pl.UInt8),
        pl.col("catalogue_rank").min(),
        pl.col("isomer_row").min(),
        pl.col("catalogue_physical_rank").min(),
        pl.col("writer_rank").min(),
        pl.col("edit_moves").min(),
    ).sort(KEY)
    counts = packed.group_by("qid", maintain_order=True).len(name="negative_count")
    offsets = (
        owners.rename({"metric_key": "truth_key"}).sort("qid")
        .join(counts, on="qid", how="left", validate="1:1", maintain_order="left")
        .with_columns(pl.col("negative_count").fill_null(0))
        .with_columns(negative_offset=pl.col("negative_count").cast(pl.UInt64).cum_sum()
                      - pl.col("negative_count"))
    )
    return packed, offsets, coverage


def build(data, fold, catalogue, writer, edits, out):
    start = perf_counter()
    data, out = map(check_unsealed, (data, out))
    selected = {name: check_unsealed(path) for name, path in (
        ("catalogue", catalogue), ("writer", writer), ("edits", edits),
    ) if path is not None}
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as accounting, TemporaryDirectory(dir=out.parent, prefix=".pack-") as tmp:
        stage = Path(tmp)
        inputs = Inputs()
        owners, blocked = admission(data, inputs)
        owners = owners.filter(pl.col("fold") == fold)
        sources = {name: _source(path, name, inputs, data, fold, len(owners)) for name, path in selected.items()}
        packed, offsets, counts = assemble(owners, blocked, sources)
        tables = {"negatives.parquet": packed, "owners.parquet": offsets}
        outputs = {}
        for filename, frame in tables.items():
            path = stage / filename
            frame.write_parquet(path)
            outputs[filename] = receipt.file_digest(path)
        report = {
            "format": FORMAT, "fold": fold, "sources": counts,
            "owners": len(owners), "negatives": len(packed),
            "owners_without_negatives": offsets["negative_count"].eq(0).sum(),
            "source_flags": {name: p[1] for name, p in SOURCES.items()},
            "drawing_precedence": list(SOURCES),
            "inputs": inputs.digests, "outputs": outputs,
            "wall_s": perf_counter() - start, "usage": accounting.report(),
        }
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    return report


def seal(data, out):
    """Publish a single partitioned-table index over the four independently sealed folds."""
    data, out = map(check_unsealed, (data, out))
    inputs = Inputs()
    owners, _ = admission(data, inputs)
    parts = []
    for fold in range(4):
        path = out / f"fold-{fold}"
        manifest_path = inputs.bind(path / "manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if (manifest["format"] != FORMAT or manifest["fold"] != fold
                or set(manifest["sources"]) != set(SOURCES)):
            raise ValueError(f"fold {fold} does not seal all three sources")
        for name, digest in manifest["outputs"].items():
            inputs.bind(path / name, digest)
        actual = pl.read_parquet(path / "owners.parquet", columns=["qid", "truth_key", "fold"])
        expected = owners.filter(pl.col("fold") == fold).select(
            "qid", truth_key="metric_key", fold="fold",
        ).sort("qid")
        if not actual.equals(expected) or manifest["owners"] != len(expected):
            raise ValueError(f"fold {fold} does not address every signed owner exactly once")
        parts.append({
            "fold": fold, "path": path.name, "manifest": inputs.digests[str(manifest_path)],
            "owners": len(actual), "negatives": manifest["negatives"], "sources": manifest["sources"],
        })
    coverage = {
        name: {
            field: sum(part["sources"][name][field] for part in parts)
            for field in ("rows", "owners")
        }
        for name in SOURCES
    }
    report = {
        "format": FORMAT, "parts": parts, "owners": len(owners),
        "negatives": sum(part["negatives"] for part in parts),
        "sources": coverage, "source_flags": {name: entry[1] for name, entry in SOURCES.items()},
        "drawing_precedence": list(SOURCES), "inputs": inputs.digests,
    }
    receipt.write(out / "manifest.json", report)
    return report

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--fold", type=int, choices=range(4))
    ap.add_argument("--out", type=Path, required=True)
    for name in SOURCES:
        ap.add_argument(f"--{name}", type=Path)
    ap.add_argument("--seal", action="store_true", help="index four complete folds under --out")
    opts = ap.parse_args()
    if opts.seal:
        if opts.fold is not None or any(getattr(opts, name) is not None for name in SOURCES):
            ap.error("--seal accepts only --data and --out")
        result = seal(opts.data, opts.out)
    else:
        if opts.fold is None or not any(getattr(opts, name) is not None for name in SOURCES):
            ap.error("building a fold requires --fold and at least one source")
        args = vars(opts)
        args.pop("seal")
        result = build(**args)
    fields = ("fold", "owners", "negatives", "sources", "wall_s")
    print(json.dumps({k: result[k] for k in fields if k in result}), flush=True)


if __name__ == "__main__":
    main()
