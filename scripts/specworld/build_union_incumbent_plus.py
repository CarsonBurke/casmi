"""Build a signed incumbent-plus shelf without seeing the held target or fitting a ranker."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import FLAG_NAMES
from casmi.specworld.data import check_unsealed
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.read_union_incumbent import (
    BASE,
    DRAW,
    FEATURES,
    FLAGS,
    KEY,
    MASK,
    PARENT,
    REPORT,
    ROOT,
    _artifact,
    _literal_rows,
    _read,
)
from scripts.specworld.score_union_physics_v5 import _signed

FORMAT = "casmi-union-incumbent-plus-v1"
REPLAY = Path("incumbent-shelf-replay/replay")
REPLAY_SHA = "2b025d08d4234990b2720c348b3706ceb7cabac37c87999bc3f19682f530e151"
APPEND_SHA = "e193855c2935cac8d8a3250f77a72ba34e7b35ee8feb65e92b7fd3236ff95504"
SCORE_COLUMNS = ("substructure_rank", "substructure_ll", "formula_rank", "formula_logp", "physics_v5", "forward_v4_0")
NATIVE = ("isomer_row", *SCORE_COLUMNS)
PROVENANCE = ("from_incumbent", "from_v7", "from_legacy_formula", "v7_drawing_witness")
CATALOGUE = (*FLAGS, "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas")
ROUTES = ("generated", "guided", "n_routes", "guided_routes")
CONTROLS = {"full", "full_2q", "noprov", "noprov_2q", "nopop", "nopop_2q", "score", "incumbent_score"}
REDACT = CONTROLS | {"is_true", "truth_key", "truth_formula", "pc_sids", "target"}


def _unique(frame: pl.DataFrame, key: tuple[str, ...], purpose: str) -> None:
    if frame.select(key).null_count().row(0) != (0,) * len(key) or frame.select(key).is_duplicated().any():
        raise ValueError(f"{purpose} requires distinct nonnull {key} rows")


def extend_shelf(
    incumbent: pl.DataFrame, native: pl.DataFrame, literal: pl.DataFrame, mask: pl.DataFrame,
) -> tuple[pl.DataFrame, dict]:
    """Retain legal old drawings and project candidate scores only by literal drawing witness.

    Literal is one or more archived drawing witnesses for a native key. Distinct
    old drawings may share a metric key and remain distinct throughout assembly.
    """
    incumbent = incumbent.drop([name for name in incumbent.columns if name in REDACT])
    _unique(incumbent, DRAW, "incumbent shelf")
    _unique(native, KEY, "native slate")
    _unique(mask, KEY, "catalogue exclusion")
    if (incumbent.select("metric_key", "formula").null_count().row(0) != (0, 0)
            or native.select("isomer_row", "formula", "from_legacy_formula").null_count().row(0) != (0, 0, 0)
            or native.filter(pl.col("isomer_row") < 0).height
            or incumbent["ik14"].str.starts_with("~isomer:").any()):
        raise ValueError("shelf lacks an exact metric key, formula, or nonconflicting drawing ID")

    cat_flags = [name for name in FLAGS if name in incumbent.columns]
    forbidden = incumbent.join(mask.select(KEY), on=KEY, how="semi")
    legal_generated = forbidden.filter(
        ~pl.any_horizontal(pl.col(cat_flags).fill_null(False))
        & (pl.col("generated").fill_null(False) | pl.col("guided").fill_null(False)),
    )
    legal = pl.concat((incumbent.join(mask.select(KEY), on=KEY, how="anti"), legal_generated))
    native = native.join(mask.select(KEY), on=KEY, how="anti")

    witness_key = (*DRAW, "metric_key", "isomer_row")
    witness = literal.select(witness_key).unique()
    exact = (legal.select(*DRAW, "metric_key").join(witness, on=(*DRAW, "metric_key"), how="inner")
             .join(native.select(*KEY, *NATIVE), on=(*KEY, "isomer_row"), how="inner"))
    _unique(exact, DRAW, "literal native score projection")
    roles = native.select(*KEY, "from_legacy_formula", from_v7=pl.lit(True))
    old = (legal.join(exact.select(*DRAW, *NATIVE), on=DRAW, how="left", validate="1:1")
           .join(roles, on=KEY, how="left", validate="m:1")
           .with_columns(from_incumbent=pl.lit(True), from_v7=pl.col("from_v7").fill_null(False),
                         v7_drawing_witness=pl.col("isomer_row").is_not_null()))
    catalogue = [name for name in CATALOGUE if name in native.columns]
    appended = (native.join(legal.select(KEY).unique(), on=KEY, how="anti")
                .select(*KEY, "formula", *NATIVE, "from_legacy_formula", *catalogue)
                .with_columns(ik14=pl.concat_str(pl.lit("~isomer:"), "isomer_row"),
                              in_k128=pl.lit(0, dtype=incumbent.schema["in_k128"]),
                              from_incumbent=pl.lit(False), from_v7=pl.lit(True), v7_drawing_witness=pl.lit(True)))
    rows = (pl.concat((old, appended), how="diagonal")
            .with_columns(drawing_id=pl.col("ik14"), key=pl.col("metric_key"),
                          from_legacy_formula=pl.col("from_legacy_formula").fill_null(False))
            .sort(DRAW))
    _unique(rows, DRAW, "extended drawing shelf")
    counts = {
        "incumbent_rows": len(incumbent), "legal_incumbent_rows": len(legal),
        "catalogue_masked_incumbent_rows": len(forbidden) - len(legal_generated),
        "retained_c3_generated_rows": len(legal_generated),
        "native_rows": len(native), "literal_incumbent_rows": len(exact), "appended_rows": len(appended),
        "output_rows": len(rows), "metric_keys": rows.select(KEY).unique().height,
        "coverage": {},
    }
    for name, group in (("incumbent", rows.filter("from_incumbent")), ("appended", rows.filter(~pl.col("from_incumbent")))):
        sources = [col for col in (*CATALOGUE, *ROUTES[:2], *PROVENANCE) if col in rows.columns]
        numeric = [col for col, dtype in rows.schema.items() if dtype.is_numeric() and col not in ("qid", "isomer_row")]
        sizes = group.select(
            *(pl.col(col).is_finite().sum().alias(col) for col in numeric),
            *(pl.col(col).fill_null(False).sum().alias(col) for col in sources),
            in_k128_rows=pl.col("in_k128").gt(0).sum(),
        ).row(0, named=True)
        counts["coverage"][name] = {"rows": len(group), "finite_or_true": sizes}
    return rows, counts


def _catalogue_annotations(data: Path, native: pl.DataFrame, inputs: Inputs) -> pl.DataFrame:
    root = data / "e2s/isomers"
    meta = _read(inputs, root / "meta.json")
    flags = np.load(inputs.bind(root / "flags.npy"), mmap_mode="r", allow_pickle=False)
    draws = native["isomer_row"].to_numpy()
    if flags.shape != (meta["rows"],) or draws.min() < 0 or draws.max() >= len(flags):
        raise ValueError("native slate does not address the registered catalogue annotation store")
    return native.with_columns(pl.Series(name, (flags[draws] & FLAG_NAMES[name]) != 0) for name in FLAGS[:3])


def _native_w1(data: Path, inputs: Inputs) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    root = data / ROOT / FEATURES
    manifest = _read(inputs, root / "manifest.json", APPEND_SHA)
    if (manifest["panel"], manifest["owners"], manifest["rows"]) != ("w1", 1713, 244542):
        raise ValueError("expected the registered W1 extended V7 offer tape")
    owners = pl.read_parquet(_artifact(inputs, root, manifest, "queries.parquet")).cast({"qid": pl.UInt32})
    native = pl.read_parquet(_artifact(inputs, root, manifest, "features.parquet")).cast({"qid": pl.UInt32})
    menus = []
    for name in ("top3-features", "legacy-delta-features"):
        lane = root.parent / name
        file = lane / "manifest.json"
        part = _read(inputs, file, manifest["inputs"][str(file.resolve())])
        slate_file = _signed(lane, part["slate"])
        slate = _read(inputs, slate_file)
        menu = pl.read_parquet(_artifact(inputs, slate_file.parent, slate, "slate.parquet"),
                               columns=[*KEY, "isomer_row", "formula"])
        menus.append(menu.cast({"qid": pl.UInt32}).with_columns(from_legacy_formula=pl.lit(name != "top3-features")))
    unique = (*KEY, "isomer_row", "from_legacy_formula")
    native = native.join(pl.concat(menus), on=unique, validate="1:1")
    if (len(native) != manifest["rows"] or len(owners) != manifest["owners"]
            or native.join(owners, on="qid", how="anti").height):
        raise ValueError("the native offer tape differs from its exact formula and drawing witnesses")
    return native, owners, manifest


def _incumbent_w1(data: Path, owners: pl.DataFrame, inputs: Inputs):
    from scripts.stage2_v5.panels import (
        CURATED_FLAGS,
        DEFAULT_FWD_DIR,
        DEFAULT_TC_DIR,
        DEFAULT_WRITER_V5_DIR,
        load_panels,
    )

    directory = data / ROOT / REPLAY
    replay = _read(inputs, directory / "manifest.json", REPLAY_SHA)
    if (replay["archive_parity"]["shelf_rows"] != 853685
            or replay["archive_parity"]["max_absolute_rr_delta"] != 0
            or replay["append_manifest"]["sha256"] != APPEND_SHA):
        raise ValueError("expected the exact archived incumbent replay and matching augmentation tape")
    baseline = pl.read_parquet(_artifact(inputs, directory, replay, "incumbent-scores.parquet"),
                               columns=[*DRAW, "metric_key", "formula", "score"])
    report_file = data / REPORT
    report = _read(inputs, report_file, replay["inputs"][str(report_file.resolve())])
    e2e = data / "tmp/e2e_v10_2_20261127/eval"
    source = report["provenance"]["w1-disjoint"]
    for path in (e2e / "w1.parquet", e2e / "w1-norag.parquet", Path(source["fwd"]), Path(source["tc"]),
                 Path(source["writer_v5"]), data / BASE, data / PARENT):
        resolved = check_unsealed(path)
        inputs.bind(resolved, replay["inputs"][str(resolved)])
    inputs.bind(check_unsealed(data / CURATED_FLAGS))
    w1 = load_panels(data, e2e_dir=e2e,
                     fwd_dir=data / DEFAULT_FWD_DIR, tc_dir=data / DEFAULT_TC_DIR,
                     writer_v5_dir=data / DEFAULT_WRITER_V5_DIR, include_w1_strict=False)["w1-disjoint"]
    if (w1.provenance != source
            or not w1.queries.select("qid").sort("qid").equals(owners.sort("qid"))
            or len(w1.shelf) != len(baseline) or len(baseline) != 853685):
        raise ValueError("incumbent raw feature scope differs from the archived Stage2-v5.3 replay")
    shelf = w1.shelf.sort(DRAW)
    if not shelf.select(*DRAW, metric_key=pl.col("key"), formula=pl.col("formula")).equals(
        baseline.select(*DRAW, "metric_key", "formula")
    ):
        raise ValueError("incumbent raw feature row order or exact-key identity changed")
    source = (pl.scan_parquet(data / BASE).select(*DRAW, "guided", "guided_routes")
              .join(shelf.select(DRAW).lazy(), on=DRAW, how="semi").collect(engine="streaming"))
    if len(source) != len(shelf):
        raise ValueError("incumbent raw edit witnesses differ from its drawing shelf")
    shelf = shelf.rename({"key": "metric_key"}).join(source, on=DRAW, validate="1:1")
    return shelf, w1.queries.select("qid", *ACQ_CONTEXT_COLS), baseline.select(*DRAW, "score"), replay


def build_w1(data: Path, out: Path, device_rebind: Path | None = None) -> dict:
    data, out = map(check_unsealed, (data, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    if device_rebind is not None:
        os.environ[receipt.IDENTITY_REBIND] = str(inputs.bind(check_unsealed(device_rebind)))
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        native, owners, _ = _native_w1(data, inputs)
        native = _catalogue_annotations(data, native, inputs)
        old, queries, baseline, replay = _incumbent_w1(data, owners, inputs)
        mask = pl.read_parquet(inputs.bind(data / ROOT / "w1-archive-union/c3-mask.parquet", MASK)).cast({"qid": pl.UInt32})
        if mask.join(owners, on="qid", how="anti").height or native.join(mask, on=KEY, how="semi").height:
            raise ValueError("native offer tape or C3 policy changed after its signed W1 read")
        literal = _literal_rows(data, native.join(old.select(KEY).unique(), on=KEY, how="semi"), inputs)
        extended, counts = extend_shelf(old, native, literal, mask)
        extended.write_parquet(stage / "features.parquet")
        queries.sort("qid").write_parquet(stage / "queries.parquet")
        baseline.write_parquet(stage / "incumbent-control.parquet")
        result = {
            "format": FORMAT, "panel": "w1", "owners": len(owners), "counts": counts,
            "incumbent_feature_count": replay["archive_parity"]["feature_count"],
            "incumbent_raw_columns": [col for col in old.columns if col not in REDACT],
            "native_columns": list(NATIVE), "provenance_columns": list(PROVENANCE), "inputs": inputs.digests,
            "outputs": {path.name: receipt.file_digest(path) for path in sorted(stage.iterdir())},
        }
        result["usage"] = scope.report()
        receipt.write(stage / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device-rebind", type=Path)
    print(json.dumps(build_w1(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
