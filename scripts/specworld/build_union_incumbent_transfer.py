"""Build exact right-transfer shelves for the frozen W1 incumbent-plus model."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import IsomerStore
from casmi.specworld.data import check_unsealed
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.build_union_incumbent_plus import _catalogue_annotations, _unique, extend_shelf
from scripts.specworld.read_union_incumbent import DRAW, KEY, REPORT, ROOT, _artifact, _read
from scripts.specworld.score_union_physics_v5 import _physical_stamps, _signed
from scripts.specworld.union_native_stock import STOCK_RELEASES

FORMAT = "casmi-union-incumbent-transfer-v1"
REPORT_SHA = "a4c7fc6551a4782f6f42add9c56766f306c0c2d7be38dcdf44556512b4782f56"
TRUTH_SHA = "046cb8f1a9b1ffef5648c392834c52a365bbe627b1dd85241b69eabec80c99cc"
NP500_E2E_SHA = "180bb232129362a48ef7f6282d234e9b76f8fd81abc77e6288317b0964c0f3a5"
DRAW_PHYSICAL = ("bag_id", *DRAW, "row")
PHYSICAL = ("qid", "bag_id", "spectra")


@dataclass(frozen=True)
class Lane:
    panel: str
    blind_panel: str
    owners: int
    incumbent_rows: int
    native_rows: int
    features: str
    seal: str
    incumbent_formula_scope: str
    v7_formula_scope: str


LANES = {
    "h1": Lane(
        "h1-k128", "h1-k128", 154, 19703, 17983, "legacy-append-features",
        "0049307ab4923cee002dbd364b1e93cf7dda531f1a4ad31f569d89a52a435141",
        "archived_h1_k128", "blind_formula_picker_top3_plus_legacy_first",
    ),
    "np500": Lane(
        "np500-table", "np500-k128", 500, 24787, 49763, "top3-features",
        "25eb578dfb054efc18d37c30f32c51774b6863207172c64c5768f7e6ebed254b",
        "archived_known_truth_formula", "blind_formula_picker_top3",
    ),
}


def _signed_manifest(inputs: Inputs, root: Path, reference: dict) -> tuple[Path, dict]:
    path = _signed(root, reference)
    return path, _read(inputs, path)


def _native(data: Path, lane: Lane, inputs: Inputs) -> tuple[pl.DataFrame, pl.DataFrame]:
    root = data / ROOT / "matched-formula-stack/held" / lane.blind_panel / lane.features
    manifest = _read(inputs, root / "manifest.json", lane.seal)
    if (manifest["panel"], manifest["owners"], manifest["rows"]) != (lane.blind_panel, lane.owners, lane.native_rows):
        raise ValueError("expected the frozen blind candidate tape for this transfer panel")
    parts = []
    if lane.features == "legacy-append-features":
        if manifest["format"] != "casmi-union-stock-held-legacy-formula-append-v1":
            raise ValueError("expected the exact append receipt")
        for part in ("top3-features", "legacy-delta-features"):
            path = root.parent / part / "manifest.json"
            parts.append((path, _read(inputs, path, manifest["inputs"][str(path.resolve())])))
    else:
        parts.append((root / "manifest.json", manifest))
    all_candidates = []
    physical = None
    for path, part in parts:
        slate_path, slate = _signed_manifest(inputs, path.parent, part["slate"])
        selected = pl.read_parquet(_artifact(inputs, slate_path.parent, slate, "slate.parquet"),
                                   columns=[*KEY, "formula", "isomer_row"]).cast({"qid": pl.UInt32})
        bags = (pl.read_parquet(_artifact(inputs, slate_path.parent, slate, "queries.parquet"), columns=PHYSICAL)
                .cast({"qid": pl.UInt32, "bag_id": pl.UInt32}).sort("qid"))
        if physical is not None and not physical.equals(bags):
            raise ValueError("the legacy formula extension changed the signed physical acquisitions")
        physical = bags
        all_candidates.append(selected.with_columns(from_legacy_formula=pl.lit(path.parent.name == "legacy-delta-features")))
        for producer, ref in part["native"].items():
            _, session = _signed_manifest(inputs, path.parent, ref)
            expected = "stock_external_h1" if lane.panel == "h1-k128" else "stock_external_np500"
            if (session["checkpoint_scope"] != expected or session["producer_fold"] != [producer, 4, False]
                    or producer not in STOCK_RELEASES):
                raise ValueError("blind transfer features use a different stock source or spectrum view")
    offers = pl.read_parquet(_artifact(inputs, root, manifest, "features.parquet")).cast({"qid": pl.UInt32})
    if "from_legacy_formula" not in offers.columns:
        offers = offers.with_columns(from_legacy_formula=pl.lit(False))
    matching = (*KEY, "isomer_row", "from_legacy_formula")
    native = offers.join(pl.concat(all_candidates), on=matching, validate="1:1")
    _unique(native, KEY, "blind transfer slate")
    owners = pl.read_parquet(_artifact(inputs, root, manifest, "queries.parquet")).cast({"qid": pl.UInt32})
    if (len(native) != lane.native_rows or len(physical) != lane.owners
            or not owners.select("qid").sort("qid").equals(physical.select("qid"))
            or native.join(owners, on="qid", how="anti").height):
        raise ValueError("blind transfer rows or owners differ from their witnessed scope")
    return _catalogue_annotations(data, native, inputs), physical


def _old_native(data: Path, lane: Lane, inputs: Inputs) -> tuple[pl.DataFrame, pl.DataFrame]:
    stock = None
    stage = None
    for producer, column in (("physics-v5", "physics_v5"), ("forward-v4.0", "forward_v4_0")):
        directory, digest = STOCK_RELEASES[producer]
        archive = data / directory / "held-scores"
        release = _read(inputs, archive / "scores.json", digest)
        issued = _read(inputs, archive / f"{lane.panel}.json", release["panels"][lane.panel])
        binding = issued["binding"]
        if (issued["rows"] != lane.incumbent_rows or binding["panel"] != lane.panel
                or any(binding.get(name) != value for name, value in release["binding"].items())):
            raise ValueError("old drawing score tape is outside its pinned stock release")
        stage_path = data / "tmp/path_ion_fit_20261126/eval-bounded" / lane.panel
        marker = _read(inputs, stage_path / "manifest.json", binding["stage"])
        if marker["panel"] != lane.panel or (stage is not None and stage != marker):
            raise ValueError("archived stock producers do not share physical candidate geometry")
        stage = marker
        peak = data / "tmp/forward_v3_20261126/held-peak-features" / lane.panel / "manifest.json"
        peak_manifest = _read(inputs, peak, binding["peaks"])
        raw = check_unsealed(Path(peak_manifest["raw_path"]))
        _physical_stamps(raw, peak_manifest["raw"], {"meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy"})
        tape_file = inputs.bind(check_unsealed(archive / f"{lane.panel}.parquet"), issued["output"])
        source = (pl.read_parquet(tape_file, columns=["panel", *DRAW_PHYSICAL, "forward_v3_ll"])
                  .filter(panel=lane.panel).drop("panel").rename({"forward_v3_ll": column}).sort(DRAW_PHYSICAL))
        _unique(source, DRAW_PHYSICAL, "archived producer")
        if len(source) != lane.incumbent_rows or not source[column].is_finite().all():
            raise ValueError("old stock scores must be complete on the exact archived drawing slots")
        if stock is None:
            stock = source
        elif stock.select(DRAW_PHYSICAL).equals(source.select(DRAW_PHYSICAL)):
            stock = stock.with_columns(source[column])
        else:
            raise ValueError("old score tapes disagree on exact drawing slots")

    payload = {name: marker["outputs"][name] for name in ("bags.parquet", "rows.parquet")}
    _physical_stamps(stage_path, payload, set(payload))
    bags = pl.read_parquet(inputs.bind(stage_path / "bags.parquet"), columns=PHYSICAL).sort("qid")
    identities = (pl.read_parquet(inputs.bind(stage_path / "rows.parquet"),
                                  columns=[*DRAW_PHYSICAL, "key", "formula"])
                  .sort(DRAW_PHYSICAL).rename({"key": "metric_key"}))
    if len(bags) != lane.owners or not identities.select(DRAW_PHYSICAL).equals(stock.select(DRAW_PHYSICAL)):
        raise ValueError("old stock scores do not cover the registered physical stage")
    return identities.hstack(stock.select("physics_v5", "forward_v4_0")), bags


def _literal(data: Path, native: pl.DataFrame, old: pl.DataFrame, inputs: Inputs) -> pl.DataFrame:
    store_path = data / "e2s/isomers"
    inputs.bind(check_unsealed(store_path / "meta.json"))
    store = IsomerStore.open(store_path, unmasked=True)
    overlap = native.select(*KEY, "isomer_row").join(old.select(*DRAW, "metric_key", "smiles"), on=KEY)
    draws = overlap.select("isomer_row").unique().sort("isomer_row")
    drawings = draws.with_columns(native_smiles=pl.Series(store.smiles(draws["isomer_row"].to_numpy()), dtype=pl.String))
    return (overlap.join(drawings, on="isomer_row", validate="m:1")
            .filter(pl.col("smiles") == pl.col("native_smiles")).select(*DRAW, "metric_key", "isomer_row"))


def _physical_bridge(blind: pl.DataFrame, archive: pl.DataFrame, allow_bag_remap: bool) -> pl.DataFrame:
    slots = ("qid", "spectra") if allow_bag_remap else PHYSICAL
    if not blind.select(slots).equals(archive.select(slots)):
        raise ValueError("blind and historical shelves must read the same ordered physical acquisitions")
    return (archive.rename({"bag_id": "incumbent_bag_id"})
            .with_columns(blind["bag_id"].alias("blind_bag_id")))


def extend_transfer(old: pl.DataFrame, native: pl.DataFrame, literal: pl.DataFrame, stock: pl.DataFrame):
    """Keep the archive drawing and its own scored evidence on every key collision."""
    if not old.select(*DRAW, "metric_key").sort(DRAW).equals(stock.select(*DRAW, "metric_key").sort(DRAW)):
        raise ValueError("stock transfer coverage no longer matches the historical drawings")
    empty_mask = old.select(KEY).clear()
    extended, coverage = extend_shelf(old, native, literal, empty_mask)
    channels = ["physics_v5", "forward_v4_0"]
    patched = extended.join(
        stock.select(*DRAW, *(pl.col(name).alias(f"old_{name}") for name in channels)),
        on=DRAW, how="left", validate="1:1", maintain_order="left",
    ).with_columns(pl.when("from_incumbent").then(f"old_{name}").otherwise(name).alias(name) for name in channels)
    result = patched.drop(*(f"old_{name}" for name in channels))
    for name in channels:
        coverage["coverage"]["incumbent"]["finite_or_true"][name] = result.filter("from_incumbent")[name].is_finite().sum()
    return result, coverage


def _archive_paths(data: Path, lane: Lane, provenance: dict, inputs: Inputs) -> None:
    e2e = data / "tmp/e2e_v10_2_20261127/eval"
    stem = "h1-k128" if lane.panel == "h1-k128" else "np500-table-k64"
    score = e2e / f"{stem}.parquet"
    expected = _read(inputs, score.with_suffix(".receipt.json"))["output"] if lane.panel == "h1-k128" else NP500_E2E_SHA
    inputs.bind(check_unsealed(score), expected)
    for field in ("fwd", "tc", "writer_v5"):
        path = check_unsealed(Path(provenance[field]))
        inputs.bind(path)


def _transfer(data: Path, out: Path, lane: Lane, old_panel, report: dict, inputs: Inputs) -> dict:
    source = report["provenance"][lane.panel]
    if old_panel.provenance != source or len(old_panel.rows) != lane.incumbent_rows:
        raise ValueError("legacy prefeature producer inputs changed since the archived Stage2-v5.3 panel")
    _archive_paths(data, lane, source, inputs)
    native, physical = _native(data, lane, inputs)
    stock, bags = _old_native(data, lane, inputs)
    bridge = _physical_bridge(physical, bags, allow_bag_remap=lane.panel == "np500-table")
    old = old_panel.rows.rename({"key": "metric_key"}).sort(DRAW_PHYSICAL)
    if not old.select(*DRAW_PHYSICAL, "metric_key", "formula").equals(
        stock.select(*DRAW_PHYSICAL, "metric_key", "formula"),
    ):
        raise ValueError("old producer drawing row, metric key or formula differs from the prefeature archive")
    old = old.with_columns(in_k128=pl.lit(1.), guided=pl.lit(None, dtype=pl.Boolean))
    literal = _literal(data, native, old, inputs)
    rows, counts = extend_transfer(old, native, literal, stock)
    context = old_panel.queries.select("qid", *ACQ_CONTEXT_COLS).sort("qid")
    if not context.select("qid").equals(physical.select("qid")):
        raise ValueError("acquisition context owner roster differs from issued scores")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as stage:
        rows.write_parquet(stage / "features.parquet")
        bridge.write_parquet(stage / "physical.parquet")
        truth = data / ROOT / "formula-picker-panels/truth"
        seal = _read(inputs, truth / "manifest.json", TRUTH_SHA)
        roles = (pl.scan_parquet(_artifact(inputs, truth, seal, "queries.parquet"))
                 .filter(panel=lane.blind_panel).select("qid", "truth_key", "family")
                 .cast({"qid": pl.UInt32}).sort("qid").collect())
        if not roles.select("qid").equals(context.select("qid")):
            raise ValueError("sealed evaluation roles changed the physical owner roster")
        context.hstack(roles.select("truth_key", "family")).write_parquet(stage / "queries.parquet")
        result = {
            "format": FORMAT, "panel": lane.panel, "blind_panel": lane.blind_panel, "owners": lane.owners,
            "incumbent_formula_scope": lane.incumbent_formula_scope, "v7_formula_scope": lane.v7_formula_scope,
            "mapped_bag_ids": bridge.select((pl.col("incumbent_bag_id") != pl.col("blind_bag_id")).sum()).item(),
            "literal_incumbent_coverage": {
                key: rows.filter(pl.col("from_incumbent") & pl.col("v7_drawing_witness"))[key].is_finite().sum()
                for key in ("physics_v5", "forward_v4_0", "substructure_ll", "formula_logp")
            },
            "counts": counts, "inputs": inputs.digests,
            "outputs": {file.name: receipt.file_digest(file) for file in sorted(stage.iterdir())},
        }
        receipt.write(stage / "manifest.json", result)
    return result


def build(data: Path, panel: str, out: Path, device_rebind: Path) -> dict:
    from scripts.stage2_v5.panels import DEFAULT_FWD_DIR, DEFAULT_TC_DIR, DEFAULT_WRITER_V5_DIR, load_panels

    data, out, device_rebind = map(check_unsealed, (data, out, device_rebind))
    requested = list(LANES) if panel == "both" else [panel]
    paths = {name: out / f"{name}-shelf" if panel == "both" else out for name in requested}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("one of the signed shelf outputs already exists")
    with usage.Scope() as scope:
        shared = Inputs()
        os.environ[receipt.IDENTITY_REBIND] = str(shared.bind(device_rebind))
        report = _read(shared, data / REPORT, REPORT_SHA)
        old = load_panels(data, e2e_dir=data / "tmp/e2e_v10_2_20261127/eval",
                          fwd_dir=data / DEFAULT_FWD_DIR, tc_dir=data / DEFAULT_TC_DIR,
                          writer_v5_dir=data / DEFAULT_WRITER_V5_DIR, include_w1_strict=False)
        results = {}
        for name in requested:
            inputs = Inputs()
            inputs.digests.update(shared.digests)
            lane = LANES[name]
            results[name] = _transfer(data, paths[name], lane, old[lane.panel], report, inputs)
    return {"panels": results, "usage": scope.report()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--panel", choices=(*LANES, "both"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device-rebind", type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
