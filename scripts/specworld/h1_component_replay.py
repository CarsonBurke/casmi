"""Bind stock components to the scored H1 legacy-first V7 K512 slate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.specworld.data import check_unsealed
from scripts.specworld.score_union_physics_v5 import (
    DRAWING,
    KEY,
    CountedPairs,
    _h1_sources,
    _h1_tables,
    _packed_store,
    _physical_stamps,
    _pinned,
    _ref,
    _signed,
    h1_count_keys,
)

ROOT = Path("tmp/ranker_union_20261128/physics-v5/h1-native")
BUNDLE = Path("tmp/kaggle_c3_live_20261126/package-v7")
LEGACY = Path("tmp/lead/h1e2e/run/stage2/3308800-0.parquet")
ARCHIVE = Path("tmp/kaggle_v8_20261128/h1/archived-parent-replay")
ARCHIVE_LIBRARY = ARCHIVE / "v7-s2-mtwantf_/live_library"
FORMAT = "casmi-specworld-h1-component-pack-v1"
LIB_FORMAT = "casmi-specworld-h1-component-library-v1"
SCORE_FORMAT = "casmi-specworld-h1-component-score-v1"
ROWS = 38_814


def _engine_paths(bundle: Path) -> dict:
    registry = _pinned(bundle / "engines.json", "db7916ab45a1de6cee7ba3f035f2d6be0c702e5b485bf593aa1fa3f8fe222796")
    engines = json.loads(registry.read_text())["engines"]
    versions = {"e2e": "e2e-v10.2-s3perm", "e2e_backbone": "omni-v5-cascade-5176", "forward": "forward-v4-cascade"}
    paths = {"registry": registry}
    for kind, version in versions.items():
        item = engines[kind]
        if item["version"] != version:
            raise ValueError(f"unexpected archived H1 engine for {kind}")
        paths[kind] = require_digest(check_unsealed(bundle / item["bundle_relpath"]), {
            "sha256": item["sha256"], "bytes": item["bytes"],
        })
    return paths


def legacy_matches(slate: pl.DataFrame, old: pl.DataFrame) -> pl.DataFrame:
    """Keep a separate coverage diagnostic with only exact archived drawing matches."""
    source = old.select(pl.col("qid").cast(slate.schema["qid"]), pl.col("ik14").alias("metric_key"), "smiles",
                        pl.col("stage2_score").cast(pl.Float64).alias("legacy_stage2_score"))
    exact = slate.join(source.filter(pl.col("legacy_stage2_score").is_finite()), on=[*KEY, "smiles"],
                      how="inner", validate="1:1", maintain_order="left")
    return exact.select(*KEY, "isomer_row", "legacy_stage2_score")


def prepare(data: Path, out: Path) -> dict:
    import torch

    from casmi.compile_cache import grant
    from casmi.e2s.isomers import IsomerStore
    from casmi.e2s.kpack import pack_store, source_of
    from casmi.isoformer.fp_sidecar import build_fp_sidecar
    from casmi.omni.evaluate import COUNT_HITS, count_basis
    from casmi.queries import read_queries

    data, out = (check_unsealed(p) for p in (data, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp, usage.Scope() as scope:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        source = _h1_sources(data)
        engines = _engine_paths(data / BUNDLE)
        request = _pinned(data / ROOT / "counted/request.json",
                          "f786f2106849591ed384457657fb1c2805826a7487044b8260793c08eb5182c5")
        physics = _pinned(data / ROOT / "score/manifest.json",
                          "ef31b395fb63e4d84a311af0ec64a5d11ac445e32b35fdbd9478ff15d5d9a90d")
        scored = json.loads(physics.read_text())
        if scored["request"] != receipt.file_digest(request):
            raise ValueError("the Physics read did not use the sealed count record")
        score_path = require_digest(physics.parent / "scores.parquet", scored["outputs"]["scores"])
        spec = json.loads(request.read_text())
        src_root = request.parent
        slate_path = _signed(src_root, spec["slate"])
        slate, drawings, views = _h1_tables(source)
        if not (len(slate) == ROWS and slate.equals(pl.read_parquet(slate_path))
                and slate.equals(pl.read_parquet(score_path, columns=[*KEY, "isomer_row"]))):
            raise ValueError("the Physics output and original H1 offers name different exact slates")
        bridge = pl.read_parquet(_signed(src_root, spec["drawing_map"]), columns=[*DRAWING, "packed_row"])
        if not drawings.equals(bridge.select(DRAWING)):
            raise ValueError("each original H1 isomer drawing must retain its dense row")
        store, binding = _packed_store(src_root, spec["packed_graph"])
        counts = CountedPairs.open(src_root, spec["counts"])
        count_fp = _signed(src_root, spec["counts"]["archive"])
        if (spec["counts"]["graph"] != binding or spec["counts"]["spectra"] != source["spectrum_stamps"]
                or not np.array_equal(counts.keys, h1_count_keys(slate_path, bridge, views))):
            raise ValueError("each native isotope count must bind the same drawing and physical scan")
        with np.load(count_fp, allow_pickle=False) as native:
            if int(native["hits"]) != COUNT_HITS:
                raise ValueError("the frozen native count used a different hit cap")
        backbone = torch.load(engines["e2e_backbone"], map_location="cpu", mmap=True, weights_only=False)["omni"]
        adducts = tuple(backbone["adducts"])
        if list(adducts) != spec["counts"]["adducts"] or backbone["emission"] != "kinetics":
            raise ValueError("the E2E edge matcher must use the same kinetic law and ordered adducts")

        peak = json.loads(source["peak_manifest"].read_text())
        raw = check_unsealed(Path(peak["raw_path"]))
        spectra = check_unsealed(Path(peak["packed_path"]))
        queries = views.select(pl.col("qid").cast(pl.UInt32), pl.col("right").alias("spectra")).sort("qid")
        old_queries = check_unsealed(raw.parent / "queries.parquet")
        old_physical = read_queries(old_queries).select(pl.col("qid").cast(pl.UInt32),
                                                        pl.col("spectra").list.sort()).sort("qid")
        if not queries.equals(old_physical):
            raise ValueError("the original legacy stage and H1 scorer use different physical acquisitions")
        forms = pl.read_parquet(source["offer_tape"], columns=[*KEY, "isomer_row", "formula"])
        iso = IsomerStore.open(source["isomer_meta"].parent, unmasked=True)
        smiles = iso.smiles(bridge["isomer_row"].to_numpy())
        del iso
        bridge = bridge.with_columns(smiles=pl.Series(smiles))
        cell = (slate.join(forms, on=[*KEY, "isomer_row"], how="left", validate="1:1", maintain_order="left")
                .join(bridge, on=DRAWING, how="left", validate="m:1", maintain_order="left"))
        if any(cell.null_count().row(0)) or bridge["packed_row"].n_unique() != len(store):
            raise ValueError("the E2E pack needs one exact native drawing and formula per original offer")
        table = cell.select(pl.col("qid").cast(pl.UInt32), pl.col("metric_key").alias("ik14"), "formula",
                            pl.col("packed_row").cast(pl.Int64).alias("row"), ok=pl.lit(True))
        tables = {
            "table.parquet": table,
            "queries.parquet": queries,
            "drawings.parquet": bridge.select(pl.col("packed_row").alias("row"), "smiles").sort("row"),
            "slate.parquet": table.select("qid", "ik14"),
        }
        legacy = _pinned(data / LEGACY, "da49de8971a273c2856ae20fe19732fcddf8490dbdb874fd41217e50b06c2190")
        legacy_scan = pl.read_parquet(legacy, columns=["qid", "ik14", "smiles", "stage2_score"])
        tables["legacy-exact-support.parquet"] = legacy_matches(cell, legacy_scan)
        for name, frame in tables.items():
            frame.write_parquet(stage / name)
        row_id = receipt.file_digest(stage / "table.parquet")["sha256"]
        packed = stage / "packed"
        pack_store([(store.store, int(row)) for row in store.rows], packed, threads=min(2, grant()), chunk=1024)
        src, gen, rows = source_of(packed)
        if src != store.store.root.resolve() or gen != binding["generation"] or not np.array_equal(rows, store.rows):
            raise ValueError("the prebuilt E2E rows broke the counted Physics row order")
        header = packed / "packed.json"
        receipt.write(header, json.loads(header.read_text()) | {"rows_id": row_id})
        (stage / "spectra").symlink_to(spectra, target_is_directory=True)
        (stage / "edges.npz").symlink_to(count_fp)
        receipt.write(stage / "build.json", {
            "store": str(raw), "rows_id": row_id, "queries": len(queries), "instances": len(counts.keys),
            "geometry": binding, "inputs": {name: _ref(p) for name, p in {
                "physics": physics, "count_request": request, "offer_tape": source["offer_tape"],
                "physical_queries": source["queries"], "legacy_physical_queries": old_queries,
            }.items()},
        })
        receipt.write(stage / "count.json", {
            "widest": counts.hits, "basis": count_basis(stage, adducts), "reuse": _ref(count_fp),
        })
        distinct = tables["drawings.parquet"]
        fp = build_fp_sidecar(stage / "fp", len(store), distinct["row"].to_numpy(), distinct["smiles"].to_list(),
                              compute_missing=False, packed_header=header)
        if fp["n_missing"]:
            raise ValueError("prebuilt H1 E2E CountFP requires all previously cached exact drawing rows")
        outputs = {name: receipt.file_digest(stage / name) for name in (
            *tables, "build.json", "count.json", "packed/packed.json", "packed/source_rows.npy", "fp/manifest.json",
        )}
        pack_stamps = {p.name: receipt.file_identity(p) for p in packed.iterdir() if p.is_file()}
        record = {"format": FORMAT, "engines": {name: _ref(p) for name, p in engines.items()}, "outputs": outputs,
                  "legacy": _ref(legacy), "spectrum_stamps": source["spectrum_stamps"], "pack_stamps": pack_stamps,
                  "counts": {"candidates": len(table), "drawings": len(store), "queries": len(queries),
                             "physical_pairs": len(counts.keys), "exact_legacy": len(tables["legacy-exact-support.parquet"])},
                  "pack_bytes": sum(p.stat().st_size for p in packed.iterdir()),
                  "scope": scope.report(), "source": receipt.source_digests()}
        receipt.write(stage / "manifest.json", record)
        stage.rename(out)
    return record


def open_pack(data: Path, pack: Path) -> tuple[dict, dict]:
    data, pack = (check_unsealed(p) for p in (data, pack))
    source = _h1_sources(data)
    plan = json.loads(check_unsealed(pack / "manifest.json").read_text())
    if plan["format"] != FORMAT or plan["counts"]["candidates"] != ROWS:
        raise ValueError("expected the exact H1 component pack")
    for file, dig in plan["outputs"].items():
        require_digest(check_unsealed(pack / file), dig)
    _physical_stamps(pack / "packed", plan["pack_stamps"], {f.name for f in (pack / "packed").iterdir()})
    if source["spectrum_stamps"] != plan["spectrum_stamps"]:
        raise ValueError("H1 component pack changed the frozen packed acquisition signature")
    _physical_stamps(pack / "spectra", plan["spectrum_stamps"], {p.name for p in (pack / "spectra").glob("*.npy")})
    count = json.loads((pack / "count.json").read_text())
    if check_unsealed(pack / "edges.npz") != _signed(pack, count["reuse"]):
        raise ValueError("a component pack must reuse the exact counted isotope archive")
    return plan, source


def donor_pair_arrays(cells: pl.DataFrame, donors: pl.DataFrame, width: int, fps: dict) -> tuple[np.ndarray, ...]:
    """Project structural information after the physical donor slots are frozen."""
    from casmi.chem import tanimoto
    from casmi.isoformer.library import PAIR_FEATURES
    from casmi.isoformer.library_pack import _formula

    pair = np.zeros((len(cells), width, PAIR_FEATURES), np.float32)
    same = np.zeros((len(cells), width), bool)
    exact = np.zeros_like(same)
    c_groups = cells.with_row_index("cell").partition_by("bag_id", as_dict=True)
    for bag, ref in donors.partition_by("bag_id", as_dict=True).items():
        c = c_groups.get(bag)
        if c is None:
            continue
        row = c["cell"].to_numpy()
        raw_rank = ref["rank"].to_numpy()
        if np.any(raw_rank >= width) or len(np.unique(raw_rank)) != len(raw_rank):
            raise ValueError("invalid archived native donor rank")
        rank = raw_rank.astype(np.int64, copy=False)
        cx, dx = (np.stack([fps[s] for s in group["smiles"]]) for group in (c, ref))
        a, b = (np.stack([_formula(f) for f in group["formula"]]) for group in (c, ref))
        at = np.ix_(row, rank)
        pair[at + (0,)] = tanimoto(cx, dx)
        pair[at + (slice(1, None),)] = a[:, None] - b[None, :]
        same[at] = c["ik14"].to_numpy()[:, None] == ref["key"].to_numpy()[None, :]
        exact[at] = same[at] & ref["exact_eligible"].to_numpy()[None, :]
    return pair, exact, same


def prepare_library(data: Path, pack: Path, out: Path) -> dict:
    from casmi.chem import morgan_cache, pack_morgan
    from casmi.isoformer.library_data import SPECTRA_INPUTS, LibrarySidecar
    from kaggle.writer.v7_stage2_infer import _write_live_topology_companion

    data, pack, out = (check_unsealed(p) for p in (data, pack, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp, usage.Scope() as scope:
        stage = Path(tmp) / "library"
        inputs, sidecar = stage / "input", stage / "sidecar"
        inputs.mkdir(parents=True)
        sidecar.mkdir()
        _, source = open_pack(data, pack)
        archived = check_unsealed(data / ARCHIVE_LIBRARY)
        archived_pack = check_unsealed(data / ARCHIVE / "pack")
        manifest = _pinned(archived / "sidecar/manifest.json",
                          "8b5a12873fcee1f2340d32f2ab4bea328deb236a065c0e615c2f958131414187")
        old = json.loads(manifest.read_text())
        archive_sidecar = LibrarySidecar.open(manifest.parent, archived / "input",
                                              archived_pack / "spectra", archived_pack / "packed")
        for file in SPECTRA_INPUTS:
            require_digest(check_unsealed(pack / "spectra" / file), old["inputs"][f"spectra/{file}"])
        for file in ("bags", "donors", "reference_structures"):
            name = f"{file}.parquet"
            orig = require_digest(check_unsealed(archived / "input" / name), old["inputs"][name])
            (inputs / name).symlink_to(orig)
        bags = pl.read_parquet(inputs / "bags.parquet").select(pl.col("bag_id").alias("qid"), "spectra").sort("qid")
        if not bags.equals(pl.read_parquet(pack / "queries.parquet").sort("qid")):
            raise ValueError("archived donor slots belong to a different physical query roster")
        donors = pl.read_parquet(inputs / "donors.parquet")
        refs = pl.read_parquet(inputs / "reference_structures.parquet")
        donors = donors.join(refs.select(pl.col("metric_key").alias("key"), "smiles").unique(),
                             on="key", how="left", validate="m:1", maintain_order="left")
        if donors["smiles"].null_count() or len(donors) != 2831:
            raise ValueError("archived donor identities or slot count changed")
        table = pl.read_parquet(pack / "table.parquet").sort("qid", "ik14")
        drawings = pl.read_parquet(pack / "drawings.parquet")
        lists = table.with_row_index("rank").with_columns(bag_id=pl.col("qid"), key=pl.col("ik14"))
        lists.write_parquet(inputs / "lists_s3.parquet")
        (inputs / "drawings.parquet").symlink_to(pack / "drawings.parquet")
        cells = lists.join(drawings, on="row", how="left", validate="m:1").sort("bag_id", "row")
        smiles = pl.concat([cells["smiles"], donors["smiles"]]).unique().sort()
        cache = morgan_cache()
        where = smiles.to_frame().join(cache.found(smiles), on="smiles", how="left", validate="1:1",
                                      maintain_order="left")["row"]
        if where.null_count():
            raise ValueError("this fixed H1 projection requires the existing exact binary Morgan records")
        ix, _, offsets = cache.arrays()
        fps = dict(zip(smiles, pack_morgan(ix, offsets, where.to_numpy()), strict=True))
        pair, same, same_metric = donor_pair_arrays(cells, donors, old["width"], fps)
        keys = np.ascontiguousarray(cells.select("bag_id", "row").to_numpy(), dtype=np.int64)
        # The old slate provides a bitwise witness wherever the exact query/drawing geometry agrees.
        old_cells = (pl.read_parquet(archived / "input/lists_s3.parquet", columns=["bag_id", "row", "formula"])
                     .unique(["bag_id", "row"]).sort("bag_id", "row").with_row_index("archived_cell")
                     .join(pl.read_parquet(archived / "input/drawings.parquet"), on="row", validate="m:1"))
        common = cells.with_row_index("cell").join(
            old_cells.select("bag_id", "smiles", "formula", "archived_cell"),
            on=["bag_id", "smiles", "formula"], how="inner", validate="1:1",
        )
        new, orig = (common[column].to_numpy() for column in ("cell", "archived_cell"))
        if not len(common) or not all(np.array_equal(a[new], b[orig]) for a, b in (
            (pair, archive_sidecar.pair), (same, archive_sidecar.same_key),
            (same_metric, archive_sidecar.same_metric_key),
        )):
            raise ValueError("H1 donor projection does not reproduce the archived exact-drawing witness")
        outputs = dict(old["outputs"])
        new_arrays = {"candidate_keys": keys, "pair": pair, "same_key": same, "same_metric_key": same_metric}
        for name in outputs:
            if Path(name).stem not in new_arrays:
                (sidecar / name).symlink_to(archived / "sidecar" / name)
        for name, value in new_arrays.items():
            file = f"{name}.npy"
            np.save(sidecar / file, value, allow_pickle=False)
            outputs[file] = receipt.file_digest(sidecar / file)
        binding = {p.name: receipt.file_digest(p) for p in inputs.iterdir() if p.suffix == ".parquet"}
        binding.update({f"spectra/{f}": old["inputs"][f"spectra/{f}"] for f in SPECTRA_INPUTS})
        binding.update({"graph/packed.json": receipt.file_digest(pack / "packed/packed.json"),
                        "archived_active_library": _ref(manifest), "query_source": _ref(source["queries"]),
                        "measured_queries": old["inputs"]["measured_queries"],
                        "measured_donors": old["inputs"]["measured_donors"]})
        meta = {**old, "inputs": binding, "outputs": outputs, "source": receipt.source_digests()}
        receipt.write(sidecar / "manifest.json", meta)
        _write_live_topology_companion(sidecar)
        LibrarySidecar.open(sidecar, inputs, pack / "spectra", pack / "packed", topology=True)
        record = {
            "format": LIB_FORMAT, "pack": _ref(pack / "manifest.json"), "archive": _ref(manifest),
            "sidecar": receipt.file_digest(sidecar / "manifest.json"),
            "topology": receipt.file_digest(sidecar / "topology/manifest.json"),
            "candidate_cells": len(cells), "donor_slots": len(donors), "exact_archive_witness_rows": len(common),
            "scope": scope.report(), "source": receipt.source_digests(),
        }
        receipt.write(stage / "manifest.json", record)
        stage.rename(out)
    return record


def score(data: Path, pack: Path, out: Path, engine: str, workers: int, library: Path | None = None,
          allocator_gib: float | None = None) -> dict:
    import torch

    import casmi.device as precision
    import casmi.forward.cascade as cascade
    from casmi.compile_cache import grant
    from casmi.isoformer import model as iso_model
    from casmi.isoformer.kaggle_serve import configure_fp16
    from casmi.isoformer.serve import score_packed
    from casmi.spectra import SpectrumStore
    from kaggle.writer.v7_stage2_infer import _score_forward_live

    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("fixed H1 component CUDA replay needs mlq and gpuscope")
    data, pack, out = (check_unsealed(p) for p in (data, pack, out))
    if out.exists():
        raise FileExistsError(out)
    plan, src = open_pack(data, pack)
    ckpt = _signed(pack, plan["engines"][engine])
    table = pl.read_parquet(pack / "slate.parquet").sort("qid", "ik14")
    if len(table) != ROWS or table.is_duplicated().any():
        raise ValueError("expected a unique full H1 fixed candidate slate")
    configure_fp16()
    precision.amp_dtype = lambda _device=None: torch.float16
    precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    cascade._can_flex_cascade = lambda _dev: False
    iso_model._can_flex = lambda _dev: False
    device = torch.device("cuda")
    if allocator_gib is not None:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, allocator_gib * (1 << 30) / total), device)
    workers = min(workers, grant())
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp, usage.Scope() as scope:
        stage = Path(tmp) / "score"
        stage.mkdir()
        lib = None
        if engine == "forward":
            os.environ.setdefault("CASMI_FORWARD_RAGGED_FP16", "1")
            rows = (pl.read_parquet(pack / "table.parquet")
                    .join(pl.read_parquet(pack / "drawings.parquet"), on="row", validate="m:1")
                    .sort("qid", "ik14"))
            queries = dict(pl.read_parquet(pack / "queries.parquet").iter_rows())
            raw = check_unsealed(Path(json.loads(src["peak_manifest"].read_text())["raw_path"]))
            ll, ex, timings = _score_forward_live(ckpt, rows, queries, SpectrumStore(raw), device, torch.float16,
                                                  workers, profile=True, resident_forward=True)
            result = rows.select("qid", "ik14").with_columns(forward_v4=pl.Series(ll), forward_explained=pl.Series(ex))
            score_columns = ["forward_v4", "forward_explained"]
        elif engine == "e2e":
            if library is None or allocator_gib is None:
                raise ValueError("exact H1 E2E requires the signed archived donor projection and a GPU cap")
            library = check_unsealed(library)
            path = check_unsealed(library / "manifest.json")
            lib = json.loads(path.read_text())
            if lib["format"] != LIB_FORMAT or _signed(library, lib["pack"]) != pack / "manifest.json":
                raise ValueError("the archived donor projection does not bind the counted H1 pack")
            backbone = _signed(pack, plan["engines"]["e2e_backbone"])
            fp = plan["outputs"]["fp/manifest.json"]["sha256"]
            raw_scores = Path(tmp) / "native.parquet"
            timings = score_packed(
                ckpt, pack, raw_scores, slate=pack / "slate.parquet", backbone=backbone,
                backbone_sha=plan["engines"]["e2e_backbone"]["sha256"], allow_tuned_backbone=True,
                compile_iso=False, p_max_eval=256, max_units=1, max_candidates=512, workers=workers,
                fp_sidecar=pack / "fp", fp_sidecar_sha=fp, library_sidecar=library / "sidecar",
                library_inputs=library / "input", library_sha=lib["sidecar"]["sha256"],
                library_topology_sha=lib["topology"]["sha256"], also_norag=True,
            )
            score_columns = ["e2e_v10_2_rag", "e2e_v10_2_norag", "e2e_p_absent", "e2e_p_absent_norag"]
            result = pl.read_parquet(raw_scores).select(
                pl.col("qid").cast(table.schema["qid"]), "ik14",
                *(pl.col(old).alias(new) for old, new in zip(
                    ("score", "score_norag", "p_absent", "p_absent_norag"), score_columns, strict=True)),
            ).sort("qid", "ik14")
            lib = _ref(path)
        else:
            raise ValueError("unknown fixed H1 component")
        if (not result.select("qid", "ik14").equals(table)
                or not result.select(pl.all_horizontal(pl.col(score_columns).is_finite()).fill_null(False).all()).item()):
            raise ValueError(f"{engine} did not score every exact H1 slate row once")
        exact = pl.read_parquet(src["offer_tape"], columns=[*KEY, "isomer_row"])
        result = (result.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").alias("metric_key"), *score_columns)
                  .join(exact, on=KEY, how="left", validate="1:1", maintain_order="left")
                  .select(*KEY, "isomer_row", *score_columns))
        if result["isomer_row"].null_count():
            raise ValueError(f"{engine} score key lacks its original V7 drawing receipt")
        result.write_parquet(stage / "scores.parquet")
        manifest = {
            "format": SCORE_FORMAT, "component": engine, "pack": _ref(pack / "manifest.json"),
            "inputs": {"checkpoint": _ref(ckpt), "library": lib},
            "rows": len(result), "queries": len(result["qid"].unique()), "timings": timings,
            "scope": scope.report(), "outputs": {"scores": receipt.file_digest(stage / "scores.parquet")},
            "source": receipt.source_digests(),
        }
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library-for", type=Path, metavar="PACK")
    parser.add_argument("--score", choices=["forward", "e2e"])
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--allocator-gib", type=float)
    args = parser.parse_args()
    if args.score:
        if args.pack is None or args.library_for is not None:
            parser.error("--score requires --pack and cannot build a donor projection")
        result = score(args.data, args.pack, args.out, args.score, args.workers, args.library, args.allocator_gib)
    elif args.library_for:
        result = prepare_library(args.data, args.library_for, args.out)
    else:
        result = prepare(args.data, args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "source"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
