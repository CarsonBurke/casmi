"""Nominate a live S2o roster and read it through a shared counted Omni pack."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi.cuda_graph import use_expandable_segments
from casmi.isoformer.checkpoints import checkpoint_digest
from casmi.receipt import file_digest, write
from casmi.setrank_nomination import nominate

KEYS = ("qid", "ik14")
READERS = ("omni_total", "joint_mean", "anb_wmean", "lib_sim_max", "fwd_ll")


def configure_fp16() -> None:
    """Keep the separate IsoFormer process's reductions reproducible before CUDA initializes."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    use_expandable_segments()
    torch.use_deterministic_algorithms(True)


def slate(proposals: pl.DataFrame, packed: pl.DataFrame, workers: int, *, limit: int = 128) -> pl.DataFrame:
    """Select distinct metric keys with the SetRank best-reader/RRF rule on live evidence."""
    from casmi.chem import metric_keys, skeletons

    if proposals.select(KEYS).is_duplicated().any() or packed.select(KEYS).is_duplicated().any():
        raise ValueError("the proposal roster and Omni pack must have unique row keys")
    rows = proposals
    # Library and analog zero means the reader did not match a spectrum.
    if missing := set(READERS).difference(rows.columns):
        raise ValueError(f"the live nomination lacks readers {sorted(missing)}")
    rows = rows.with_columns(*(pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c) for c in READERS[2:4]))
    if "mkey" in rows.columns:
        rows = rows.with_columns(identity=pl.col("mkey"))
    else:
        rows = rows.with_columns(_skeleton=pl.Series(skeletons(rows["smiles"], workers)))
        # Only drawings with a possible partner need tautomer enumeration. Namespaces keep their labels disjoint.
        possible = (rows.select((pl.col("_skeleton") == 0) | pl.struct("qid", "_skeleton").is_duplicated())
                    .to_series().to_numpy())
        ids = np.flatnonzero(possible)
        keys = np.asarray(metric_keys(rows["smiles"].gather(ids), workers)).astype(str) if len(ids) else []
        identity = np.array([f"draw:{value}" for value in rows["ik14"]], dtype=object)
        identity[ids] = [f"key:{value}" if value else None for value in keys]
        rows = rows.with_columns(identity=pl.Series(identity.tolist(), dtype=pl.String))
    rows = rows.filter(pl.col("identity").is_not_null())
    aliases = (rows.filter(pl.struct("qid", "identity").is_duplicated())
               .group_by("qid", "identity").agg(draws=pl.col("ik14").sort()))
    readable = packed.filter("ok").select(KEYS).cast(proposals.select(KEYS).schema)
    nominees = nominate(rows.join(readable, on=KEYS, how="semi"), READERS, limit=limit, identity="identity")
    return (nominees.join(aliases, on=["qid", "identity"], how="left", validate="1:1", maintain_order="left")
            .with_columns(pl.col("draws").fill_null(pl.concat_list("ik14")))
            .select(*KEYS, "nomination_rank", "draws", ambiguous_draw=pl.col("draws").list.len() > 1))


def materialize_nominees(source: Path, output: Path, nominees: pl.DataFrame, workers: int, *,
                         drawings: pl.DataFrame | None = None) -> None:
    """Pack only nominated graphs and remap their existing kinetic counts to the new record IDs."""
    from casmi import compile_cache
    from casmi.cache import generation_of
    from casmi.e2s.kpack import pack_store
    from casmi.e2s.ktrain import keys_of
    from casmi.molstore import MolStore, mol_cache
    from casmi.omni.evaluate import count_basis

    build = json.loads((source / "build.json").read_text())
    witness = build["graph_cache"]
    refs_path = source / "row_refs.npy"
    cache = mol_cache()
    if (cache.root.resolve() != Path(witness["root"]) or generation_of(cache.root) != witness["generation"]
            or file_digest(refs_path) != witness["rows"]):
        raise ValueError("the retained record IDs no longer bind the molecule cache")
    mols = MolStore(cache)
    refs = np.load(refs_path, mmap_mode="r")
    table = pl.read_parquet(source / "table.parquet", columns=[*KEYS, "formula", "row", "ok"])
    selected = nominees.select(KEYS).cast(table.select(KEYS).schema).join(
        table, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if selected.is_empty() or not selected["ok"].fill_null(False).all():
        raise ValueError("the union contains missing or unreadable candidates")
    old_rows, new_rows = np.unique(selected["row"].to_numpy(), return_inverse=True)
    if old_rows[0] < 0 or old_rows[-1] >= len(refs) or (refs[old_rows] < 0).any() or (refs[old_rows] >= len(mols)).any():
        raise ValueError("the retained pack has out-of-range graph rows")
    cache_rows = refs[old_rows]
    if drawings is not None:
        live = selected.select(KEYS).join(
            drawings.select(*KEYS, "smiles").cast(selected.select(KEYS).schema), on=KEYS,
            how="left", validate="1:1", maintain_order="left",
        )
        if live["smiles"].null_count():
            raise ValueError("proposal drawings do not cover the counted nominees")
        actual = live.join(cache.found(live["smiles"]), on="smiles", how="left", validate="m:1", maintain_order="left")
        if actual["row"].null_count() or not np.array_equal(actual["row"].to_numpy(), cache_rows[new_rows]):
            raise ValueError("proposal drawings differ from the counted nominee graphs")

    count = json.loads((source / "count.json").read_text())
    adducts = tuple(count["basis"]["adducts"])
    if count["basis"] != count_basis(source, adducts):
        raise ValueError("the retained counts do not bind the source geometry")
    queries = pl.read_parquet(source / "queries.parquet")
    terms = selected.select("qid", "row").join(queries, on="qid", how="left", validate="m:1").explode(
        "spectra", empty_as_null=False)
    if terms["spectra"].null_count() or terms["qid"].n_unique() != selected["qid"].n_unique():
        raise ValueError("every nominated query needs its counted spectra")
    needed = np.unique(keys_of(terms["row"], terms["spectra"]))
    with np.load(source / "edges.npz") as counted:
        original = counted["keys"]
        pos = np.searchsorted(original, needed)
        if (pos >= len(original)).any() or not np.array_equal(original[pos], needed):
            raise ValueError("the retained counts do not cover the union")
        local = keys_of(np.searchsorted(old_rows, needed >> 32), needed & 0xFFFFFFFF)
        np.savez(output / "edges.npz", keys=local, edges=counted["edges"][pos], widest=counted["widest"],
                 hits=counted["hits"])

    pack_store([(mols, int(i)) for i in cache_rows], output / "packed", threads=compile_cache.pool_size(workers))
    if generation_of(cache.root) != witness["generation"]:
        raise ValueError("the molecule cache changed generations during union packing")
    packed_header = output / "packed/packed.json"
    packed_meta = json.loads(packed_header.read_text())
    origin = {"cache": witness["root"], "generation": witness["generation"], "layout": packed_meta}
    identity = hashlib.sha256(json.dumps(origin, sort_keys=True).encode())
    identity.update(cache_rows.astype("<i8", copy=False).tobytes())
    row_id = identity.hexdigest()
    write(packed_header, packed_meta | {"rows_id": row_id})
    selected.with_columns(row=pl.Series(new_rows)).write_parquet(output / "table.parquet")
    for name in ("queries.parquet", "raw_peaks.npy", "spectra"):
        (output / name).symlink_to((source / name).resolve(strict=True))
    provenance = {"source_build": file_digest(source / "build.json"), "nominees": selected.height,
                  "records": len(old_rows), "instances": len(needed), "rows_id": row_id}
    if build.get("store"):
        provenance["store"] = build["store"]
    (output / "build.json").write_text(json.dumps(provenance) + "\n")
    (output / "count.json").write_text(json.dumps({"widest": count["widest"], "instances": len(needed),
                                                    "basis": count_basis(output, adducts)}) + "\n")


def run(pack: Path, proposals: Path, output: Path, release: Path, workers: int, *,
        query_store: Path | None = None, reference_root: Path | None = None,
        hybrid_hits: Path | None = None, hybrid_queries: Path | None = None,
        hybrid_manifest: Path | None = None, counted_query_store: Path | None = None,
        beam_inputs: Path | None = None, beam_incumbent: Path | None = None) -> dict:
    from casmi.isoformer.serve import score_packed

    metadata = json.loads((release / "omni.json").read_text())
    iso = metadata["isoformer"]
    if (iso["format"] != "casmi.isoformer.shared.v1" or iso["precision"] != "fp16"
            or metadata["precision"] != "fp16"):
        raise ValueError("the IsoFormer release needs the pinned shared FP16 format")
    use_library = bool(iso.get("requires_library"))
    if (beam_inputs is None) != (beam_incumbent is None):
        raise ValueError("beam shadow requires both an export and an incumbent ranking")
    if beam_inputs is not None:
        from casmi.absent.kaggle_beam import LIVE_FORMAT

        if iso.get("beam_shadow") != LIVE_FORMAT or not use_library:
            raise ValueError("beam shadow requires a staged served-only adapter and guarded live donors")
    if use_library:
        from casmi.isoformer.library_live import LIVE_LIBRARY_FORMAT, live_donor_width

        donor_width = live_donor_width(iso)
        if iso.get("live_library") != LIVE_LIBRARY_FORMAT or None in (
                query_store, reference_root, hybrid_hits, hybrid_queries, hybrid_manifest):
            raise ValueError("library-enabled IsoFormer requires signed live evidence and physical reference inputs")
    elif ("live_donor_width" in iso or
          any(path is not None for path in (query_store, reference_root, hybrid_hits, hybrid_queries,
                                           hybrid_manifest, counted_query_store))):
        raise ValueError("live reference inputs require a library-enabled release")
    checkpoint = release / iso["checkpoint"]
    backbone = release / iso.get("backbone", metadata["ckpt"])
    if checkpoint_digest(checkpoint)["sha256"] != iso["checkpoint_sha256"]:
        raise ValueError("staged IsoFormer checkpoint digest mismatch")
    if file_digest(backbone)["sha256"] != iso["backbone_sha256"]:
        raise ValueError("staged shared Omni backbone digest mismatch")
    proposals_table = pl.read_parquet(proposals)
    proposed = slate(proposals_table, pl.read_parquet(pack / "table.parquet", columns=[*KEYS, "ok"]), workers)
    if proposed.is_empty():
        raise ValueError("no readable IsoFormer candidates")
    nominees = output.with_name("iso-slate.parquet")
    proposed.write_parquet(nominees)

    project = (pack / "row_refs.npy").is_file()
    if use_library and not project:
        raise ValueError("live reference evidence requires retained nominee graph identities")
    if beam_inputs is not None:
        from casmi.absent.kaggle_beam import counted_generation, publish_live_inputs

        generation = counted_generation(pack)
    with (TemporaryDirectory(dir=pack, prefix="union-") if project else nullcontext(pack)) as directory:
        table = Path(directory)
        if project:
            materialize_nominees(pack, table, proposed, workers, drawings=proposals_table if use_library else None)
        with (TemporaryDirectory(dir=pack, prefix="iso-library-") if use_library else nullcontext()) as library:
            options, live_report = {}, {}
            if library is not None:
                from casmi.isoformer.library_live import build_live_library

                options, live_report = build_live_library(
                    table, nominees, proposals_table, query_store, reference_root, hybrid_hits, hybrid_queries,
                    Path(library) / "evidence", workers, hybrid_manifest=hybrid_manifest,
                    counted_query_path=counted_query_store, donor_width=donor_width,
                )
            configure_fp16()
            serve_extra = {}
            if "allow_tuned_backbone" in iso:
                if not isinstance(iso["allow_tuned_backbone"], bool):
                    raise ValueError("isoformer.allow_tuned_backbone must be a boolean")
                if iso["allow_tuned_backbone"]:
                    serve_extra["allow_tuned_backbone"] = True
            if "p_max_eval" in iso and iso["p_max_eval"] is not None:
                p_eval = iso["p_max_eval"]
                if isinstance(p_eval, bool) or not isinstance(p_eval, int) or p_eval <= 0:
                    raise ValueError("isoformer.p_max_eval must be a positive integer")
                serve_extra["p_max_eval"] = p_eval
            report = score_packed(checkpoint, table, output, slate=nominees, backbone=backbone,
                                  backbone_sha=iso["backbone_sha256"], max_units=1, workers=workers,
                                  compile_iso=torch.cuda.get_device_capability()[0] >= 8,
                                  **serve_extra, **options)
            if beam_inputs is not None:
                try:
                    report["beam_input_sha256"] = publish_live_inputs(
                        beam_inputs, pack, proposals_table, output, nominees, beam_incumbent, hybrid_queries,
                        query_store, reference_root, hybrid_manifest, options, generation,
                    )
                except (OSError, ValueError, pl.exceptions.PolarsError) as error:
                    print(f"C3 beam shadow export failed ({error!r})", flush=True)
            return report | ({"live_library": live_report} if live_report else {})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "proposals", "output", "release"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    for name in ("query-store", "reference-root", "hybrid-hits", "hybrid-queries", "hybrid-manifest",
                 "counted-query-store", "beam-inputs", "beam-incumbent"):
        ap.add_argument(f"--{name}", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    report = run(**vars(ap.parse_args()))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
