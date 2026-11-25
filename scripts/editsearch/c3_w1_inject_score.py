"""Project cached W1 graph prefixes and score the two arms under one admitted Stage 3 reader."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_feedback_verify import snapshot
from scripts.editsearch.c3_w1_inject import ID, NATIVE, K, open_stage

FORMAT = "c3-w1-beam-injection-score-v1"
APPROVAL = "isoformer-stage3-permutation-admission-v1"
FAILED_V2 = "39e867c654a4beda05a9495370a7cde86d9c7fed6ee892c83e75e688e2217fc8"
ARMS = ("control", "injected")
CEILING = .11
PRECISION = "native whole unchunked K128; no library sidecar or scalar candidate evidence"


def project_rows(base_store, beam_store, base: pl.DataFrame, extra: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    """Reuse a graph only if its physical drawing, formula and every packed byte agree."""
    from scripts.iso_unified.pack_w1 import same_record

    identity = ("ik14", "key", "formula")
    needed = extra.select(*identity, "row").unique()
    common = (base.select(*identity, packed="row").unique().join(needed, on=identity, validate="m:m")
              .sort("row", "packed"))
    lookup = {}
    for row, packed in common.select("row", "packed").iter_rows():
        if row not in lookup and same_record(base_store, packed, beam_store, row):
            lookup[row] = packed
    new = np.asarray(sorted(set(needed["row"].to_list()) - lookup.keys()), np.int64)
    lookup.update((int(row), i) for i, row in enumerate(new, len(base_store)))
    return pl.DataFrame({"row": list(lookup), "packed": list(lookup.values())},
                        schema={"row": pl.Int64, "packed": pl.Int64}), new


def pack(stage: Path, out: Path) -> dict:
    from casmi.e2s.kpack import PackedSpectra, PackedStore, rows_id
    from casmi.e2s.ktrain import KConfig, keys_of
    from casmi.omni.evaluate import count_basis
    from casmi.omni.startup import file_identity
    from scripts.iso_unified.pack_w1 import gather_graphs, same_acquisition
    from scripts.iso_unified.score import evidence_stamps
    from scripts.omni_np.edges import stage_missing

    meta, src = open_stage(stage)
    cfg = meta["config"]["paths"]
    graph_meta, base_meta = read_json(Path(cfg["graph"])), read_json(Path(cfg["evidence"]))
    baseline, beam = Path(cfg["base_build"]).parent, Path(cfg["graph"]).parent
    base_files = evidence_stamps(baseline)
    beam_files = {name: snapshot(beam / name) for name in ("packed", "spectra")}
    if base_meta["table_files"] != base_files or any(graph_meta["stores"][k] != v for k, v in beam_files.items()):
        raise ValueError("signed graph or physical acquisitions changed")
    count_meta = read_json(baseline / "count.json")
    adducts = tuple(count_meta["basis"]["adducts"])
    if list(adducts) != graph_meta["config"]["adducts"] or count_meta["basis"] != count_basis(baseline, adducts):
        raise ValueError("baseline count basis does not match beam acquisition normalization")
    base_edges = require_digest(baseline / "edges.npz", base_meta["edges"])
    bags, base, injected, extra = (pl.read_parquet(src[k]) for k in ("bags", "control", "injected", "added"))
    store, donor = (PackedStore(p / "packed") for p in (baseline, beam))
    spectrum, donor_spectrum = (PackedSpectra.load(p / "spectra") for p in (baseline, beam))
    touched = bags.join(extra.select("bag_id").unique(), on="bag_id", how="semi")
    scans = touched["spectra"].explode(empty_as_null=False).unique().to_numpy()
    if len(scans):
        spectrum.check(scans)
        donor_spectrum.check(scans)
        for scan in scans:
            same_acquisition(donor_spectrum, spectrum, int(scan), "beam")
    physical = pl.read_parquet(baseline / "table.parquet", columns=["ik14", "mkey", "formula", "row"]).rename({"mkey": "key"})
    lookup, new = project_rows(store, donor, physical, extra)
    suffix = (extra.join(lookup, on="row", validate="m:1", how="left", maintain_order="left")
              .drop("row").rename({"packed": "row"}))
    if suffix["row"].null_count():
        raise ValueError("an admitted beam drawing has no mapped physical graph")
    retained = injected.join(extra.select(ID), on=ID, how="anti", maintain_order="left")
    changed = pl.concat([retained, suffix.select(retained.columns)]).join(touched.select("bag_id"), on="bag_id", how="semi")
    changed = changed.sort("bag_id", "rank")
    with usage.Scope() as scope, _sealed_directory(out) as dest:
        table = dest / "table"
        table.mkdir()
        for name in ("spectra", "raw_peaks.npy"):
            (table / name).symlink_to((baseline / name).resolve())
        descriptors = pl.DataFrame({"source": ["beam"] * len(new), "source_row": new})
        authority = bytes.fromhex(meta["inputs"]["graph"]["sha256"])
        row_id = hashlib.sha256(rows_id(baseline / "packed").encode() + authority
                                + new.astype("<i8", copy=False).tobytes()).hexdigest()[:32]
        payload = gather_graphs(table / "packed", descriptors, {"beam": donor}, row_id, store)
        physical = pl.concat([base, suffix]).select("qid", "ik14", "row", "ok").unique()
        physical.sort("qid", "ik14").write_parquet(table / "table.parquet")
        bags.select("qid", "spectra").write_parquet(table / "queries.parquet")
        receipt.write(table / "build.json", {"rows_id": row_id, "stage": receipt.file_digest(stage / "injection.json")})
        for arm, rows, q in zip(ARMS, (base, changed), (bags, touched), strict=True):
            leaf = dest / arm
            leaf.mkdir()
            rows.select(NATIVE).write_parquet(leaf / "lists_s3.parquet")
            q.select("bag_id", "spectra").write_parquet(leaf / "bags.parquet")

        def keys(rows: pl.DataFrame) -> np.ndarray:
            terms = (rows.select("bag_id", "row").unique().join(bags.select("bag_id", "spectra"), on="bag_id")
                     .explode("spectra", empty_as_null=False).drop_nulls("spectra"))
            return np.unique(keys_of(terms["row"].to_numpy(), terms["spectra"].to_numpy()))

        all_keys, base_keys = keys(pl.concat([base, suffix])), keys(base)
        with np.load(base_edges, allow_pickle=False) as archived:
            old_keys, old_n = archived["keys"], archived["edges"]
            pos = np.searchsorted(all_keys, old_keys)
            pos = pos.clip(max=len(all_keys) - 1)
            keep = all_keys[pos] == old_keys
            if np.setdiff1d(base_keys, old_keys, assume_unique=True).size:
                raise ValueError("a cached control instance lost its registered edge count")
            cached = old_keys[keep]
            np.savez(dest / "inherited.npz", keys=cached, edges=old_n[keep],
                     widest=archived["widest"], hits=archived["hits"])
        missing = np.setdiff1d(all_keys, cached, assume_unique=True)
        np.save(dest / "missing.npy", missing, allow_pickle=False)
        count = stage_missing(dest, missing, PackedStore(table / "packed"), spectrum, KConfig(count_pairs=1_500_000))
        if base_files != evidence_stamps(baseline) or beam_files != {k: snapshot(beam / k) for k in beam_files}:
            raise ValueError("source evidence changed while staging the projection")
        files = ["table/build.json", "table/queries.parquet", "table/table.parquet", "inherited.npz", "missing.npy"]
        files += [f"{a}/{f}" for a in ARMS for f in ("bags.parquet", "lists_s3.parquet")]
        manifest = receipt.receipt({"stage": stage / "injection.json", "authority": baseline / "count.json"}, {
            "format": FORMAT, "adducts": adducts, "table_graph": snapshot(table / "packed"),
            "table_spectra": snapshot(table / "spectra"), "raw_peaks": file_identity(table / "raw_peaks.npy"),
            "counts": count, "packed_rows": len(new), "aliases": len(lookup) - len(new),
            "new_graph_bytes": payload, "all_pairs": len(all_keys), "missing_pairs": len(missing),
            "reused_pairs": len(cached), "usage": scope.report(),
        })
        manifest["outputs"] = {name: receipt.file_digest(dest / name) for name in files}
        manifest["file_identity"] = {name: file_identity(dest / name) for name in ("count-batches.npy", "count-ends.npy")
                                     if (dest / name).exists()}
        receipt.write(dest / "geometry.json", manifest)
    return {k: manifest["config"][k] for k in ("packed_rows", "aliases", "new_graph_bytes",
                                                "all_pairs", "missing_pairs", "reused_pairs")}


def admit(checkpoint: Path, approval: Path, report: Path) -> dict:
    """A stage owner must bind the passing NP500 gate to the compared checkpoint bytes."""
    proof = read_json(approval)
    gate = read_json(report)
    control = gate.get("perm_control", {})
    cap, mrr = control.get("gate_max_mrr"), control.get("perm_mrr25")
    if (proof.get("format") != APPROVAL or proof.get("panel") != "np500"
            or proof.get("policy") != "k64-table-perm" or proof.get("status") != "admitted"
            or proof.get("report") != receipt.file_digest(report) or gate.get("overall", {}).get("n") != 500
            or control.get("gate_passed") is not True or type(cap) not in (int, float) or not 0 < cap <= CEILING
            or type(mrr) not in (int, float) or not 0 <= mrr <= cap):
        raise ValueError("requires checkpoint-specific NP500 permutation admission at the registered cap")
    from casmi.isoformer.checkpoints import checkpoint_digest

    exact = checkpoint_digest(checkpoint)
    if exact["sha256"] == FAILED_V2 or proof.get("checkpoint") != exact:
        raise ValueError("checkpoint is the failed Stage 3 v2 release or differs from its signed gate")
    return exact


def _count(geometry: Path, meta: dict, out: Path) -> None:
    import torch

    from casmi.e2s.kpack import CountShape, RaggedShape
    from casmi.e2s.ktrain import count_pass
    from casmi.omni.evaluate import COUNT_HITS
    from casmi.omni.train import isotope_counter
    from scripts.omni_np.edges import CountInputs

    keys = np.load(geometry / "missing.npy", allow_pickle=False)
    with np.load(geometry / "inherited.npz", allow_pickle=False) as inherited:
        total, edges, widest = inherited["keys"], inherited["edges"], int(inherited["widest"])
        if int(inherited["hits"]) != COUNT_HITS:
            raise ValueError("inherited count matching cap changed")
    if len(keys):
        shape = CountShape(RaggedShape(**meta["config"]["counts"]["shape"]))
        loader = CountInputs(geometry, meta, workers=1)
        if int(loader.ends[-1]) != len(keys) or (np.diff(np.r_[0, loader.ends]) <= 0).any():
            raise ValueError("staged count batches address a different pair-key suffix")
        isotope = isotope_counter(torch.device("cuda"), tuple(meta["config"]["adducts"]))
        remainder, width = count_pass(shape, loader, len(keys), print, "beam-injection", lambda _: isotope)
        widest = max(widest, width)
        del loader
        total, edges = np.r_[total, keys], np.r_[edges, remainder]
        order = np.argsort(total)
        total, edges = total[order], edges[order]
    if widest > COUNT_HITS or (total[1:] <= total[:-1]).any() or len(total) != meta["config"]["all_pairs"]:
        raise ValueError("physical pairs are repeated, missing or exceed the registered count cap")
    np.savez(out, keys=total, edges=edges, widest=widest, hits=COUNT_HITS)


def _exact_scores(rows: pl.DataFrame, got: pl.DataFrame, bags: pl.DataFrame) -> pl.DataFrame:
    required = rows.select(ID)
    score = got.select(*ID, "score").cast(required.schema)
    # A scorer must return every physical drawing, even if a bag has no readable spectrum.
    if not score.select(ID).sort(ID).equals(required.sort(ID)):
        raise ValueError("native scores do not cover the exact unchunked candidate slate")
    checked = score.join(bags.select("bag_id", readable=pl.col("spectra").list.len() > 0),
                         on="bag_id", how="left", validate="m:1")
    if (checked["readable"].null_count()
            or not checked["score"].is_finite().fill_null(False).equals(checked["readable"])):
        raise ValueError("finite Stage 3 scores differ from precisely the readable candidate slate")
    return score


def run(stage: Path, geometry: Path, checkpoint: Path, approval: Path, gate: Path, units: int, out: Path) -> dict:
    import torch

    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.isoformer.checkpoints import load_checkpoint
    from casmi.isoformer.eval import _backbone_path, score_bags
    from casmi.omni.startup import file_identity

    exact = admit(checkpoint, approval, gate)
    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Stage 3 requires a scheduled CUDA job and gpuscope")
    open_stage(stage)
    proof = read_json(geometry / "geometry.json")
    cfg = proof["config"]
    if cfg["format"] != FORMAT or proof["inputs"]["stage"] != receipt.file_digest(stage / "injection.json"):
        raise ValueError("this graph projection belongs to another intervention")
    for f, digest in proof["outputs"].items():
        require_digest(geometry / f, digest)
    table = geometry / "table"
    if (cfg["table_graph"] != snapshot(table / "packed") or cfg["table_spectra"] != snapshot(table / "spectra")
            or cfg["raw_peaks"] != file_identity(table / "raw_peaks.npy")):
        raise ValueError("the physical graph or acquisition projection changed")
    state = load_checkpoint(checkpoint)
    model = state["model_config"]
    if not model.get("comparative") or not model.get("use_absent_head") or model.get("use_cand_ev"):
        raise ValueError("expected the candidate-evidence-free comparative Stage 3 architecture")
    ctx_k = int(model["ctx_k"])
    if not 0 < ctx_k < K or units < 1:
        raise ValueError("the checkpoint context does not fit an unchunked K128 list")
    backbone = _backbone_path(state)
    vocab = torch.load(backbone, map_location="cpu", mmap=True, weights_only=True)["omni"]["adducts"]
    if tuple(vocab) != tuple(cfg["adducts"]):
        raise ValueError("the admitted backbone and the count geometry use different adducts")
    backbone_digest = receipt.file_digest(backbone)
    del state
    use_expandable_segments()
    use_blocking_sync()
    with usage.Scope() as scope, _sealed_directory(out) as dest:
        ready = dest / "table"
        ready.mkdir()
        for f in table.iterdir():
            (ready / f.name).symlink_to(f.resolve())
        _count(geometry, proof, ready / "edges.npz")
        for arm in ARMS:
            result = dest / f"{arm}.parquet"
            native = geometry / arm
            score_bags(checkpoint, native, {"default": ready}, result, cands=K, ctx_k=ctx_k, max_units=units)
            _exact_scores(pl.read_parquet(native / "lists_s3.parquet"), pl.read_parquet(result),
                          pl.read_parquet(native / "bags.parquet"))
        if exact != receipt.file_digest(checkpoint) or backbone_digest != receipt.file_digest(backbone):
            raise ValueError("checkpoint or backbone changed during comparison")
        meta = receipt.receipt({"stage": stage / "injection.json", "geometry": geometry / "geometry.json",
                                "approval": approval, "gate": gate, "checkpoint": checkpoint, "backbone": backbone}, {
            "format": FORMAT, "checkpoint": exact, "cap": K, "ctx_k": ctx_k, "units": units, "read": PRECISION,
            "approval_path": approval.resolve(), "gate_path": gate.resolve(), "checkpoint_path": checkpoint.resolve(),
            "geometry_path": (geometry / "geometry.json").resolve(),
            "usage": scope.report(),
        })
        meta["outputs"] = {f"{arm}.parquet": receipt.file_digest(dest / f"{arm}.parquet") for arm in ARMS}
        receipt.write(dest / "scores.json", meta)
    return meta["config"]


def open_scores(out: Path, stage: Path, bags: pl.DataFrame, base: pl.DataFrame,
                mixed: pl.DataFrame, added: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    meta = read_json(out / "scores.json")
    cfg = meta["config"]
    if (cfg["format"] != FORMAT or cfg["cap"] != K or cfg["read"] != PRECISION
            or meta["inputs"]["stage"] != receipt.file_digest(stage / "injection.json")):
        raise ValueError("scores do not address the signed fixed-budget comparison")
    geometry = require_digest(Path(cfg["geometry_path"]), meta["inputs"]["geometry"])
    if read_json(geometry)["inputs"]["stage"] != meta["inputs"]["stage"]:
        raise ValueError("scores refer to graph geometry from another intervention")
    approval = require_digest(Path(cfg["approval_path"]), meta["inputs"]["approval"])
    gate = require_digest(Path(cfg["gate_path"]), meta["inputs"]["gate"])
    checkpoint = require_digest(Path(cfg["checkpoint_path"]), meta["inputs"]["checkpoint"])
    if admit(checkpoint, approval, gate) != cfg["checkpoint"]:
        raise ValueError("the paired score receipt no longer binds its admitted checkpoint")
    touched = bags.join(added.select("bag_id").unique(), on="bag_id", how="semi")
    target = mixed.join(touched.select("bag_id"), on="bag_id", how="semi")
    control, injected = (
        _exact_scores(rows, pl.read_parquet(require_digest(out / f"{arm}.parquet", meta["outputs"][f"{arm}.parquet"])), q)
        for arm, rows, q in zip(ARMS, (base, target), (bags, touched), strict=True)
    )
    unchanged = control.join(touched.select("bag_id"), on="bag_id", how="anti")
    return control, pl.concat([unchanged, injected])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_subparsers(dest="phase", required=True)
    prep = tasks.add_parser("pack")
    score = tasks.add_parser("score")
    for cmd in (prep, score):
        cmd.add_argument("--stage", required=True, type=Path)
        cmd.add_argument("--out", required=True, type=Path)
    for name in ("geometry", "checkpoint", "approval", "gate"):
        score.add_argument(f"--{name}", required=True, type=Path)
    score.add_argument("--units", type=int, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = (pack(a.stage.resolve(), a.out.resolve()) if a.phase == "pack"
              else run(a.stage, a.geometry, a.checkpoint, a.approval, a.gate, a.units, a.out))
    print(result, flush=True)


if __name__ == "__main__":
    main()
