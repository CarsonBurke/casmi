"""Admit and score the new strict W1 proposals at their true K16 width."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.c3_rerank import exposure, native, pool, w1
from scripts.c3_rerank.score import bind_scores, checked_packs, read
from scripts.editsearch.c3_evolve import _sealed_directory

FORMAT = "c3-w1-widen-exposure-v1"
PRIOR = Path("tmp/c3_rerank_20261126/exposure.json")
GATE = Path("tmp/c3_w1_absent_replay_20261125/gate")
WIDTH = 16
N_ROUTE = 822
ROUTE_START, ROUTE_END = 551, 1375
READERS = ("omni", "e2e")
WEIGHTS = {"omni": exposure.OMNI, "e2e": exposure.E2E}


def request_roster(data: Path, root: Path, files: exposure.Inputs, parent: dict) -> pl.DataFrame:
    source = root / "pool"
    seal = files.read("pool", source / "pool.json")
    if seal["config"]["format"] != "frozen-c3-proposals-v1":
        raise ValueError("expected a signed generated proposal pool")
    plan = files.read("writer_plan", root / "plan/requests.json", seal["inputs"]["plan"])
    if plan["config"]["format"] != "w1-score-only-suffix-v1" or plan["config"]["strict_requests"] != N_ROUTE:
        raise ValueError("the generated pool was prepared from another writer request plan")
    got = pl.read_parquet(files.bind("queries", source / "queries.parquet", seal["outputs"]["queries.parquet"]))
    rows = pl.read_parquet(files.bind("candidates", source / "pool.parquet", seal["outputs"]["pool.parquet"]))
    if len(got) != N_ROUTE or set(got["panel"]) != {"w1"} or set(rows["panel"]) != {"w1"}:
        raise ValueError("new scorer pool must bind the complete strict W1 suffix")
    rows, queries = native.panel_inputs(rows, got, "w1")
    if rows["writer_rank"].max() > WIDTH or not rows.select(
        (pl.col("writer_rank") == pl.col("key").cum_count().over("qid")).all()
    ).item():
        raise ValueError("native read requires a contiguous distinct-key prefix capped at 16")

    placement = files.read("w1_placement", data / pool.W1 / "oof_final/report.json", parent["w1_placement"])
    strict = pl.read_parquet(files.bind("w1_labels", data / w1.LABELS, placement["inputs"]["labels"]),
                             columns=["qid", "truth_key", "guarded"]).filter("guarded").drop("guarded").cast({"qid": pl.UInt32})
    if len(strict) != 2736 or strict["qid"].is_duplicated().any():
        raise ValueError("expected exactly 2,736 strict W1 queries")
    features = files.read("w1_features", data / pool.W1 / "oof_features/features.json", parent["w1_features"])
    gate = files.read("gate", data / GATE / "gate.json", features["inputs"]["gate"])
    if gate["config"]["format"] != "c3-w1-baseline-absence-gate-v1" or gate["config"]["label_free"] is not True:
        raise ValueError("W1 widening requires the pre-injection label-free router")
    gate_rows = gate["outputs"]["queries.parquet"]
    if gate_rows != features["inputs"]["gate_rows"]:
        raise ValueError("the widened request universe changed the original signed router scores")
    routes = pl.read_parquet(files.bind("gate_rows", data / GATE / "queries.parquet", gate_rows)).select(
        pl.col("qid").cast(pl.UInt32), "p_absent",
    )
    if len(routes) != 2750 or routes["qid"].is_duplicated().any():
        raise ValueError("expected the complete label-free W1 router")
    finite = routes.filter(pl.col("p_absent").is_finite())
    if len(finite) != 2749:
        raise ValueError("W1 router finite support changed")
    expected = (finite.sort(["p_absent", "qid"], descending=[True, False])
                .with_row_index("route_rank", offset=1)
                .filter(pl.col("route_rank").is_between(ROUTE_START, ROUTE_END))
                .join(strict, on="qid", how="inner", validate="1:1"))
    cols = ["qid", "route_rank", "p_absent"]
    observed = got.select(cols).sort("qid")
    if len(expected) != N_ROUTE or not observed.equals(expected.select(cols).cast(observed.schema).sort("qid")):
        raise ValueError("observed requests differ from the frozen strict W1 router suffix")

    split = pl.read_parquet(files.bind("w1_split", data / "splits/queries.parquet", parent["w1_split"]),
                            columns=["mol_id", "key", "spectra"]).with_row_index("qid")
    writer = data / pool.WRITER
    scan_map = pl.read_parquet(files.bind("writer_map", writer / "spectra.parquet", parent["writer_map"]),
                               columns=["spec_id"]).to_series().to_numpy()
    guard = files.read("writer_fit_guard", writer / "fit_guard.json", plan["inputs"]["fit_guard"])
    queries_digest = guard["overlays"]["queries.parquet"]
    if queries_digest != plan["inputs"]["writer_acquisitions"] or files.digests["writer_map"] != plan["inputs"]["writer_scan_ids"]:
        raise ValueError("native scoring and writer decoding refer to different guarded acquisition ledgers")
    writer_q = pl.read_parquet(files.bind("writer_queries", writer / "queries.parquet", queries_digest),
                               columns=["set", "mol_id", "spectra"]).filter(set="eval").cast({"mol_id": split.schema["mol_id"]})
    selected = (
        expected.select("qid", "truth_key").join(
            split.rename({"spectra": "split_scans"}), on="qid", how="left", validate="1:1",
            maintain_order="left",
        )
        .join(writer_q.drop("set").rename({"spectra": "writer_scans"}), on="mol_id", how="left",
              validate="m:1", maintain_order="left")
        .join(queries.cast({"qid": pl.UInt32}), on="qid", how="left", validate="1:1", maintain_order="left")
    )
    if (any(selected.null_count().row(0)) or selected["truth_key"].n_unique() != N_ROUTE
            or not selected["key"].equals(selected["truth_key"])):
        raise ValueError("suffix query does not address the exact W1 split key and writer owner")

    raw_meta = files.bind("spectrum_meta", data / pool.RAW["w1"] / "meta.parquet", parent["fwd_corpus_meta"])
    owners = pl.read_parquet(raw_meta, columns=["mol_id"]).to_series().to_numpy()
    for mol, split_scans, writer_scans, raw in selected.select("mol_id", "split_scans", "writer_scans", "spectra").iter_rows():
        ix = np.asarray(writer_scans[:pool.NSCANS], dtype=np.int64)
        if not len(ix) or (ix < 0).any() or (ix >= len(scan_map)).any():
            raise ValueError("writer acquisition prefix falls outside its signed spectrum crosswalk")
        physical = scan_map[ix]
        if (physical.tolist() != raw or len(set(raw)) != len(raw) or not set(raw).issubset(split_scans)
                or (physical < 0).any() or (physical >= len(owners)).any() or not np.all(owners[physical] == mol)):
            raise ValueError("W1 widened acquisition differs from the signed writer and corpus owner")
    return selected.select("qid", "truth_key", "spectra")


def admit(data: Path, root: Path, prior: Path) -> dict:
    files = exposure.Inputs()
    previous = files.read("prior_reader_admission", prior)
    if (previous["config"]["format"] != exposure.FORMAT
            or any("w1" not in previous["config"]["qualified"][reader] for reader in READERS)):
        raise ValueError("expected the preceding fixed reader evidence and W1 admission")
    parents = previous["inputs"]
    with usage.Scope() as measuring:
        requests = request_roster(data, root, files, parents)
        for reader, weight in WEIGHTS.items():
            path = files.bind(reader, data.parent / weight, parents[reader])
            if files.digests[reader]["sha256"] != exposure.CHECKPOINTS[reader]:
                raise ValueError(f"unexpected fixed {reader} checkpoint: {path}")
        omni_result = files.read("omni_result", (data.parent / WEIGHTS["omni"]).with_name("result.json"),
                                 parents["omni_result"])
        e2e_result = files.read("e2e_result", (data.parent / WEIGHTS["e2e"]).with_name("result.json"),
                                parents["e2e_result"])
        blocked, outer, copy_veto, positive, rivals, _ = exposure.omni_evidence(data, files, omni_result)
        e2e_fit, e2e_val, e2e_scans, donor_rows = exposure.e2e_evidence(data, files, e2e_result, copy_veto)
        for name in (files.digests.keys() & parents.keys()) - {"pool", "queries", "candidates"}:
            if files.digests[name] != parents[name]:
                raise ValueError(f"reader exposure authority changed: {name}")

        keys = requests["truth_key"]
        scans = requests["spectra"].explode(empty_as_null=False).to_numpy()
        counts = {
            "outside_v4_blocked_keys": int((~keys.is_in(blocked.implode())).sum()),
            "outside_v4_outer_keys": int((~keys.is_in(outer.implode())).sum()),
            "v4_positive_truth_keys": int(keys.is_in(positive.implode()).sum()),
            "v4_rival_truth_keys": int(keys.is_in(rivals.implode()).sum()),
            "missing_v4_copy_veto": int((~np.isin(scans, copy_veto)).sum()),
            "e2e_fit_truth_keys": int(keys.is_in(e2e_fit.implode()).sum()),
            "e2e_internal_validation_truth_keys": int(keys.is_in(e2e_val.implode()).sum()),
            "e2e_direct_fit_acquisitions": int(np.isin(scans, e2e_scans).sum()),
        }
        exposure.assert_zero(counts, "widened strict W1 native reads")
        proof = {
            "config": {"format": FORMAT, "queries": len(requests), "acquisitions": len(scans), "width": WIDTH,
                       "raw_routes": [ROUTE_START, ROUTE_END], "qualified": {reader: ["w1"] for reader in READERS},
                       "overlap": counts, "e2e_unvetoed_fit_donor_rows": donor_rows, "scope": measuring.report()},
            "inputs": files.digests, "source": receipt.source_digests(), "versions": receipt.versions(),
        }
    receipt.write(root / "exposure.json", proof)
    return proof


def prepare(data: Path, root: Path, prior: Path) -> None:
    data = data.resolve()
    proof = admit(data, root, prior)
    print(json.dumps(proof["config"], indent=2), flush=True)
    table = root / "native/w1"
    stats = native.pack(root / "pool", "w1", data / pool.RAW["w1"], table, fp=True)
    print(json.dumps(stats, indent=2), flush=True)


def score(data: Path, root: Path) -> None:
    import torch

    from casmi.cuda_graph import use_expandable_segments
    from casmi.isoformer.eval import score_bags
    from casmi.omni.evaluate import Read
    from casmi.omni.evaluate import score as omni_score

    use_expandable_segments()
    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("widened C3 scoring requires the scheduled CUDA lease")
    data = data.resolve()
    admission = root / "exposure.json"
    admitted = read(admission)
    roster = root / "pool/pool.json"
    if (admitted["config"]["format"] != FORMAT or admitted["config"]["queries"] != N_ROUTE
            or admitted["config"]["width"] != WIDTH or receipt.file_digest(roster) != admitted["inputs"]["pool"]):
        raise ValueError("widened C3 score inputs differ from the exact exposure-audited pool")
    exposure.assert_zero(admitted["config"]["overlap"], "widened strict W1 native reads")
    weights = {reader: data.parent / path for reader, path in WEIGHTS.items()}
    for name, weight in weights.items():
        if ("w1" not in admitted["config"]["qualified"][name]
                or receipt.file_digest(weight) != admitted["inputs"][name]):
            raise ValueError(f"{name} is not admitted on the widened W1 roster")
    packed = checked_packs(root / "native", ("w1",), read(roster), "e2e")["w1"]
    stamp = packed / "native.json"
    checked = read(stamp)
    if checked["inputs"]["pool_manifest"] != admitted["inputs"]["pool"]:
        raise ValueError("native prep and exposure admission use different frozen proposal manifests")
    fp = packed / "fp"
    for name, digest in read(fp / "manifest.json")["outputs"].items():
        if receipt.file_digest(fp / name) != digest:
            raise ValueError(f"native CountFP sidecar changed: {name}")
    names = ["qid", "ik14", "key"]
    candidates = root / "pool/pool.parquet"
    if receipt.file_digest(candidates) != admitted["inputs"]["candidates"]:
        raise ValueError("frozen physical spellings changed after reader admission")
    spellings = pl.read_parquet(candidates, columns=[*names, "smiles"])
    table = pl.read_parquet(packed / "table.parquet", columns=[*names, "ok"]).join(
        spellings, on=names, how="left", validate="1:1", maintain_order="left",
    )
    if len(table) != len(spellings) or table["smiles"].null_count():
        raise ValueError("native W1 pack changed its generated candidate roster")

    out = root / "scores"
    times, measures = {}, {}
    with _sealed_directory(out) as stage, usage.Scope() as scope:
        start = time.monotonic()
        native.count(packed, weights["omni"])
        times["count"] = time.monotonic() - start
        start = time.monotonic()
        omni_score([packed], [Read.parse(f"widen_omni={weights['omni']}@fp16")])
        torch.cuda.synchronize()
        times["omni"] = time.monotonic() - start
        start = time.monotonic()
        raw_e2e = stage / "e2e-raw.parquet"
        score_bags(weights["e2e"], packed, {"default": packed}, raw_e2e,
                   cands=WIDTH, ctx_k=WIDTH, max_units=1, fp_map={"default": fp})
        torch.cuda.synchronize()
        times["e2e"] = time.monotonic() - start
        for reader, raw in (("omni", packed / "scores/widen_omni.parquet"), ("e2e", raw_e2e)):
            frame = bind_scores(pl.read_parquet(raw), table, ("score",))
            finite = frame["score"].is_finite().fill_null(False)
            if not finite.equals(frame["ok"]):
                raise ValueError(f"{reader} did not cover exactly the readable physical K16 candidates")
            frame.select(*w1.ID, pl.col("score").alias(reader)).write_parquet(stage / f"{reader}.parquet")
            measures[reader] = {"rows": len(frame), "finite": int(finite.sum()), "raw": receipt.file_digest(raw)}
        device = torch.cuda.get_device_properties(0)
        proof = receipt.receipt({"admission": admission, "pool": roster, "candidates": candidates,
                                 "native": stamp, "count": packed / "count.json"} | weights, {
            "format": "c3-w1-widen-scores-v1", "width": WIDTH, "queries": N_ROUTE, "readers": measures,
            "times_s": times, "usage": scope.report(), "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "device": device.name, "capability": [device.major, device.minor],
            "omni_precision": "fp16", "e2e_library": "none",
        })
        proof["outputs"] = {p.name: receipt.file_digest(p) for p in stage.iterdir() if p.is_file()}
        receipt.write(stage / "scores.json", proof)
    print(json.dumps(proof["config"], indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    for name in ("prepare", "score"):
        phase = sub.add_parser(name)
        phase.add_argument("--root", type=Path, required=True)
        phase.add_argument("--data", type=Path, default=Path("data"))
        if name == "prepare":
            phase.add_argument("--prior", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.data, args.root, args.prior or args.data / PRIOR)
    else:
        score(args.data, args.root)


if __name__ == "__main__":
    main()
