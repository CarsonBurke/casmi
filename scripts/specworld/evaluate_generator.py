"""Blind SpecWorld samples, V4 training rollouts and exact bounded-edit comparison.

Sample on an admitted GPU with `sample`. Run the structural comparison on an
admitted CPU with `novelty`. Truths are joined only to the frozen draw ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from casmi import receipt, usage
from casmi.aligned.specrefine.eval import paired_difference
from casmi.compile_cache import grant
from casmi.forward.refit import signed
from casmi.spectra import SpectrumStore
from casmi.specworld.contracts import SpecAnalogBatch
from casmi.specworld.data import check_unsealed
from scripts.aligned.stage1_guided_decode import NP500_SPECTRA
from scripts.specworld.train_editor import PANELS, PREFIXES, blind_panel, blind_truth
from scripts.specworld.train_stage1 import spectrum_arrays, to_cuda

FORMAT = "casmi-specworld-generator-rollouts-v1"
LEDGER = "generator-rollouts.parquet"
STAMP = "generator-rollout-receipt.json"
EDITOR_PREPARATION = Path("data/tmp/specworld_generator_20261127/prepared/prepare.json")
TRAIN_SPLITS = ("fit", "source-calibration")
SCAFFOLD_ARCHIVE = Path("data/tmp/aligned_20261116/agents/novel-eval/corpus_murcko.parquet")
SCAFFOLD_ARCHIVE_DIGEST = {
    "sha256": "8026c25cd8a1abf0779109b38fd71958f909839813bc1b74233c179b672a453b",
    "bytes": 2859984,
}
REPRESENTATIVES = Path("data/corpus/structures.parquet")
SCHEMA = {
    "split": pl.String, "qid": pl.Int64, "draw": pl.UInt16,
    "ik14": pl.String, "key": pl.String, "valid": pl.Boolean, "issued": pl.Boolean,
    "smiles": pl.String, "formula": pl.String,
}


@dataclass(frozen=True)
class Query:
    qid: int
    scans: tuple[int, ...]
    formulas: tuple[str, ...]


def _storage_inputs(store: SpectrumStore) -> list[Path]:
    return [store.path / name for name in ("meta.parquet", "adducts.txt", "peak_off.npy", "mz.npy", "intensity.npy", "ce.npy")]


def _take_training(roles: pl.DataFrame, split: str, count: int, seed: int) -> pl.DataFrame:
    rows = roles.filter(pl.col("split") == split).sort("qid")
    if count and count < rows.height:
        selected = np.sort(np.random.default_rng(seed).choice(rows.height, count, replace=False))
        rows = rows[selected]
    if rows.is_empty():
        raise ValueError(f"empty signed generator {split} roster")
    return rows



def _judge_training_rows(path: Path, roles: pl.DataFrame, split: str):
    """Use the exact downstream query IDs and remove its signed catalogue rows."""
    from scripts.specworld.train_judge import FORMAT as JUDGE_FORMAT

    plan = json.loads(path.read_text())
    if plan.get("format") != JUDGE_FORMAT:
        raise ValueError("expected a signed SpecWorld judge plan")
    entries = plan["splits"][split]
    files = {
        name: signed(check_unsealed(Path(entries[name]["path"])), entries[name]["digest"])
        for name in ("queries", "candidates")
    }
    query = pl.read_parquet(files["queries"], columns=["qid", "owner", "scans", "truth_key"]).cast(
        {"qid": pl.Int64, "owner": pl.Int64, "scans": pl.List(pl.Int64)},
    )
    signed_owners = roles.filter(pl.col("split") == split).select(
        "owner", "formula", "key", pl.col("scans").alias("signed_scans"),
    )
    joined = query.join(signed_owners, on="owner", how="left", validate="m:1")
    if (joined.is_empty() or joined["qid"].n_unique() != joined.height or any(joined.null_count().row(0))
            or joined.filter(
                (pl.col("key") != pl.col("truth_key"))
                | (pl.col("scans").list.len() == 0)
                | (pl.col("scans").list.set_difference("signed_scans").list.len() > 0)
            ).height):
        raise ValueError(f"{split}: judge queries do not address the corresponding V4 generator role")
    candidates = pl.scan_parquet(files["candidates"]).filter("from_db").select("qid", "key").collect()
    incumbent = defaultdict(set)
    for qid, key in candidates.iter_rows():
        incumbent[qid].add(key)
    return joined.drop("truth_key", "signed_scans").with_columns(split=pl.lit(split)).sort("qid"), incumbent, files


def _rows(split, queries, rollout, cap, blocked, incumbent=None):
    for query, keys, ik14, smiles, slots in zip(
        queries, rollout.keys, rollout.ik14, rollout.smiles, rollout.formula_ids, strict=True,
    ):
        seen = set()
        for draw, (key, ik, drawing, slot) in enumerate(zip(keys, ik14, smiles, slots, strict=True)):
            valid = bool(query.scans and key and ik and drawing)
            if valid and (len(key) != 14 or len(ik) != 14 or not 0 <= slot < len(query.formulas)):
                raise ValueError(f"{split}/{query.qid}/{draw}: malformed chemical identity or formula slot")
            issued = (
                valid and key not in blocked and key not in seen and len(seen) < cap
                and (incumbent is None or key not in incumbent.get(query.qid, ()))
            )
            if issued:
                seen.add(key)
            yield (
                split, query.qid, draw, ik if valid else None, key if valid else None, valid, issued,
                drawing if valid else None, query.formulas[slot] if 0 <= slot < len(query.formulas) else None,
            )


def _sample_split(writer, generator, trunk, payload, store, split, queries, args,
                  blocked=frozenset(), incumbent=None, *, condition=None):
    timings = []
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    # Warm the full batch path on an independent random tape.
    warm = queries[:args.batch_size]
    warm_rng = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    encoding_start = torch.cuda.Event(enable_timing=True)
    encoded = torch.cuda.Event(enable_timing=True)

    def compute(batch, random, record):
        spectra = spectrum_arrays(
            store, [q.scans for q in batch], payload["adduct_vocab"],
            max_scans=payload["max_scans"], max_peaks=payload["max_peaks"],
        )
        inputs = SpecAnalogBatch(*to_cuda(spectra))
        if record:
            encoding_start.record()
        menus = [q.formulas for q in batch]
        spec, kwargs = (trunk(inputs), {}) if condition is None else condition(trunk, inputs, menus)
        if record:
            encoded.record()
        began = time.perf_counter()
        rollout = generator.sample(spec, menus, draws=max(PREFIXES), generator=random, **kwargs)
        return rollout, (time.perf_counter() - began) * 1000

    compute(warm, warm_rng, False)
    torch.cuda.synchronize()
    for batch in batched(queries, args.batch_size):
        start = time.perf_counter()
        rollout, generator_ms = compute(batch, rng, True)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - start) * 1000
        timings.append((len(batch), wall_ms, encoding_start.elapsed_time(encoded), generator_ms))
        rows = pl.DataFrame(
            list(_rows(split, batch, rollout, args.issue_cap, blocked, incumbent)), schema=SCHEMA, orient="row",
        )
        if rows.height != len(batch) * max(PREFIXES):
            raise ValueError("generator did not preserve the registered draw count")
        writer.write_table(rows.to_arrow())
    width, wall, spectrum, decoder = np.asarray(timings).T
    return {
        "warm_query_mean_ms": float(wall.sum() / width.sum()),
        "warm_batch_p95_ms_per_query": float(np.quantile(wall / width, .95)),
        "trunk_cuda_mean_ms_per_query": float(spectrum.sum() / width.sum()),
        "generator_call_mean_ms_per_query": float(decoder.sum() / width.sum()),
        "warm_wall_s": float(wall.sum() / 1000),
        "queries": len(queries),
    }


def _read_panels(path, seed):
    rng = np.random.default_rng(seed)
    metrics, labels = {}, {}
    ledger = pl.scan_parquet(path)
    for panel in PANELS:
        _, prefix, label_path, _ = blind_panel(panel)
        labels[f"{panel}_labels"] = label_path
        identifiers = prefix["qid"].cast(pl.Int64)
        truth = blind_truth(panel, label_path, identifiers)
        keys = ledger.filter(split=panel).select("qid", "draw", "key", "issued").sort("qid", "draw").collect()
        expected = identifiers.to_numpy()
        if keys.height != len(expected) * max(PREFIXES) or not np.array_equal(
            keys["qid"].to_numpy(), np.repeat(expected, max(PREFIXES)),
        ):
            raise ValueError(f"{panel}: panel query order differs from the frozen ledger")
        raw = np.asarray(keys["key"].fill_null("").to_list(), dtype="U14").reshape(-1, max(PREFIXES))
        issued = keys["issued"].to_numpy().reshape(raw.shape)
        matches = raw == truth[:, None]
        row_metrics = {"n": len(expected)}
        for cap in PREFIXES:
            picked = raw[:, :cap]
            row_metrics[f"recall_{cap}"] = paired_difference(
                prefix[f"recall_{cap}"].to_numpy(), matches[:, :cap].any(-1), rng,
            )
            row_metrics[f"recall_{cap}"]["exact_hits"] = int(matches[:, :cap].any(-1).sum())
            row_metrics[f"valid_exact_formula_{cap}"] = float((picked != "").mean())
            row_metrics[f"mean_unique_valid_{cap}"] = float(np.mean([len(set(row) - {""}) for row in picked]))
        row_metrics["issued_exact_hits"] = int((issued & matches).any(-1).sum())
        row_metrics["mean_unique_issued"] = float(issued.sum(-1).mean())
        metrics[panel] = row_metrics
    return metrics, labels


def sample(args, scope):
    from scripts.specworld.physics_data import V4_CORPUS
    from scripts.specworld.train_generator import open_checkpoint, open_data

    path = check_unsealed(args.checkpoint)
    digest = receipt.file_digest(path)
    train_path = check_unsealed(path.with_name("train.json"))
    fit = json.loads(train_path.read_text())
    if fit["outputs"]["generator_checkpoint"] != digest:
        raise ValueError("generator checkpoint differs from the signed fit")
    if args.require_plateau and fit.get("plateau_reached") is not True:
        raise ValueError("signed training report has not reached the held-loss plateau")
    generator, trunk, payload = open_checkpoint(path)
    data = open_data()
    if payload["fit_binding"] != data.binding:
        raise ValueError("live V4 corpus and generator training roles differ")
    raw = data.source.raw
    np500 = SpectrumStore(check_unsealed(NP500_SPECTRA))
    manifest = signed(V4_CORPUS / "manifest.json", data.source.binding["corpus"])
    blocked_name = "blocked-keys.parquet"
    blocked_path = signed(V4_CORPUS / blocked_name, json.loads(manifest.read_text())["outputs"][blocked_name])
    blocked = frozenset(pl.read_parquet(blocked_path, columns=["metric_key"])["metric_key"])
    args.out.mkdir(parents=True, exist_ok=False)
    input_paths = {
        "generator_checkpoint": path, "generator_fit": train_path, "v4_corpus": manifest,
        "blocked_keys": blocked_path, "corpus_peaks": _storage_inputs(raw), "np500_peaks": _storage_inputs(np500),
        "blind_provider": Path(__file__).with_name("train_editor.py"),
    }
    judge_plan = check_unsealed(args.judge_plan) if args.judge_plan is not None else None
    if judge_plan is not None:
        input_paths["judge_plan"] = judge_plan
    result, selected_roles = {}, []
    ledger = args.out / LEDGER
    schema = pl.DataFrame(schema=SCHEMA).to_arrow().schema
    with pq.ParquetWriter(ledger, schema, compression="zstd") as writer, torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    ):
        for panel in PANELS:
            rows, _, _, inputs = blind_panel(panel)
            input_paths.update({f"{panel}_{role}": location for role, location in inputs.items()})
            queries = [Query(q.qid, q.scans, q.formulas) for q in rows]
            result[panel] = _sample_split(
                writer, generator, trunk, payload, np500 if panel == "np500" else raw, panel, queries, args,
            )
            print(json.dumps({panel: result[panel]}), flush=True)
        for split, count in zip(TRAIN_SPLITS, (args.fit_queries, args.calibration_queries), strict=True):
            incumbent = None
            if judge_plan is None:
                rows = _take_training(data.roles, split, count, args.seed)
            else:
                rows, incumbent, files = _judge_training_rows(judge_plan, data.roles, split)
                input_paths.update({f"{split}_judge_{name}": file for name, file in files.items()})
            rows = rows.with_columns(pl.col("scans").list.head(payload["max_scans"]))
            selected_roles.append(rows)
            queries = [Query(q, tuple(s), (f,)) for q, s, f in rows.select("qid", "scans", "formula").iter_rows()]
            result[split] = _sample_split(writer, generator, trunk, payload, raw, split, queries, args, blocked, incumbent)
            print(json.dumps({split: result[split]}), flush=True)
    config = {
        "format": FORMAT, "draws": max(PREFIXES), "issue_cap": args.issue_cap,
        "seed": args.seed, "batch_size": args.batch_size, "fit_binding": payload["fit_binding"],
        "max_scans": payload["max_scans"], "max_peaks_per_scan": payload["max_peaks"],
        "fit_queries": len(selected_roles[0]), "calibration_queries": len(selected_roles[1]),
        "deduplicated_against_judge_catalogue": judge_plan is not None,
    }
    _write_rollouts(args, scope, ledger, selected_roles, result, input_paths, config, {"generator_checkpoint": digest})


def _write_rollouts(args, scope, ledger, selected_roles, result, input_paths, config, pinned):
    role_path = args.out / "training-queries.parquet"
    pl.concat(selected_roles).write_parquet(role_path)
    stamp = receipt.receipt(input_paths, config)
    if any(stamp["inputs"][name] != digest for name, digest in pinned.items()):
        raise ValueError("bound rollout input changed during sampling")
    stamp["outputs"] = {
        "generator_rollouts": receipt.file_digest(ledger), "training_queries": receipt.file_digest(role_path),
    }
    receipt.write(args.out / STAMP, stamp)
    metrics, labels = _read_panels(ledger, args.seed)
    truth_keys = pl.scan_parquet(role_path).select("split", "qid", truth_key=pl.col("key"))
    training = (
        pl.scan_parquet(ledger).filter(pl.col("split").is_in(TRAIN_SPLITS))
        .join(truth_keys, on=["split", "qid"], how="inner", validate="m:1")
        .with_columns(exact=pl.col("key").eq(pl.col("truth_key")).fill_null(False))
        .group_by("split").agg(
            queries=pl.col("qid").n_unique(), attempts=pl.len(),
            valid=pl.col("valid").sum(), issued=pl.col("issued").sum(),
            queries_with_issued=pl.col("qid").filter(pl.col("issued")).n_unique(),
            issued_exact=pl.col("qid").filter(pl.col("issued") & pl.col("exact")).n_unique(),
        ).sort("split").collect(engine="streaming").to_dicts()
    )
    report = receipt.receipt({"blind_rollouts": args.out / STAMP, **labels}, {"seed": args.seed}) | {
        "blind_metrics": metrics, "training_rollouts": training, "timing": result, "gpu": torch.cuda.get_device_name(),
        "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30, "usage": scope.report(),
    }
    print(json.dumps(metrics, indent=2), flush=True)
    receipt.write(args.out / "blind-report.json", report)


def _editor_reference(args, generator_proof):
    path = check_unsealed(args.editor_menu)
    prepared = json.loads(path.read_text())
    if prepared["format"] != "casmi-specworld-generator-data-v1" or any(
        generator_proof["config"]["fit_binding"].get(role) != digest
        for role, digest in prepared["fit_binding"].items()
    ):
        raise ValueError("the bounded editor and generator must use the same signed V4 corpus")
    menu, drawings = (
        signed(check_unsealed(Path(entry["path"])), entry["digest"])
        for entry in (prepared["outputs"]["menus"], prepared["inputs"]["drawings"])
    )
    reference = pl.scan_parquet(menu).filter(pl.col("panel").is_in(list(PANELS))).select(
        "panel", "qid", "formulas", "scans", "seed_rows", "seed_keys",
        pl.col("actions").list.eval(pl.element().struct.field("key")).alias("action_keys"),
    ).collect()
    rows = sorted(set(reference["seed_rows"].explode().drop_nulls()))
    physical = dict(
        pl.scan_parquet(drawings).select("row", "smiles").filter(pl.col("row").is_in(rows)).collect().iter_rows(),
    )
    if set(physical) != set(rows) or any(not value for value in physical.values()):
        raise ValueError("editor reference needs the exact drawing for each frozen packed seed")
    return reference, physical, {
        "editor_preparation": path, "editor_menu": menu, "editor_seed_drawings": drawings,
    }, {"max_actions": prepared["cap"], "max_analogs": prepared["seed_limit"]}


def _train_scaffold_reference(proof):
    binding = proof["config"]["fit_binding"]
    if proof["config"].get("generator") == "gen-v3-discrete-bridge":
        from scripts.specworld.flow_data import FlowData

        options = ("max_scans", "max_peaks", "max_analogs", "analog_peaks")
        flow = FlowData(**{name: binding[name] for name in options})
        if binding != flow.binding:
            raise ValueError("training scaffold comparison must use the signed copy-clean graph roster")
        return packed_fit_scaffolds(flow.graph_data.source, flow.fit, binding["flow_gradient_owners"],
                                    Path(__file__).with_name("flow_data.py"))

    from scripts.specworld.train_generator import open_data

    data = open_data()
    if binding != data.binding:
        raise ValueError("training scaffold comparison must use the generator's signed fit population")
    return packed_fit_scaffolds(data.source, data.fit, data.binding["fit_owners"],
                                Path(__file__).with_name("train_generator.py"))


def signed_packed_drawings(source):
    from scripts.specworld.physics_data import AUDIT, V4_CORPUS

    audit = signed(check_unsealed(AUDIT), source.binding["audit"])
    audit_proof = json.loads(audit.read_text())
    manifest = signed(check_unsealed(V4_CORPUS / "manifest.json"), source.binding["corpus"])
    corpus_proof = json.loads(manifest.read_text())
    members = signed(check_unsealed(V4_CORPUS / "members.parquet"), audit_proof["fit_binding"]["members"])
    packed = check_unsealed(source.packed.parent / "smiles.parquet")
    signed(packed, corpus_proof["inputs"][str(packed.relative_to(Path("data").resolve()))])
    inputs = {
        "train_role_audit": audit,
        "train_corpus_receipt": manifest,
        "train_signed_members": members,
        "train_packed_drawings": packed,
    }
    return packed, inputs, audit_proof


def packed_fit_scaffolds(source, indices, expected_owners, role_builder):
    """Resolve a signed gradient roster against its exact packed target spellings."""
    from casmi.cache import CACHE, cached_values
    from scripts.bench import refit_rank_data

    fit = source.members[indices].select("mol_id", "row").sort("mol_id")
    if fit.height != expected_owners or fit["mol_id"].n_unique() != fit.height:
        raise ValueError("signed training scaffold reference has missing or repeated owners")

    packed, inputs, audit_proof = signed_packed_drawings(source)
    archive = signed(check_unsealed(SCAFFOLD_ARCHIVE), SCAFFOLD_ARCHIVE_DIGEST)
    representatives = signed(check_unsealed(REPRESENTATIVES), audit_proof["inputs"][str(REPRESENTATIVES)])
    inputs.update({
        "train_corpus_scaffold_archive": archive,
        "train_corpus_representative_drawings": representatives,
        "train_archive_builder": check_unsealed(archive.with_name("lookups.py")),
        "train_archive_scaffold_function": check_unsealed(archive.with_name("sweep.py")),
        "train_runtime_scaffold_function": check_unsealed(Path(refit_rank_data.__file__)),
        "train_role_builder": check_unsealed(role_builder),
    })
    same_drawing = pl.col("representative").eq(pl.col("smiles")).fill_null(False)
    roster = (
        fit.lazy()
        .join(
            pl.scan_parquet(representatives).select("mol_id", representative="smiles"),
            on="mol_id", how="left", validate="1:1",
        )
        .join(
            pl.scan_parquet(archive).select("mol_id", "scaffold"),
            on="mol_id", how="left", validate="1:1",
        )
        .join(
            pl.scan_parquet(packed).select(pl.col("row").cast(fit.schema["row"]), "smiles"),
            on="row", how="left", validate="m:1",
        )
        .with_columns(archived_exact=pl.when(same_drawing).then("scaffold"))
        .collect()
    )
    replay = roster.filter(pl.col("archived_exact").is_null())["smiles"].drop_nulls().unique().sort()
    if replay.len():
        cached = cached_values(
            CACHE / "murcko_stereo_free_v1", replay.to_list(), refit_rank_data.structure_chunk,
            {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, grant(),
        )
        roster = roster.join(cached.select("smiles", "parsed_scaffold"), on="smiles", how="left", validate="m:1")
        roster = roster.with_columns(pl.coalesce("archived_exact", "parsed_scaffold").alias("packed_scaffold"))
    else:
        roster = roster.with_columns(pl.col("archived_exact").alias("packed_scaffold"))
    result = roster.select("mol_id", "row", "packed_scaffold").sort("mol_id").rechunk()
    values = result["packed_scaffold"]
    resolved = len(values) - values.null_count()
    cyclic = values.filter(values.is_not_null() & values.ne(""))
    coverage = {
        "fit_owners": fit.height,
        "corpus_representative_owners_covered": fit.height - roster["scaffold"].null_count(),
        "reused_exact_archive_owners": fit.height - roster["archived_exact"].null_count(),
        "distinct_packed_spellings_looked_up": replay.len(),
        "packed_owners_covered": resolved,
        "packed_acyclic_owners": resolved - len(cyclic),
        "distinct_packed_cyclic_scaffolds": cyclic.n_unique(),
        "complete": resolved == fit.height,
        "fit_owner_row_frame_digest": receipt.frame_digest(fit),
        "packed_scaffold_frame_sha256": hashlib.sha256(result.write_ipc(None).getbuffer()).hexdigest(),
    }
    return frozenset(cyclic) if coverage["complete"] else None, coverage, inputs


def _train_scaffold_novelty(draws, cores, train_scaffolds, truth, total):
    novel = set()
    hits = {}
    for qid, key, draw, drawing in draws.select("qid", "key", "draw", "smiles").iter_rows():
        core = cores[drawing]
        if core and core not in train_scaffolds:
            novel.add((qid, key))
            if key == truth[qid]:
                hits[qid] = min(draw, hits.get(qid, draw))
    return {
        "queries_with_train_novel_scaffold_candidate": len({qid for qid, _ in novel}),
        "mean_train_novel_scaffold_keys_per_panel_query": len(novel) / total,
        **{f"train_novel_scaffold_exact_hits_{k}": sum(draw < k for draw in hits.values()) for k in PREFIXES},
    }


def novelty(args, scope):
    from casmi.cache import CACHE, cached_values
    from scripts.bench.refit_rank_data import structure_chunk

    stamp = check_unsealed(args.rollouts / STAMP)
    proof = json.loads(stamp.read_text())
    if proof["config"]["format"] != FORMAT:
        raise ValueError("novelty read needs a SpecWorld generator draw receipt")
    raw = signed(check_unsealed(args.rollouts / LEDGER), proof["outputs"]["generator_rollouts"])
    ledger = pl.scan_parquet(raw)
    reference, physical, bound, comparator = _editor_reference(args, proof)
    train_scaffolds, coverage, train_inputs = _train_scaffold_reference(proof)
    print(json.dumps({"train_scaffold_coverage": coverage}), flush=True)
    results, inputs = {}, {"blind_rollouts": stamp, **bound, **train_inputs}
    for panel in PANELS:
        queries, prefix, label_path, panel_inputs = blind_panel(panel)
        inputs.update({f"{panel}_{key}": value for key, value in panel_inputs.items()})
        inputs[f"{panel}_labels"] = label_path
        truth_keys = blind_truth(panel, label_path, prefix["qid"])
        qids = [q.qid for q in queries]
        compared = reference.filter(pl.col("panel") == panel).sort("qid")
        expected = sorted(queries, key=lambda q: q.qid)
        if any((q.qid, list(q.formulas), list(q.scans)) != row for q, row in zip(
            expected, compared.select("qid", "formulas", "scans").iter_rows(), strict=True,
        )):
            raise ValueError(f"{panel}: bounded editor menu addresses a different blind prompt")
        truth = dict(zip(qids, truth_keys, strict=True))
        menus = {
            qid: (rows, set(seed_keys) | set(action_keys))
            for qid, rows, seed_keys, action_keys in compared.select(
                "qid", "seed_rows", "seed_keys", "action_keys",
            ).iter_rows()
        }
        draws = ledger.filter(split=panel, valid=True).select("qid", "key", "draw", "smiles").collect()
        seeded = {qid for qid, (rows, _) in menus.items() if rows}
        eligible = draws.filter(pl.col("qid").is_in(sorted(seeded)))
        seen_seeds = {row for qid in set(eligible["qid"]) for row in menus[qid][0]}
        requested = draws if train_scaffolds is not None else eligible
        drawings = sorted(set(requested["smiles"]) | {physical[row] for row in seen_seeds})
        cores = dict(cached_values(
            CACHE / "murcko_stereo_free_v1", drawings, structure_chunk,
            {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, grant(),
        ).select("smiles", "parsed_scaffold").iter_rows()) if drawings else {}
        off_menu, novel = set(), set()
        off_menu_hit, novel_hit = {}, {}
        for lane in eligible.partition_by("qid"):
            qid = lane["qid"][0]
            seeds, reachable = menus[qid]
            seed_cores = {cores[physical[row]] for row in seeds}
            for key, draw, drawing in lane.select("key", "draw", "smiles").iter_rows():
                core = cores[drawing]
                if key not in reachable:
                    off_menu.add((qid, key))
                    if key == truth[qid]:
                        off_menu_hit[qid] = min(draw, off_menu_hit.get(qid, draw))
                if core and core not in seed_cores:
                    novel.add((qid, key))
                    if key == truth[qid]:
                        novel_hit[qid] = min(draw, novel_hit.get(qid, draw))
        results[panel] = {
            "n": len(queries), "queries_with_valid_draw": draws["qid"].n_unique(),
            "queries_with_frozen_seeds": len(seeded), "queries_compared": eligible["qid"].n_unique(),
            "queries_with_off_menu_candidate": len({q for q, _ in off_menu}),
            "queries_with_novel_scaffold_candidate": len({q for q, _ in novel}),
            "mean_off_menu_valid_keys_per_panel_query": len(off_menu) / len(queries),
            "mean_novel_scaffold_valid_keys_per_panel_query": len(novel) / len(queries),
            "editor_reachable_exact_keys": sum(key in menus[qid][1] for qid, key in truth.items()),
            **{f"off_menu_exact_hits_{k}": sum(draw < k for draw in off_menu_hit.values()) for k in PREFIXES},
            **{f"novel_scaffold_exact_hits_{k}": sum(draw < k for draw in novel_hit.values()) for k in PREFIXES},
        }
        if train_scaffolds is not None:
            results[panel].update(_train_scaffold_novelty(draws, cores, train_scaffolds, truth, len(queries)))
        print(json.dumps({panel: results[panel]}), flush=True)
    report = receipt.receipt(inputs, {
        "comparator": "signed bounded SpecWorldEditor action keys and unchanged seed keys",
        "scaffold": "stereo-free nonempty Murcko canonical SMILES absent from query analogs",
        "train_scaffold": "stereo-free nonempty Murcko canonical SMILES absent from signed packed gradient-fit targets",
        **comparator,
    }) | {"novelty": results, "train_scaffold_coverage": coverage, "usage": scope.report()}
    receipt.write(check_unsealed(args.rollouts / "novelty-report.json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    generate = sub.add_parser("sample")
    generate.add_argument("--checkpoint", type=Path, required=True)
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--require-plateau", action="store_true", help="require the signed held-loss stop criterion")
    generate.add_argument("--batch-size", type=int, default=8)
    generate.add_argument("--seed", type=int, default=2603)
    generate.add_argument("--issue-cap", type=int, default=24)
    generate.add_argument("--judge-plan", type=Path, help="bind the full named judge cohorts and de-duplicate their DB rows")
    generate.add_argument("--fit-queries", type=int, default=4096, help="zero samples the full signed fit")
    generate.add_argument("--calibration-queries", type=int, default=512, help="zero samples all calibration owners")
    compare = sub.add_parser("novelty")
    compare.add_argument("--rollouts", type=Path, required=True)
    compare.add_argument("--editor-menu", type=Path, default=EDITOR_PREPARATION)
    args = parser.parse_args()
    if "MLQ_JOB_ID" not in os.environ:
        parser.error("submit all evaluation work through mlq")
    if args.mode == "sample":
        if args.batch_size < 1 or not 16 <= args.issue_cap <= 24 or min(args.fit_queries, args.calibration_queries) < 0:
            parser.error("invalid batch, 16–24 proposal budget, or fit roster size")
        args.out = check_unsealed(args.out)
    with usage.Scope() as scope:
        if args.mode == "sample":
            sample(args, scope)
        else:
            novelty(args, scope)


if __name__ == "__main__":
    main()
