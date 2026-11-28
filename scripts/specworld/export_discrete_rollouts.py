"""Export signed gen-v3 rollouts after the same checkpoint's locked development read."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.specworld.discrete_editor import DiscreteSpecWorldGenerator, formula_hypothesis_counts
from casmi.specworld.discrete_generator import DiscretePairformer
from casmi.specworld.generator import _formula_slots
from scripts.specworld.discrete_data import DEFAULT_KEKULE, DiscreteData
from scripts.specworld.discrete_posterior import FIT_RECEIPT, WEIGHTS, open_posterior
from scripts.specworld.evaluate_discrete_scaffolds import _read_locked
from scripts.specworld.evaluate_generator import (
    FORMAT,
    LEDGER,
    NP500_SPECTRA,
    PANELS,
    PREFIXES,
    SCHEMA,
    TRAIN_SPLITS,
    Query,
    _sample_split,
    _storage_inputs,
    _write_rollouts,
    blind_panel,
)
from scripts.specworld.physics_data import V4_CORPUS, matched_controls
from scripts.specworld.train_discrete import SEED, STEPS, _compile_blocks, _header, _load_checkpoint

CONDITION = "query-only spectrum and frozen calibrated posterior; no external donor peaks or donor graph"


def _qualify_locked(args, data, model):
    """Reject an incomplete locked comparison or a different checkpoint before opening outer inputs."""
    checkpoint, posterior = map(check_unsealed, (args.checkpoint, args.posterior))
    fit_path = check_unsealed(checkpoint.with_name("train.json"))
    fit_digest = receipt.file_digest(fit_path)
    fit = json.loads(fit_path.read_text())
    if fit.get("plateau_reached") is not True:
        raise ValueError("gen-v3 outer rollout export requires the signed held-loss plateau")
    header = _header(data, posterior)
    checkpoint_hashes = _load_checkpoint(checkpoint, model, header)
    if checkpoint_hashes["generator_train_receipt"] != fit_digest:
        raise ValueError("generator fit changed during the plateau check")
    _, _, locked_inputs, panel = _read_locked(args, data)
    decode = json.loads(locked_inputs["decode_receipt"].read_text())
    if decode["recipe"] != header or any(
        decode["inputs"].get(role) != digest for role, digest in checkpoint_hashes.items()
    ):
        raise ValueError("locked development does not bind this exact generator fit and posterior")
    inputs = locked_inputs | {
        "generator_checkpoint": checkpoint,
        "generator_train_receipt": fit_path,
        "posterior_checkpoint": check_unsealed(posterior / WEIGHTS),
        "posterior_receipt": check_unsealed(posterior / FIT_RECEIPT),
    }
    pinned = checkpoint_hashes | {
        role: header[role] for role in ("posterior_checkpoint", "posterior_receipt")
    }
    pinned.update({role: receipt.file_digest(path) for role, path in locked_inputs.items()})
    return inputs, pinned, panel


def _views(flow, positions):
    starts = flow.scan_starts[positions, None]
    slots = np.arange(flow.max_scans)
    present = slots < flow.scan_counts[positions, None]
    return np.where(present, flow.scans[np.where(present, starts + slots, 0)], -1)


def _sample_owners(positions, count, seed):
    if not positions.size:
        raise ValueError("no signed owners satisfy the requested rollout split")
    return (
        np.sort(np.random.default_rng(seed).choice(positions, count, replace=False))
        if count and count < len(positions) else positions
    )


def _training_roles(data, args):
    """Select only exact signed gradient or selection owners and reserve calibration formula families."""
    flow, source = data.flow, data.graph_data.source
    members = source.members
    families = members["group"].to_numpy()
    supported = data.kekule.member_supported
    calibration = _sample_owners(data.selection[supported[data.selection]], args.calibration_queries, args.seed)
    eligible_fit = data.fit[supported[data.fit] & ~np.isin(families[data.fit], families[calibration])]

    # The Judge preflight retains matched acquisition pairs. Supply only views of these owners whose
    # registered matched wrong scan also belongs to the copy-clean gradient side of the same registry.
    wrong = matched_controls(source.pairs, flow.scan_member, data.owners, data.keys,
                             members["formula"].to_numpy(), flow.raw)
    fit_views = _views(flow, eligible_fit)
    wrong_views = wrong[np.maximum(fit_views, 0)]
    allowed = np.zeros(len(members), dtype=bool)
    allowed[data.fit] = True
    wrong_positions = flow.scan_member[np.maximum(wrong_views, 0)]
    paired = (fit_views >= 0) & (wrong_views >= 0) & (wrong_positions >= 0) & allowed[np.maximum(wrong_positions, 0)]
    fit = _sample_owners(np.flatnonzero(paired.any(axis=1)), args.fit_queries, args.seed)
    result = []
    for split, indices, views in (
        ("fit", eligible_fit[fit], np.where(paired[fit], fit_views[fit], -1)),
        ("source-calibration", calibration, _views(flow, calibration)),
    ):
        rows = members[indices].select(
            qid=pl.col("mol_id").cast(pl.Int64), owner=pl.col("mol_id").cast(pl.Int64), formula="formula", key="key",
        ).with_columns(
            split=pl.lit(split), scans=pl.Series([row[row >= 0].tolist() for row in views], dtype=pl.List(pl.Int64)),
        ).sort("qid")
        result.append(rows)
    return result


def _condition(posterior, spec, menus):
    formulas = formula_hypothesis_counts(menus, max(PREFIXES), spec.peak_mz.device)
    state, bits = posterior(spec, formulas, with_analog=False)
    return state, {"posterior": bits}


def _bucket_by_atoms(queries):
    def width(query):
        return max((len(_formula_slots(formula)[0]) for formula in query.formulas), default=0), query.qid

    # The ledger binds every qid and draw ordinal, independent of shape-bucket order.
    return sorted(queries, key=width)


def export(args, scope):
    data = DiscreteData(check_unsealed(args.kekule))
    model = DiscretePairformer()
    inputs, pinned, panel_digest = _qualify_locked(args, data, model)
    posterior = open_posterior(args.posterior, data.flow).cuda()
    model.cuda().eval()
    _compile_blocks(model)
    generator = DiscreteSpecWorldGenerator(model, steps=STEPS).eval()
    training_roles = _training_roles(data, args)

    corpus = data.graph_data.source.binding["corpus"]
    manifest = signed(check_unsealed(V4_CORPUS / "manifest.json"), corpus)
    blocked_name = "blocked-keys.parquet"
    blocked_path = signed(check_unsealed(V4_CORPUS / blocked_name), json.loads(manifest.read_text())["outputs"][blocked_name])
    blocked = frozenset(pl.read_parquet(blocked_path, columns=["metric_key"])["metric_key"])
    raw = data.flow.raw
    # The complete locked gate above precedes all outer panel paths and label readers.
    np500 = SpectrumStore(check_unsealed(NP500_SPECTRA))
    inputs.update(v4_corpus=manifest, blocked_keys=blocked_path, corpus_peaks=_storage_inputs(raw),
                  np500_peaks=_storage_inputs(np500), blind_provider=Path(__file__).with_name("train_editor.py"),
                  shared_rollout_writer=Path(__file__).with_name("evaluate_generator.py"))
    pinned["v4_corpus"] = corpus
    preprocessing = {
        "adduct_vocab": data.vocab, "max_scans": data.flow.max_scans, "max_peaks": data.flow.max_peaks,
    }
    result = {}
    args.out.mkdir(parents=True, exist_ok=False)
    ledger = args.out / LEDGER
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    schema = pl.DataFrame(schema=SCHEMA).to_arrow().schema
    with pq.ParquetWriter(ledger, schema, compression="zstd") as writer, torch.inference_mode(), torch.autocast(
        "cuda", dtype=dtype,
    ):
        for panel in PANELS:
            rows, _, _, witnesses = blind_panel(panel)
            inputs.update({f"{panel}_{role}": path for role, path in witnesses.items()})
            queries = _bucket_by_atoms(Query(row.qid, row.scans, row.formulas) for row in rows)
            result[panel] = _sample_split(
                writer, generator, posterior, preprocessing, np500 if panel == "np500" else raw,
                panel, queries, args, condition=_condition,
            )
            print(json.dumps({panel: result[panel]}), flush=True)
        for split, rows in zip(TRAIN_SPLITS, training_roles, strict=True):
            queries = _bucket_by_atoms(
                Query(q, tuple(s), (f,)) for q, s, f in rows.select("qid", "scans", "formula").iter_rows()
            )
            result[split] = _sample_split(
                writer, generator, posterior, preprocessing, raw, split, queries, args, blocked, condition=_condition,
            )
            print(json.dumps({split: result[split]}), flush=True)
    config = {
        "format": FORMAT, "generator": "gen-v3-discrete-bridge",
        "draws": max(PREFIXES), "prefixes": PREFIXES, "steps": STEPS, "issue_cap": args.issue_cap,
        "draw_readout": "sampled whole-graph logits with serving valence projection",
        "condition": CONDITION, "locked_panel_digest": panel_digest,
        "amp_dtype": str(dtype),
        "fit_binding": data.binding, "seed": args.seed, "batch_size": args.batch_size,
        "max_scans": data.flow.max_scans, "max_peaks_per_scan": data.flow.max_peaks,
        "fit_queries": len(training_roles[0]), "calibration_queries": len(training_roles[1]),
        "training_roles": "copy-clean gradient fit and gradient-independent selection; formula-family disjoint",
        "fit_acquisitions": "first capped signed acquisitions with copy-clean matched wrong scans",
        "batch_order": "maximum formula heavy atoms, then qid",
        "timing_scope": "warm first batch per split; later shape specialization and serving chemistry included",
    }
    _write_rollouts(args, scope, ledger, training_roles, result, inputs, config, pinned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "posterior", "tape", "development", "gate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--kekule", type=Path, default=DEFAULT_KEKULE)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--issue-cap", type=int, default=24)
    parser.add_argument("--fit-queries", type=int, default=4096)
    parser.add_argument("--calibration-queries", type=int, default=512)
    args = parser.parse_args()
    if "MLQ_JOB_ID" not in os.environ:
        parser.error("rollout export requires an admitted mlq GPU job")
    if args.batch_size < 1 or not 16 <= args.issue_cap <= 24 or min(args.fit_queries, args.calibration_queries) < 0:
        parser.error("invalid batch, issue cap or training roster size")
    args.out = check_unsealed(args.out)
    with usage.Scope() as scope:
        export(args, scope)


if __name__ == "__main__":
    main()
