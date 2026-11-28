"""Held read for the expanded cached-bit posterior, with DB-shard streaming."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi import receipt
from casmi.chem import MORGAN_BITS
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import SubstructureTrunk, unpack_bits
from scripts.frag_physics.roster import Inputs
from scripts.path_ion_fit.report import PHYSICAL, score_k64
from scripts.specworld.evaluate_stage1 import (
    ACQUISITIONS,
    DATA,
    FormulaCatalogue,
    compare_recall,
    rank_slice,
    result_row,
)
from scripts.specworld.evaluate_substructure_v2 import DENSE_NAMES, lookup_queries, packed_score, prepare
from scripts.specworld.substructure_data import cached_fingerprints
from scripts.specworld.substructure_families import (
    BITS,
    CANDIDATE_L2_SCALE,
    CATALOGUE_SHA,
    EXTRA_BITS,
    FORMAT,
    ExtraCatalogue,
    expanded_fingerprints,
    packed_nnz,
)
from scripts.specworld.train_substructure import logits

METHODS = ("expanded", "r2_only")


def cache_read(smiles):
    return expanded_fingerprints(smiles, cached_fingerprints)


@torch.inference_mode()
def encode(prep, checkpoint, out, *, precision=torch.bfloat16, formula_requests=None):
    started = time.perf_counter()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT or payload["bits"] != BITS:
        raise ValueError("unsupported SpecWorld expanded fingerprint posterior")
    model = SubstructureTrunk(SpecWorldConfig(**payload["config"]), n_adducts=len(payload["adduct_vocab"]),
                              bits=BITS, aligned_donors=True).cuda().eval()
    model.load_state_dict(payload["model"])
    spectra = prep / "spectral-inputs.npz"
    spectra_digest = receipt.file_digest(spectra)
    dense_names = DENSE_NAMES if formula_requests is None else DENSE_NAMES[1:]
    with np.load(spectra, allow_pickle=False) as raw:
        arrays = [torch.from_numpy(raw[name]).cuda() for name in dense_names]
    if arrays[dense_names.index("donor")].size(-1) * 8 != BITS:
        raise ValueError("held analog fingerprint layout differs from trained posterior")
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "query-weights.npy"
    n = len(arrays[0])
    if formula_requests is None:
        infer = torch.compile(lambda *args: logits(model, *args)[1], fullgraph=True)
        scores = []
        for start in range(0, n, 192):
            i = torch.arange(start, start + 192, device="cuda").clamp_max(n - 1)
            with torch.autocast("cuda", dtype=precision):
                scores.append(infer(*(a[i] for a in arrays)))
        np.save(weights, torch.cat(scores)[:n].cpu().numpy(), allow_pickle=False)
    else:
        formula_lanes = encode_formulas(model, arrays, formula_requests, weights, precision)
    report = {"checkpoint": receipt.file_digest(checkpoint), "queries": n, "bits": BITS,
              "spectra": spectra_digest, "weights": receipt.file_digest(weights),
              "wall_s": time.perf_counter() - started}
    if formula_requests is not None:
        report["formula_requests"] = receipt.file_digest(formula_requests)
        report["formula_lanes"] = formula_lanes
    if precision != torch.bfloat16:
        report["precision"] = str(precision)
    if payload.get("candidate_l2"):
        report["candidate_l2"] = True
    if "fold_scope" in payload:
        report["fold_scope"] = payload["fold_scope"]
    (out / "encode.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def encode_formulas(model, arrays, requests, out, precision):
    from scripts.specworld.substructure_data import formula_features

    plan = pl.read_parquet(requests, columns=["query_row", "formula"])
    n = len(arrays[0])
    query_rows = plan["query_row"]
    formula = plan["formula"]
    if (not len(plan) or query_rows.null_count() or not query_rows.dtype.is_integer()
            or query_rows.min() < 0 or query_rows.max() >= n or query_rows.n_unique() != n
            or formula.null_count() or formula.eq("").any() or plan.is_duplicated().any()):
        raise ValueError("formula requests must name every prepared query and contain distinct hypotheses")
    indices = query_rows.to_numpy()
    order = np.argsort(indices, kind="stable")
    sorted_rows = indices[order]
    named = formula.unique(maintain_order=True)
    by_formula = dict(zip(named, range(len(named)), strict=True))
    covariate = torch.from_numpy(formula_features(named)).cuda()
    hypothesis = np.asarray([by_formula[value] for value in formula], dtype=np.int64)
    answer = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(len(plan), BITS))

    def context(bits, *spectra):
        *fields, adduct = spectra
        spec = SpecAnalogBatch(*fields, analog_adduct=adduct)
        state = model(spec)
        return model.bit_context(state.h_query, state.analog_support, spec.analog_valid, unpack_bits(bits))

    query_context = torch.compile(context, fullgraph=True)
    infer = torch.compile(lambda shared, f: model.bit_logits_from_context(shared, f)[1], fullgraph=True)
    block = 192
    for start in range(0, n, block):
        stop = min(start + block, n)
        at = order[np.searchsorted(sorted_rows, start):np.searchsorted(sorted_rows, stop)]
        with torch.autocast("cuda", dtype=precision):
            shared = query_context(*(x[start:stop] for x in arrays))
            for first in range(0, len(at), block):
                select = at[first:first + block]
                positions = torch.from_numpy(indices[select].astype(np.int64) - start).cuda()
                formulas = torch.from_numpy(hypothesis[select]).cuda()
                logits = infer(tuple(x[positions] for x in shared), covariate[formulas])
                answer[select] = logits.cpu().numpy()
    answer.flush()
    return len(plan)


@njit(cache=True, nogil=True)
def stream_shard(idx, off, physical, positions, group, row_offsets, query_offsets, score_offsets, weights, out,
                 extra_nnz=None):
    for k in range(len(physical)):
        source, pos = physical[k], positions[k]
        g = group[pos]
        q0, q1 = query_offsets[g], query_offsets[g + 1]
        base = score_offsets[g] + (pos - row_offsets[g]) * (q1 - q0)
        lo, hi = off[source], off[source + 1]
        if extra_nnz is not None:
            # The pinned count-CSR has ascending, unique indices. The tail belongs to torsions.
            while hi > lo and idx[hi - 1] >= EXTRA_BITS:
                hi -= 1
            extra_nnz[pos] = hi - lo
        for q in range(q0, q1):
            value = 0.0
            for j in range(lo, hi):
                bit = idx[j]
                if bit < EXTRA_BITS:
                    value += weights[q, bit]
            out[base + q - q0] = value


def catalogue_extra(store, extra, plan, slopes, *, count_extra=False):
    draws = [g.stop - g.start for g, _ in plan]
    queries = [len(bags) for _, bags in plan]
    row_offset = np.r_[0, np.cumsum(draws, dtype=np.int64)]
    score_offset = np.r_[0, np.cumsum(np.asarray(draws) * queries, dtype=np.int64)]
    query_offset = np.r_[0, np.cumsum(queries, dtype=np.int64)]
    group = np.repeat(np.arange(len(plan), dtype=np.int32), draws)
    weights = np.ascontiguousarray(np.concatenate(slopes)[:, MORGAN_BITS:])
    rows = np.concatenate([store.db_row[g.start:g.stop] for g, _ in plan])
    order = np.argsort(rows)
    sorted_db = rows[order]
    if sorted_db[0] < 0 or sorted_db[-1] >= extra.ends[-1]:
        raise ValueError("held drawing ordinals are outside the staged inverse catalogue")
    boundaries = np.r_[0, np.searchsorted(sorted_db, extra.ends)]
    total = np.empty(score_offset[-1], np.float64)
    counts = np.empty(len(rows), np.uint16) if count_extra else None
    for shard, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        if stop == start:
            continue
        cols = extra.columns(shard)
        base = extra.ends[shard - 1] if shard else 0
        physical = sorted_db[start:stop].astype(np.int64) - base
        if (cols["off"][physical + 1] <= cols["off"][physical]).any():
            raise ValueError("no inverse features for a signed catalogue drawing")
        stream_shard(cols["idx"], cols["off"], physical, order[start:stop], group, row_offset,
                     query_offset, score_offset, weights, total, counts)
    if count_extra:
        return total, row_offset, score_offset, counts
    return total, row_offset, score_offset


def candidate_scale(n):
    """Inverse L2 norm, in reference-length units to preserve source calibration scale."""
    return CANDIDATE_L2_SCALE / np.sqrt(np.maximum(1, n), dtype=np.float64)


def fixed(prep, weights, index, out, *, candidate_l2=False):
    inputs = Inputs()
    tables = {}
    for panel in ACQUISITIONS:
        rows = pl.read_parquet(prep / f"{panel}-rows.parquet")
        bytes_ = np.load(prep / f"{panel}-fingerprints.npy", mmap_mode="r", allow_pickle=False)
        values = {lane: np.zeros((len(rows), 2), np.float32)
                  for lane in (ACQUISITIONS if panel == ACQUISITIONS[0] else (panel,))}
        for at in rows.with_row_index("idx").group_by("qid").agg(pl.col("idx"))["idx"]:
            at = at.to_numpy()
            qid = int(rows["qid"][int(at[0])])
            packed = bytes_[at].view(np.uint64)
            r2 = packed[:, :MORGAN_BITS // 64]
            if candidate_l2:
                expanded_scale = candidate_scale(packed_nnz(packed))
                r2_scale = candidate_scale(packed_nnz(r2))
            for lane in values:
                coefficient = weights[index[lane, qid]][None]
                expanded_scores = packed_score(packed, coefficient)[:, 0]
                r2_scores = packed_score(r2, coefficient[:, :MORGAN_BITS])[:, 0]
                if candidate_l2:
                    expanded_scores *= expanded_scale
                    r2_scores *= r2_scale
                values[lane][at, 0] = expanded_scores
                values[lane][at, 1] = r2_scores
        for lane, score in values.items():
            key = panel if lane == panel else "np500-perm-on-right"
            tables[key] = rows.select(PHYSICAL).with_columns(*(pl.Series(k, score[:, i])
                                                             for i, k in enumerate(METHODS)))
    metrics = {}
    for name, table in tables.items():
        panel = ACQUISITIONS[0] if name == "np500-perm-on-right" else name
        metrics[name] = {}
        for m in METHODS:
            tape = table.select(*PHYSICAL, pl.col(m).alias("score"), pl.col(m).alias("ll"))
            report, _ = score_k64(DATA, panel, tape, inputs)
            metrics[name][m] = report["mrr_at_25"]["pathion"]
        table.write_parquet(out / f"{name}-k64.parquet")
    right = tables[ACQUISITIONS[0]].join(tables["np500-perm-on-right"], on=list(PHYSICAL),
                                        suffix="_swapped", validate="1:1")
    return {"mrr": metrics, "rho": {
        m: right.group_by("qid").agg(rho=pl.corr(m, m + "_swapped", method="spearman"))
        .filter(pl.col("rho").is_finite())["rho"].median() for m in METHODS
    }, "inputs": inputs.digests}


def whole(catalogue, tape, index, weights, out, *, candidate_l2=False):
    def result_row_control(bag, size, main, r2):
        row = result_row(bag, size, *main)
        control = result_row(bag, size, *r2)
        row.update({f"r2_only_{k}": control[k] for k in ("r48", "r128", "rr")})
        return row

    roster = tape.filter(~pl.col("panel").is_in(ACQUISITIONS))
    plan, output = [], []
    for (formula,), group_bags in roster.group_by("truth_formula", maintain_order=True):
        bags = group_bags.to_dicts()
        try:
            group = catalogue.store.group(formula)
        except KeyError:
            output.extend(result_row_control(b, 0, (None, 0, 0.), (None, 0, 0.)) for b in bags)
            continue
        plan.append((group, bags))
    slopes = [weights[[index[b["panel"], b["qid"]] for b in bags]] for _, bags in plan]
    extra = ExtraCatalogue(catalogue.store)
    scores, row_offsets, score_offsets, *counts = catalogue_extra(
        catalogue.store, extra, plan, slopes, count_extra=candidate_l2,
    )
    for i, ((group, bags), coefficients) in enumerate(zip(plan, slopes, strict=True)):
        size = group.stop - group.start
        codes = catalogue.store.fp[group.start:group.stop]
        r2 = packed_score(codes, coefficients[:, :MORGAN_BITS])
        all_bits = r2 + scores[score_offsets[i]:score_offsets[i + 1]].reshape(size, len(bags))
        if candidate_l2:
            r2_count = packed_nnz(codes)
            all_bits *= candidate_scale(r2_count + counts[0][row_offsets[i]:row_offsets[i + 1]])[:, None]
            r2 *= candidate_scale(r2_count)[:, None]
        identities = catalogue.identities(group)
        for j, b in enumerate(bags):
            row = b["truth_row"]
            truth = int(identities[row - group.start]) if row is not None and row >= group.start else -1
            reach = rank_slice(all_bits[:, j], identities, group.reps, truth)
            control = rank_slice(r2[:, j], identities, group.reps, truth)
            output.append(result_row_control(b, size, reach, control))
    if row_offsets[-1] != 8261601 or len(output) != 3390:
        raise ValueError("expanded fingerprints do not cover the fixed whole-slice roster")
    table = pl.DataFrame(output)
    table.write_parquet(out / "queries.parquet")
    return {"drawings": int(row_offsets[-1]), "whole_slice": compare_recall(table),
            "r2_only": table.group_by("panel").agg(pl.col("^r2_only_.*$").mean()).to_dicts(),
            "r2_only_w1_disjoint": table.filter("disjoint").select(pl.col("^r2_only_.*$").mean()).to_dicts(),
            "inverse_catalogue_sha256": CATALOGUE_SHA}


def evaluate(prep, encoded, out):
    started = time.perf_counter()
    catalog = FormulaCatalogue(Inputs())
    stamp = receipt.file_identity(catalog.store.path / "fp.npy")
    if stamp != json.loads((prep / "prep.json").read_text())["whole_fp_stamp"]:
        raise ValueError("existing catalogue changed since preparation")
    tape, index, weights = lookup_queries(prep, encoded)
    if weights.shape[1:] != (BITS,):
        raise ValueError("unexpected fingerprint law width")
    candidate_l2 = json.loads((encoded / "encode.json").read_text()).get("candidate_l2", False)
    out.mkdir(parents=True, exist_ok=True)
    report = fixed(prep, weights, index, out, candidate_l2=candidate_l2)
    (out / "fixed.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"fixed": {k: report[k] for k in ("mrr", "rho")}}), flush=True)
    report = whole(catalog, tape, index, weights, out, candidate_l2=candidate_l2)
    report["wall_s"] = time.perf_counter() - started
    (out / "whole.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "encode", "evaluate"))
    for key in ("prep", "checkpoint", "encoded", "out"):
        parser.add_argument("--" + key, required=key == "out", type=lambda x: check_unsealed(Path(x)))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.out, fp_reader=cache_read)
    elif args.stage == "encode":
        use_expandable_segments()
        use_blocking_sync()
        if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("requires native BF16 GPU admission")
        encode(args.prep, args.checkpoint, args.out)
    else:
        evaluate(args.prep, args.encoded, args.out)
