"""Separate signed CPU preparation, GPU query encoding, and packed CPU scoring."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi import receipt
from casmi.chem import MORGAN_BITS
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.fingerprint_bits import _popcount
from casmi.prior2.choice import score
from casmi.specworld.contracts import SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import SubstructureTrunk
from scripts.frag_physics.roster import Inputs
from scripts.neuralms.evaluate import open_panel
from scripts.path_ion_fit.report import PHYSICAL, score_k64
from scripts.specworld.analog_stage1 import HeldAnalogs
from scripts.specworld.evaluate_stage1 import (
    ACQUISITIONS,
    DATA,
    FormulaCatalogue,
    compare_recall,
    freeze_truth_rows,
    load_roster,
    rank_slice,
    result_row,
)
from scripts.specworld.evaluate_substructure import fixed_fingerprints, held_donor_fingerprints
from scripts.specworld.pack_substructure_v2 import ANALOG_PEAKS, PEAKS, SCANS
from scripts.specworld.substructure_data import cached_fingerprints, formula_features
from scripts.specworld.train_stage1 import spectrum_arrays
from scripts.specworld.train_substructure import logits
from scripts.specworld.train_substructure_v2 import FORMAT

METHODS = ("swap_projected", "geometry", "formula_odds", "no_analog", "swap_centered")
DENSE_NAMES = ("formula", "donor", "mz", "weight", "lane", "valid", "adduct", "ce", "pmz", "polarity",
               "analog_mz", "analog_weight", "analog_pmz", "analog_valid", "analog_adduct")
FIT_PACK = Path("data/tmp/specworld_substructure_v2_20261127/resident/pack.json")


def query_rows(store, bags, analogs, donor_rows, fingerprints, vocab):
    sizes = (SCANS * PEAKS,) * 4 + (SCANS,) * 4
    fill = (0, 0, 0, False, -1, np.nan, 0, 0)
    parts = []
    for start in range(0, len(bags), 96):
        chunk = bags[start:start + 96]
        arrays = spectrum_arrays(store, [b["spectra"] for b in chunk], vocab, max_scans=SCANS, max_peaks=PEAKS)
        spec = [np.pad(x.astype(np.float32) if x.dtype == np.float64 else x,
                       ((0, 0), (0, size - x.shape[1]), *((0, 0),) * (x.ndim - 2)), constant_values=value)
                for x, size, value in zip(arrays, sizes, fill, strict=True)]
        rows, analog = analogs.batch([(b["panel"], b["qid"]) for b in chunk], vocab)
        if len(donor_rows):
            at = np.searchsorted(donor_rows, rows).clip(max=len(donor_rows) - 1)
            if np.any((rows >= 0) & (donor_rows[at] != rows)):
                raise ValueError("held query nominated an unbound donor")
            bits = fingerprints[at]
            bits[rows < 0] = 0
        else:
            bits = np.zeros((*rows.shape, fingerprints.shape[1]), dtype=np.uint8)
        parts.append((formula_features([b["truth_formula"] for b in chunk]), bits, *spec, *analog))
    return [np.concatenate(x) for x in zip(*parts, strict=True)]


def prepare(out, *, fp_reader=cached_fingerprints):
    started = time.perf_counter()
    inputs, panels = Inputs(), {}
    pack = json.loads(inputs.bind(FIT_PACK).read_text())
    sources, requests = load_roster(inputs, panels)
    right, perm = (open_panel(DATA, p, inputs) for p in ACQUISITIONS)
    panels.update({p.name: p for p in (right, perm)})
    catalogue = FormulaCatalogue(inputs)
    freeze_truth_rows(catalogue, requests)
    keys = {b["truth_key"] for group in requests.values() for b in group}
    analogs = HeldAnalogs(DATA, keys, panels, inputs, max_peaks=ANALOG_PEAKS)
    owner, fp = held_donor_fingerprints(analogs, inputs, pack["binding"]["structures"], fp_reader)
    buckets = defaultdict(list)
    for bags in requests.values():
        for b in bags:
            buckets[(b["panel"], b["raw_path"])].append(b)
    for panel in (right, perm):
        buckets[(panel.name, panel.spectra.path.resolve())] = panel.bags.with_columns(
            pl.lit(panel.name).alias("panel")
        ).to_dicts()
        sources[panel.spectra.path.resolve()] = panel.spectra
    query_meta, parts = [], []
    for (_, path), bags in buckets.items():
        parts.append(query_rows(sources[path], bags, analogs, owner, fp, pack["vocab"]))
        for b in bags:
            query_meta.append({k: b.get(k) for k in ("panel", "qid", "bag_id", "truth_formula", "truth_row",
                                                    "disjoint", "pruned", "legacy_retained")})
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(query_meta).write_parquet(out / "query-roles.parquet")
    np.savez(out / "spectral-inputs.npz",
             **dict(zip(DENSE_NAMES, [np.concatenate(x) for x in zip(*parts, strict=True)], strict=True)))
    for panel in (right, perm):
        panel.rows.select(*PHYSICAL, "formula").write_parquet(out / f"{panel.name}-rows.parquet")
        np.save(out / f"{panel.name}-fingerprints.npy", fixed_fingerprints(panel, inputs, fp_reader), allow_pickle=False)
    (out / "prep.json").write_text(json.dumps(
        {"queries": len(query_meta), "analog_coverage": analogs.binding, "inputs": inputs.digests,
         "whole_fp_stamp": receipt.file_identity(catalogue.store.path / "fp.npy"),
         "wall_s": time.perf_counter() - started}, indent=2) + "\n")
    if len(query_meta) != 4390:
        raise ValueError("held spectral input roster changed")


@torch.inference_mode()
def encode(prep, checkpoint, out):
    started = time.perf_counter()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT:
        raise ValueError("unsupported substructure v2 checkpoint")
    model = SubstructureTrunk(SpecWorldConfig(**payload["config"]), n_adducts=len(payload["adduct_vocab"]),
                              aligned_donors=True).cuda().eval()
    model.load_state_dict(payload["model"])
    coef, basis = (payload[k].cuda() for k in ("calibration_coef", "swap_basis"))
    with np.load(prep / "spectral-inputs.npz", allow_pickle=False) as inputs:
        arrays = [torch.from_numpy(inputs[k]).cuda() for k in DENSE_NAMES]
    objective = torch.compile(lambda *xs: logits(model, *xs), fullgraph=True)
    samples = []
    count = len(arrays[0])
    width = 192
    for left in range(0, count, width):
        ix = torch.arange(left, left + width, device="cuda").clamp_max(count - 1)
        fields = [x[ix] for x in arrays]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, residual, x = objective(*fields)
            fields[-2] = torch.zeros_like(fields[-2])
            _, bare, bare_x = objective(*fields)
        centered = residual - x @ coef
        ablated = bare - bare_x @ coef
        project = centered - (centered @ basis) @ basis.T
        ablated = ablated - (ablated @ basis) @ basis.T
        samples.append(torch.stack((project, residual, residual, ablated, centered), dim=1))
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "query-weights.npy", torch.cat(samples)[:count].cpu().numpy(), allow_pickle=False)
    (out / "encode.json").write_text(json.dumps({"checkpoint": receipt.file_digest(checkpoint), "queries": count,
                                                "wall_s": time.perf_counter() - started}, indent=2) + "\n")


@njit(cache=True)
def bit_frequencies(packed, width):
    counts = np.zeros(width, dtype=np.float64)
    for row in packed:
        for word_id, word in enumerate(row):
            while word:
                # Packed uint64 words are stored little-endian. Each byte's
                # Morgan feature order is big-endian.
                n = _popcount((word - np.uint64(1)) & ~word)
                counts[(word_id * 64 + n) ^ np.uint64(7)] += 1
                word &= word - np.uint64(1)
    return counts / len(packed)


def packed_score(packed, weights):
    signed = weights.reshape(len(weights), -1, 8)[..., ::-1].reshape(weights.shape).copy()
    return score(packed, signed)


def formula_geometry(packed, candidates, weights):
    """Apply one full-catalogue formula geometry to a complete or nominated slate."""
    mean = bit_frequencies(packed, MORGAN_BITS)
    train_count = np.bitwise_count(packed).sum(-1, dtype=np.int32)
    average_count = train_count.mean()

    def moments(bits, slopes):
        projected = packed_score(bits, slopes)
        count = np.bitwise_count(bits).sum(-1, dtype=np.int32)
        norm = np.maximum(count - 2 * projected[:, :1].ravel() + mean @ mean, 0) ** .5
        raw = projected[:, 1:]
        centered = raw - mean @ weights.T
        unit = np.divide(centered, norm[:, None], out=np.zeros_like(centered), where=norm[:, None] > 1e-8)
        return unit, raw, count - average_count

    slopes = np.vstack((mean, weights))
    train, raw, count = moments(packed, slopes)
    denom = count @ count
    beta = np.zeros(weights.shape[0]) if denom == 0 else (count @ train) / denom
    if candidates is not None:
        selected, raw, count = moments(candidates, slopes)
    else:
        selected = train
    return selected - train.mean(0) - count[:, None] * beta, raw


def lookup_queries(prep, encoded):
    tape = pl.read_parquet(prep / "query-roles.parquet")
    weights = np.load(encoded / "query-weights.npy", mmap_mode="r", allow_pickle=False)
    if len(tape) != len(weights):
        raise ValueError("weights do not address held query roles")
    return tape, {(p, int(q)): i for i, (p, q) in enumerate(tape.select("panel", "qid").iter_rows())}, weights


def fixed(prep, encoded, out):
    started = time.perf_counter()
    inputs = Inputs()
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(Path(
        "data/tmp/codex_fwd_cascade_20261127/device-rebind.json"
    ).resolve()))
    catalogue = FormulaCatalogue(inputs)
    meta = json.loads((prep / "prep.json").read_text())
    if list(receipt.file_identity(catalogue.store.path / "fp.npy")) != meta["whole_fp_stamp"]:
        raise ValueError("formula fingerprint store changed since held prep")
    _, query_index, weights = lookup_queries(prep, encoded)
    tapes = {}
    for panel in ACQUISITIONS:
        rows = pl.read_parquet(prep / f"{panel}-rows.parquet")
        bits = np.load(prep / f"{panel}-fingerprints.npy", mmap_mode="r", allow_pickle=False).view(np.uint64)
        values = {p: np.zeros((len(rows), len(METHODS)), np.float32)
                  for p in (ACQUISITIONS if panel == ACQUISITIONS[0] else (panel,))}
        for indices in rows.with_row_index("idx").group_by("qid").agg(pl.col("idx"))["idx"]:
            at = indices.to_numpy()
            selected = rows[at]
            qid = int(selected["qid"][0])
            group = catalogue.store.group(selected["formula"][0])
            fp = catalogue.store.fp[group.start:group.stop]
            slopes = np.concatenate([weights[query_index[p, qid]] for p in values])
            geom, raw = formula_geometry(fp, bits[at], slopes)
            for i, p in enumerate(values):
                lanes = geom[:, i * len(METHODS):(i + 1) * len(METHODS)].copy()
                raw_lane = METHODS.index("formula_odds")
                lanes[:, raw_lane] = raw[:, i * len(METHODS) + raw_lane]
                values[p][at] = lanes
        for p, col in values.items():
            key = p if p == panel else "np500-perm-on-right"
            tapes[key] = rows.select(PHYSICAL).with_columns(*(pl.Series(k, col[:, i])
                                                               for i, k in enumerate(METHODS)))
    right, swapped = (tapes[k] for k in (ACQUISITIONS[0], "np500-perm-on-right"))
    matched = right.join(swapped, on=["qid", "ik14", "bag_id", "row"], suffix="_swapped", validate="1:1")
    rhos = {}
    for k in METHODS:
        good = matched.group_by("qid").agg(rho=pl.corr(k, k + "_swapped", method="spearman")).filter(
            pl.col("rho").is_finite()
        )["rho"]
        rhos[k] = {"median": good.median(), "usable": len(good)}
    mrr = {}
    for panel, tape in tapes.items():
        name = ACQUISITIONS[0] if panel == "np500-perm-on-right" else panel
        mrr[panel] = {}
        for k in METHODS:
            scores = tape.select(*PHYSICAL, pl.col(k).alias("score"), pl.col(k).alias("ll"))
            report, _ = score_k64(DATA, name, scores, inputs)
            mrr[panel][k] = report["mrr_at_25"]["pathion"]
    primary = METHODS[0]
    rho = rhos[primary]["median"]
    result = {"fixed_mrr25": mrr, "matched_rho": rhos, "wall_s": time.perf_counter() - started,
              "gate": mrr[ACQUISITIONS[1]][primary] <= .090 and rho is not None and rho <= .15}
    out.mkdir(parents=True, exist_ok=True)
    for k, t in tapes.items():
        t.write_parquet(out / f"{k}-k64.parquet")
    (out / "fixed.json").write_text(json.dumps({**result, "inputs": inputs.digests}, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def whole(prep, encoded, out):
    started = time.perf_counter()
    inputs = Inputs()
    catalogue = FormulaCatalogue(inputs)
    meta = json.loads((prep / "prep.json").read_text())
    if list(receipt.file_identity(catalogue.store.path / "fp.npy")) != meta["whole_fp_stamp"]:
        raise ValueError("formula fingerprint store changed since held prep")
    tape, query_index, weights = lookup_queries(prep, encoded)
    roster = tape.filter(~pl.col("panel").is_in(ACQUISITIONS))
    drawings, rows = 0, []
    for formula, group_bags in roster.group_by("truth_formula", maintain_order=True):
        bags = group_bags.to_dicts()
        try:
            group = catalogue.store.group(formula[0])
        except KeyError:
            rows.extend(result_row(b, 0, None, 0, 0., (None, 0, 0.)) for b in bags)
            continue
        ids = catalogue.identities(group)
        count = group.stop - group.start
        drawings += count
        slopes = np.concatenate([weights[query_index[b["panel"], b["qid"]]] for b in bags])
        fp = catalogue.store.fp[group.start:group.stop]
        geometry, raw = formula_geometry(fp, None, slopes)
        lanes = geometry.reshape(count, len(bags), len(METHODS))
        raw_lane = METHODS.index("formula_odds")
        lanes[:, :, raw_lane] = raw.reshape(count, len(bags), len(METHODS))[:, :, raw_lane]
        for i, b in enumerate(bags):
            t = b["truth_row"]
            truth = int(ids[t - group.start]) if t is not None and t >= group.start else -1
            scores = {method: rank_slice(lanes[:, i, j], ids, group.reps, truth)
                      for j, method in enumerate(METHODS)}
            row = result_row(b, count, *scores["swap_projected"], scores["no_analog"])
            for method in ("geometry", "formula_odds", "swap_centered"):
                controls = result_row(b, count, *scores[method])
                row.update({f"{method}_{k}": controls[k] for k in ("r48", "r128", "rr")})
            rows.append(row)
    if drawings != 8261601 or len(rows) != 3390:
        raise ValueError("signed whole-slice roster changed")
    table = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col([f"{m}_{k}" for m in ("geometry", "formula_odds", "swap_centered")
                for k in ("r48", "r128", "rr")]).fill_null(0)
    )
    out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out / "queries.parquet")
    result = {
        "drawings": drawings, "whole_slice": compare_recall(table),
        "paired_readouts": table.group_by("panel").agg(pl.col("^.*_(r48|r128|rr)$").mean()).to_dicts(),
        "wall_s": time.perf_counter() - started,
    }
    (out / "whole.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "encode", "fixed", "whole"))
    parser.add_argument("--prep", type=Path)
    parser.add_argument("--encoded", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for key in ("prep", "encoded", "checkpoint", "out"):
        if (path := getattr(args, key)) is not None:
            setattr(args, key, check_unsealed(path))
    if args.stage == "prepare":
        prepare(args.out)
    elif args.stage == "encode":
        use_expandable_segments()
        use_blocking_sync()
        if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("spectrum encoding requires native BF16 GPU admission")
        encode(args.prep, args.checkpoint, args.out)
    elif args.stage == "fixed":
        fixed(args.prep, args.encoded, args.out)
    else:
        whole(args.prep, args.encoded, args.out)
