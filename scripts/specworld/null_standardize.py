"""Zero-retrain per-drawing null moments for cached SpecWorld bit odds."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.specworld.contracts import SpecWorldConfig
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
from scripts.specworld.evaluate_substructure_v2 import lookup_queries, packed_score
from scripts.specworld.train_substructure_v2 import FORMAT, load_bank, score_logits

METHODS = ("null_z", "sketch_z", "centered_raw", "formula_odds")
SKETCH_RANK = 64


def covariance(weights):
    mu = weights.mean(0)
    centered = weights - mu
    return mu, centered.T @ centered / len(weights)


def quadratic_variance(bits, cov):
    return ((bits @ cov) * bits).sum(-1).clamp_min(0)


def compressed_covariance(cov):
    values, vectors = torch.linalg.eigh(cov.cpu())
    mode = (vectors[:, -SKETCH_RANK:] * values[-SKETCH_RANK:].clamp_min(0).sqrt()).to(cov.device)
    remainder = (cov.diag() - mode.square().sum(-1)).clamp_min(0)
    capture = (mode.square().sum() / cov.trace()).item()
    return mode, remainder, capture


@torch.inference_mode()
def null_bank(checkpoint, pack, out):
    started = time.perf_counter()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT:
        raise ValueError("null replay requires a resident SpecWorld bit posterior checkpoint")
    meta, bank = load_bank(pack)
    if meta["binding"] != payload["fit_binding"] or meta["vocab"] != payload["adduct_vocab"]:
        raise ValueError("resident null calibration inputs differ from checkpoint")
    cfg = SpecWorldConfig(**payload["config"])
    model = SubstructureTrunk(cfg, n_adducts=len(meta["vocab"]), aligned_donors=True).cuda().eval()
    model.load_state_dict(payload["model"])
    coef = payload["calibration_coef"].cuda()
    n_fit, n_audit = (payload["calibration"][k] for k in ("fit_pairs", "audit_pairs"))
    owners, views, donors, match = (bank["cal_" + k] for k in ("owner", "views", "donors", "swap"))
    selected = torch.where(match >= 0)[0]
    if len(selected) != n_fit + n_audit:
        raise ValueError("signed null fit and audit denominators changed")
    compiled = torch.compile(lambda o, v, d: score_logits(model, bank, o, v, d), fullgraph=True)
    residuals = []
    for start in range(0, len(selected), 192):
        i = selected[torch.arange(start, start + 192, device="cuda").clamp_max(len(selected) - 1)]
        j = match[i].long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, residual, x = compiled(owners[i], views[j], donors[j])
        residuals.append(residual - x @ coef)
    values = torch.cat(residuals)[:len(selected)]
    mean, cov = covariance(values[:n_fit])
    mode, diagonal, capture = compressed_covariance(cov)
    eps = float(cov.diag().mean()) * 1e-4

    # Measure train and independent signed-audit moments on the same real fingerprints.
    fp = unpack_bits(bank["target"][owners[selected[n_fit:n_fit + 1024]]]).float()
    denominator = (quadratic_variance(fp, cov) + eps).sqrt()
    projection = (values - mean) @ fp.T / denominator
    fit, audit = projection[:n_fit], projection[n_fit:]
    approx = ((fp @ mode).square().sum(-1) + fp @ diagonal + eps).sqrt()
    report = {
        "checkpoint": receipt.file_digest(checkpoint), "fit_nulls": n_fit, "audit_nulls": n_audit,
        "moment_audit_drawings": len(fp), "eps": eps, "trace_fraction_rank64": capture,
        "fit_max_abs_mean": float(fit.mean(0).abs().max()), "fit_median_sd": float(fit.std(0, correction=0).median()),
        "audit_median_abs_mean": float(audit.mean(0).abs().median()),
        "audit_median_sd": float(audit.std(0, correction=0).median()),
        "audit_sketch_median_relative_sd_error": float((approx / denominator - 1).abs().median()),
        "wall_s": time.perf_counter() - started,
    }
    torch.save({"mean": mean.cpu(), "cov": cov.cpu(), "mode": mode.cpu(), "diagonal": diagonal.cpu(),
                "audit": report}, out / "null.pt")
    print(json.dumps({"null_audit": report}), flush=True)
    return mean.cpu().numpy(), cov, mode, diagonal, eps, report


class Denominators:
    def __init__(self, cov, mode, diagonal, eps):
        self.cov, self.mode, self.diagonal, self.eps = cov, mode, diagonal, eps
        self.block = 16384
        self.near_zero = 0
        self.relative_sketch_errors = []

    def __call__(self, packed):
        out = np.empty((len(packed), 2), np.float32)
        for begin in range(0, len(packed), self.block):
            part = packed[begin:begin + self.block]
            raw = torch.from_numpy(part.view(np.uint8).copy()).to("cuda")
            bits = unpack_bits(raw).float()
            exact = quadratic_variance(bits, self.cov)
            approx = (bits @ self.mode).square().sum(-1) + bits @ self.diagonal
            sd = torch.stack((exact, approx), dim=-1).add(self.eps).sqrt().cpu().numpy()
            self.near_zero += int((sd[:, 0] <= 2 * np.sqrt(self.eps)).sum())
            self.relative_sketch_errors.append(np.abs(sd[::32, 1] / sd[::32, 0] - 1))
            out[begin:begin + len(part)] = sd
        return out


def score_drawings(bits, sd, query, mean):
    slopes = np.stack((query[:, 4] - mean, query[:, 2]), axis=1)
    raw = packed_score(bits, slopes.reshape(-1, slopes.shape[-1])).reshape(len(bits), len(query), 2)
    centered = raw[:, :, 0]
    return (centered / sd[:, :1], centered / sd[:, 1:2], centered, raw[:, :, 1])


def fixed(prep, index, weights, denom, mean, out):
    inputs = Inputs()
    tapes = {}
    for roster in ACQUISITIONS:
        rows = pl.read_parquet(prep / f"{roster}-rows.parquet")
        bits = np.load(prep / f"{roster}-fingerprints.npy", mmap_mode="r", allow_pickle=False).view(np.uint64)
        scales = denom(bits)
        lanes = ACQUISITIONS if roster == ACQUISITIONS[0] else (roster,)
        values = np.empty((len(rows), len(lanes), len(METHODS)), dtype=np.float32)
        for group in rows.with_row_index("index").group_by("qid").agg(pl.col("index"))["index"]:
            at = group.to_numpy()
            qid = int(rows["qid"][int(at[0])])
            q = weights[[index[p, qid] for p in lanes]]
            values[at] = np.stack(score_drawings(bits[at], scales[at], q, mean), axis=-1)
        for j, lane in enumerate(lanes):
            name = lane if lane == roster else "np500-perm-on-right"
            tapes[name] = rows.select(PHYSICAL).with_columns(*(pl.Series(k, values[:, j, i])
                                                               for i, k in enumerate(METHODS)))
    right, other = (tapes[k] for k in (ACQUISITIONS[0], "np500-perm-on-right"))
    matched = right.join(other, on=list(PHYSICAL), suffix="_swapped", validate="1:1")
    rho, mrr = {}, {}
    for k in METHODS:
        valid = matched.group_by("qid").agg(rho=pl.corr(k, k + "_swapped", method="spearman"))
        valid = valid.filter(pl.col("rho").is_finite())["rho"]
        rho[k] = {"median": valid.median(), "usable": len(valid)}
    for k, table in tapes.items():
        name = ACQUISITIONS[0] if k == "np500-perm-on-right" else k
        mrr[k] = {}
        for method in METHODS:
            scores = table.select(*PHYSICAL, pl.col(method).alias("score"), pl.col(method).alias("ll"))
            report, _ = score_k64(DATA, name, scores, inputs)
            mrr[k][method] = report["mrr_at_25"]["pathion"]
        table.write_parquet(out / f"{k}-k64.parquet")
    median = rho["null_z"]["median"]
    result = {"mrr": mrr, "rho": rho,
              "gate": mrr[ACQUISITIONS[1]]["null_z"] <= .095 and median is not None and median <= .12}
    (out / "fixed.json").write_text(json.dumps({**result, "inputs": inputs.digests}, indent=2) + "\n")
    print(json.dumps({"fixed": result}), flush=True)
    return result


def multi_group_tiles(planned, limit):
    size = 0
    tile = []
    for group, bags in planned:
        count = group.stop - group.start
        if size + count > limit and tile:
            yield tile
            size, tile = 0, []
        tile.append((group, bags))
        size += count
    if tile:
        yield tile


def whole(catalogue, tape, index, weights, denom, mean, out):
    started = time.perf_counter()
    roster = tape.filter(~pl.col("panel").is_in(ACQUISITIONS))
    planned, result = [], []

    def placed_row(b, count, ranks):
        row = result_row(b, count, *ranks[0])
        for method, place in zip(METHODS[1:], ranks[1:], strict=True):
            control = result_row(b, count, *place)
            row.update({f"{method}_{k}": control[k] for k in ("r48", "r128", "rr")})
        return row

    for (formula,), query_rows in roster.group_by("truth_formula", maintain_order=True):
        bags = query_rows.to_dicts()
        try:
            planned.append((catalogue.store.group(formula), bags))
        except KeyError:
            result.extend(placed_row(b, 0, [(None, 0, 0.)] * len(METHODS)) for b in bags)
    planned.sort(key=lambda group_and_bags: group_and_bags[0].start)
    count_all = 0
    for tile in multi_group_tiles(planned, denom.block):
        packed = np.concatenate([catalogue.store.fp[g.start:g.stop] for g, _ in tile])
        sd = denom(packed)
        at = 0
        for g, bags in tile:
            count = g.stop - g.start
            bits = packed[at:at + count]
            q = weights[[index[b["panel"], b["qid"]] for b in bags]]
            ranks = score_drawings(bits, sd[at:at + count], q, mean)
            ident = catalogue.identities(g)
            for j, b in enumerate(bags):
                t = b["truth_row"]
                truth = int(ident[t - g.start]) if t is not None and t >= g.start else -1
                placements = [rank_slice(s[:, j], ident, g.reps, truth) for s in ranks]
                result.append(placed_row(b, count, placements))
            at += count
        count_all += at
    if len(result) != 3390 or count_all != 8261601:
        raise ValueError("whole-slice panel denominators differ from the v2 frozen roster")
    rows = pl.DataFrame(result)
    rows.write_parquet(out / "queries.parquet")
    report = {"drawings": count_all, "whole_slice": compare_recall(rows),
              "control_means": rows.group_by("panel").agg(pl.col("^.*_(r128|rr)$").mean()).to_dicts(),
              "control_w1_disjoint": rows.filter("disjoint").select(pl.col("^.*_(r128|rr)$").mean()).to_dicts(),
              "wall_s": time.perf_counter() - started}
    (out / "whole.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"whole": report}), flush=True)
    return report


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = receipt.file_digest(args.checkpoint)
    if json.loads((args.encoded / "encode.json").read_text())["checkpoint"] != checkpoint:
        raise ValueError("held query logits were encoded with a different checkpoint")
    store = FormulaCatalogue(Inputs())
    stamp = receipt.file_identity(store.store.path / "fp.npy")
    if stamp != json.loads((args.prep / "prep.json").read_text())["whole_fp_stamp"]:
        raise ValueError("candidate fingerprints changed since v2 held preparation")
    mean, cov, mode, diagonal, eps, audit = null_bank(args.checkpoint, args.pack, args.out)
    denom = Denominators(cov, mode, diagonal, eps)
    tape, index, weights = lookup_queries(args.prep, args.encoded)
    fixed(args.prep, index, weights, denom, mean, args.out)
    whole(store, tape, index, weights, denom, mean, args.out)
    audit.update({"scored_near_floor": denom.near_zero,
                  "catalogue_sample_median_relative_sd_error": float(np.median(
                      np.concatenate(denom.relative_sketch_errors)))})
    (args.out / "null.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "pack", "prep", "encoded", "out"):
        parser.add_argument("--" + key, required=True, type=lambda value: check_unsealed(Path(value)))
    args = parser.parse_args()
    use_expandable_segments()
    use_blocking_sync()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("requires native BF16 GPU admission")
    run(args)
