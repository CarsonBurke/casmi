"""Combine shared-mode projection and exact drawing-specific null variance."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi import receipt
from casmi.chem import MORGAN_BITS
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.specworld.contracts import SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import SubstructureTrunk, acquisition_features, unpack_bits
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
from scripts.specworld.evaluate_substructure_families import catalogue_extra
from scripts.specworld.evaluate_substructure_v2 import lookup_queries, packed_score
from scripts.specworld.null_standardize import quadratic_variance
from scripts.specworld.pack_substructure_v2 import CAL_FIT
from scripts.specworld.substructure_families import (
    BITS,
    EXTRA_BITS,
    FORMAT,
    ExtraCatalogue,
    append_targets,
    pack_presence,
)
from scripts.specworld.train_substructure_v2 import load_bank, score_logits

MODES = (0, 16, 24, 32)
METHODS = ("formula_odds", *(f"{name}{k}" for k in MODES for name in ("project", "z")))


def shared_modes(a, b, count):
    """Rayleigh–Ritz basis using a deterministic block Krylov range."""
    n, d = a.shape

    def cross(x):
        return (a.T @ (b @ x) + b.T @ (a @ x)) / (2 * n)

    gen = torch.Generator(device=a.device).manual_seed(2603)
    block = torch.randn(d, 2 * count, generator=gen, device=a.device)
    blocks = []
    for _ in range(3):
        block = torch.linalg.qr(cross(block), mode="reduced")[0]
        blocks.append(block)
    q = torch.linalg.qr(torch.cat(blocks, dim=1), mode="reduced")[0]
    cq = cross(q)
    small = q.T @ cq
    eigen, vectors = torch.linalg.eigh((small + small.T) * .5)
    indices = torch.arange(len(eigen) - 1, len(eigen) - count - 1, -1, device=a.device)
    u = (q @ vectors[:, indices]).contiguous()
    residual = (cross(u) - u * eigen[indices]).norm() / eigen[indices].norm()
    return u, eigen[indices], float(residual)


def remove_modes(x, modes):
    return x - (x @ modes) @ modes.T


def projected_variances(bits, cov, modes, ks=MODES):
    """Exact quadratic forms for P_k Σ P_k, reusing one dense quadratic."""
    initial = quadratic_variance(bits, cov)
    fm = bits @ modes
    transformed = cov @ modes
    fs = bits @ transformed
    gram = modes.T @ transformed
    result = [initial]
    for k in ks[1:]:
        loading = fm[:, :k]
        v = initial - 2 * (loading * fs[:, :k]).sum(-1)
        v += ((loading @ gram[:k, :k]) * loading).sum(-1)
        result.append(v.clamp_min(0))
    return torch.stack(result, dim=-1)


@torch.inference_mode()
def fit_controls(checkpoint, pack, extra_targets):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT:
        raise ValueError("expected a frozen expanded SpecWorld checkpoint")
    meta, bank = load_bank(pack)
    proof = append_targets(bank, meta, extra_targets)
    if payload["extra_families"] != proof or payload["fit_binding"] != meta["binding"]:
        raise ValueError("signed controls differ from the expanded checkpoint inputs")
    model = SubstructureTrunk(SpecWorldConfig(**payload["config"]), n_adducts=len(meta["vocab"]),
                              bits=BITS, aligned_donors=True).cuda().eval()
    model.load_state_dict(payload["model"])
    owners, views, donors, swap = (bank["cal_" + f] for f in ("owner", "views", "donors", "swap"))
    signed = torch.where(swap >= 0)[0]
    train_n = int((signed < CAL_FIT).sum())
    objective = torch.compile(lambda o, v, d: score_logits(model, bank, o, v, d), fullgraph=True)
    r = torch.empty((len(signed), BITS), dtype=torch.float32, device="cuda")
    w = torch.empty_like(r)
    rx = wx = None
    for start in range(0, len(signed), 192):
        stop = min(start + 192, len(signed))
        i = signed[torch.arange(start, start + 192, device="cuda").clamp_max(len(signed) - 1)]
        j = swap[i].long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, a, ax = objective(owners[i], views[i], donors[i])
            _, b, bx = objective(owners[i], views[j], donors[j])
        if rx is None:
            rx = ax.new_empty((len(signed), ax.size(1)))
            wx = torch.empty_like(rx)
        for dst, value in zip((r, w, rx, wx), (a, b, ax, bx), strict=True):
            dst[start:stop] = value[:stop - start]
    x = wx[:train_n].double()
    ridge = torch.eye(x.size(1), dtype=x.dtype, device=x.device) * 2
    ridge[0, 0] = 0
    coef = torch.linalg.solve(x.T @ x + ridge, x.T @ w[:train_n].double()).float()
    r.addmm_(rx, coef, alpha=-1)
    w.addmm_(wx, coef, alpha=-1)
    mu = w[:train_n].mean(0)
    r.sub_(mu)
    w.sub_(mu)
    cov = (w[:train_n].T @ w[:train_n]).div_(train_n)
    modes, eigen, residual = shared_modes(r[:train_n], w[:train_n], max(MODES))
    if eigen[-1] <= 0:
        raise ValueError("fewer than 32 positive shared fit modes")
    eps = float(cov.diag().mean()) * 1e-4
    sample = unpack_bits(bank["target"][owners[signed[train_n:train_n + 128]]]).float()
    sd = (projected_variances(sample, cov, modes) + eps).sqrt()
    moments = {}
    for i, k in enumerate(MODES):
        scores = remove_modes(w, modes[:, :k]) @ sample.T / sd[:, i]
        moments[k] = {
            "fit_sd": float(scores[:train_n].std(0, correction=0).median()),
            "audit_sd": float(scores[train_n:].std(0, correction=0).median()),
            "audit_abs_mean": float(scores[train_n:].mean(0).abs().median()),
        }
    return coef, mu, cov, modes, eps, {
        "fit_swaps": train_n, "audit_swaps": len(signed) - train_n,
        "ritz_residual": residual, "eig_top": float(eigen[0]), "eig_32": float(eigen[-1]),
        "eps": eps, "moment_audit": moments,
    }


@torch.inference_mode()
def frozen_weights(prep, encoded, n_adduct, coef, mu, modes, *, whole=False):
    tape, _, raw = lookup_queries(prep, encoded)
    select = np.flatnonzero(tape["panel"].is_in(ACQUISITIONS).to_numpy() != whole)
    index = {(p, int(q)): j for j, (p, q) in enumerate(tape[select].select("panel", "qid").iter_rows())}
    result = []
    with np.load(prep / "spectral-inputs.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in (
            "formula", "adduct", "ce", "pmz", "analog_valid",
        )}
        for start in range(0, len(select), 512):
            rows = select[start:start + 512]
            partial = arrays["adduct"][rows]
            # Nuisance features read only these stored metadata fields.
            evidence = SimpleNamespace(
                scan_adduct=torch.from_numpy(partial).cuda(),
                scan_ce=torch.from_numpy(arrays["ce"][rows]).cuda(),
                scan_pmz=torch.from_numpy(arrays["pmz"][rows]).cuda(),
                analog_valid=torch.from_numpy(arrays["analog_valid"][rows]).cuda(),
            )
            features = acquisition_features(torch.from_numpy(arrays["formula"][rows]).cuda(), evidence, n_adduct)
            r = torch.from_numpy(raw[rows].copy()).cuda()
            centered = r - features @ coef - mu
            if whole:
                result.append(remove_modes(centered, modes).cpu().numpy())
            else:
                result.append(torch.stack((r, *(remove_modes(centered, modes[:, :k]) for k in MODES)), 1).cpu().numpy())
    return tape[select], index, np.concatenate(result)


def fixed(prep, index, weights, cov, modes, eps, out):
    inputs, tapes = Inputs(), {}
    for roster in ACQUISITIONS:
        rows = pl.read_parquet(prep / f"{roster}-rows.parquet")
        packed = np.load(prep / f"{roster}-fingerprints.npy", mmap_mode="r", allow_pickle=False)
        deviations = []
        for start in range(0, len(packed), 1024):
            bits = unpack_bits(torch.from_numpy(packed[start:start + 1024].copy()).cuda()).float()
            deviations.append((projected_variances(bits, cov, modes) + eps).sqrt().cpu().numpy())
        scale = np.concatenate(deviations)
        n = ACQUISITIONS if roster == ACQUISITIONS[0] else (roster,)
        values = {name: np.empty((len(rows), len(METHODS)), np.float32) for name in n}
        for indices in rows.with_row_index("take").group_by("qid").agg(pl.col("take"))["take"]:
            at = indices.to_numpy()
            qid = int(rows["qid"][int(at[0])])
            query = np.concatenate([weights[index[name, qid]] for name in n])
            raw = packed_score(packed[at].view(np.uint64), query).reshape(len(at), len(n), -1)
            for j, name in enumerate(n):
                values[name][at, 0] = raw[:, j, 0]
                values[name][at, 1::2] = raw[:, j, 1:]
                values[name][at, 2::2] = raw[:, j, 1:] / scale[at]
        for name, v in values.items():
            key = name if name == roster else "np500-perm-on-right"
            tapes[key] = rows.select(PHYSICAL).with_columns(*(pl.Series(m, v[:, i]) for i, m in enumerate(METHODS)))

    left = tapes[ACQUISITIONS[0]].join(tapes["np500-perm-on-right"], on=list(PHYSICAL),
                                      suffix="_swap", validate="1:1")
    rho = {}
    for m in METHODS:
        r = left.group_by("qid").agg(rho=pl.corr(m, m + "_swap", method="spearman"))
        valid = r.filter(pl.col("rho").is_finite())["rho"]
        rho[m] = {"median": valid.median(), "usable": len(valid)}

    mrr = {}
    for lane, tape in tapes.items():
        panel = ACQUISITIONS[0] if lane == "np500-perm-on-right" else lane
        tape.write_parquet(out / f"{lane}-k64.parquet")
        mrr[lane] = {}
        for m in METHODS:
            columns = tape.select(*PHYSICAL, pl.col(m).alias("score"), pl.col(m).alias("ll"))
            report, _ = score_k64(DATA, panel, columns, inputs)
            mrr[lane][m] = report["mrr_at_25"]["pathion"]
    passing = [m for m in METHODS if rho[m]["median"] is not None and rho[m]["median"] <= .12
               and mrr[ACQUISITIONS[1]][m] <= .095]
    return {"mrr": mrr, "rho": rho, "passing": passing, "inputs": inputs.digests}


@torch.inference_mode()
def catalogue_scales(store, extra, plan, covariance, modes, epsilon):
    """Exact residual SDs for all held drawings, streaming by inverse-cache shard."""
    rows = np.concatenate([np.arange(g.start, g.stop, dtype=np.int32) for g, _ in plan])
    db = store.db_row[rows]
    order = np.argsort(db)
    sorted_db = db[order]
    if sorted_db[0] < 0 or sorted_db[-1] >= extra.ends[-1]:
        raise ValueError("whole-slice row falls outside the pinned cached inverse catalogue")
    bounds = np.r_[0, np.searchsorted(sorted_db, extra.ends)]
    result = np.empty(len(db), np.float32)
    # One fixed projected covariance for the paired K32 read. This is PΣP
    # without constructing either dense projection matrix.
    cross = covariance @ modes
    gram = modes.T @ cross
    correction = modes @ cross.T
    projected = covariance - correction - correction.T + (modes @ gram) @ modes.T
    del correction

    tile = 8192
    seen = 0
    for shard, (left, right) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        if right == left:
            continue
        cols = extra.columns(shard)
        base = extra.ends[shard - 1] if shard else 0
        for start in range(left, right, tile):
            stop = min(start + tile, right)
            offsets = order[start:stop]
            fold = pack_presence(cols["idx"], cols["off"], sorted_db[start:stop].astype(np.int64) - base)
            packed = np.concatenate((store.fp[rows[offsets]].view(np.uint8), fold), axis=-1)
            if packed.shape[1] != (MORGAN_BITS + EXTRA_BITS) // 8:
                raise ValueError("expanded drawing bit layout changed")
            bits = unpack_bits(torch.from_numpy(packed).cuda()).float()
            result[offsets] = (quadratic_variance(bits, projected) + epsilon).sqrt().cpu().numpy()
            seen += len(offsets)
        if shard % 24 == 23:
            print(json.dumps({"whole_sd_drawings": seen, "last_shard": int(shard)}), flush=True)
    return result


def whole_read(tape, index, weights, cov, modes, eps, prep, out):
    started = time.perf_counter()
    catalogue = FormulaCatalogue(Inputs())
    store = catalogue.store
    stamp = receipt.file_identity(store.path / "fp.npy")
    if stamp != json.loads((prep / "prep.json").read_text())["whole_fp_stamp"]:
        raise ValueError("whole-slice catalogue stamp differs from the held frozen tape")
    plan, missing = [], []
    for (formula,), group_bags in tape.group_by("truth_formula", maintain_order=True):
        bags = group_bags.to_dicts()
        try:
            plan.append((store.group(formula), bags))
        except KeyError:
            missing.extend(bags)
    slopes = [weights[[index[b["panel"], b["qid"]] for b in bags]] for _, bags in plan]
    extra = ExtraCatalogue(store)
    scale = catalogue_scales(store, extra, plan, cov, modes, eps)
    sums, offsets, score_offsets = catalogue_extra(store, extra, plan, slopes)
    if len(scale) != 8261601 or len(scale) != offsets[-1]:
        raise ValueError("whole-slice drawing denominator differs from v3")

    def row(b, n, z, project):
        r = result_row(b, n, *z)
        control = result_row(b, n, *project)
        r.update({f"project_{key}": control[key] for key in ("r48", "r128", "rr")})
        return r

    result = [row(b, 0, (None, 0, 0.), (None, 0, 0.)) for b in missing]
    for i, ((g, bags), q) in enumerate(zip(plan, slopes, strict=True)):
        bit = store.fp[g.start:g.stop]
        raw = packed_score(bit, q[:, :MORGAN_BITS])
        raw += sums[score_offsets[i]:score_offsets[i + 1]].reshape(len(bit), len(bags))
        std = scale[offsets[i]:offsets[i + 1]]
        ident = catalogue.identities(g)
        for j, b in enumerate(bags):
            t = b["truth_row"]
            truth = int(ident[t - g.start]) if t is not None and t >= g.start else -1
            z = rank_slice(raw[:, j] / std, ident, g.reps, truth)
            proj = rank_slice(raw[:, j], ident, g.reps, truth)
            result.append(row(b, len(bit), z, proj))
    if len(result) != 3390:
        raise ValueError("whole-slice query count differs from v3")
    table = pl.DataFrame(result)
    table.write_parquet(out / "queries.parquet")
    project = table.with_columns(*[pl.col("project_" + key).alias(key) for key in ("r48", "r128", "rr")])
    return {"drawings": len(scale), "k": modes.size(1), "null_z": compare_recall(table),
            "project": compare_recall(project), "wall_s": time.perf_counter() - started}


def run(args):
    started = time.perf_counter()
    payload = receipt.file_digest(args.checkpoint)
    if json.loads((args.encoded / "encode.json").read_text())["checkpoint"] != payload:
        raise ValueError("held weights belong to another checkpoint")
    coef, mean, cov, basis, eps, audit = fit_controls(args.checkpoint, args.pack, args.extra_targets)
    torch.cuda.empty_cache()
    meta = json.loads((args.pack / "pack.json").read_text())
    tape, index, weights = frozen_weights(args.prep, args.encoded, len(meta["vocab"]), coef, mean, basis,
                                          whole=args.whole)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.whole:
        report = whole_read(tape, index, weights, cov, basis, eps, args.prep, args.out)
    else:
        report = fixed(args.prep, index, weights, cov, basis, eps, args.out)
    report.update(calibration=audit, checkpoint=payload, wall_s=time.perf_counter() - started)
    name = "whole.json" if args.whole else "fixed.json"
    (args.out / name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "pack", "extra-targets", "prep", "encoded", "out"):
        parser.add_argument("--" + key, required=True, type=lambda s: check_unsealed(Path(s)))
    parser.add_argument("--whole", action="store_true", help="diagnostic exact K32 formula-slice score")
    args = parser.parse_args()
    use_expandable_segments()
    use_blocking_sync()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("requires native BF16 GPU admission")
    run(args)
