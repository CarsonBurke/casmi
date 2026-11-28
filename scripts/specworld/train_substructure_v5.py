"""Fit native listwise and swapped-spectrum 8,192-bit SpecWorld retrieval."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from casmi import receipt
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import capture, eager, use_blocking_sync, use_expandable_segments
from casmi.specworld.contracts import SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import SubstructureTrunk, unpack_bits
from casmi.training import EMA, lr_at, param_groups
from scripts.neuralms.fitdata import SEED
from scripts.specworld.pack_substructure_v2 import ANALOG_PEAKS, PEAKS, SCANS
from scripts.specworld.pack_substructure_v5 import BATCH, FILES, K
from scripts.specworld.substructure_families import BITS, FORMAT, append_targets
from scripts.specworld.train_substructure_v2 import load_bank, resident_inputs

TEMP = 8.
BCE_WEIGHT = 4.
SWAP_WEIGHT = .5


def sparse_scores(weights, choices, offsets, indices, width):
    """Accumulate exact float32 odds on active cached on-bit indices only."""
    rows = choices.clamp_min(0).long()
    lo, hi = offsets[rows], offsets[rows + 1]
    positions = lo[..., None] + torch.arange(width, device=rows.device)
    valid = (positions < hi[..., None]) & (choices[..., None] >= 0)
    on = indices[positions.clamp_max(indices.numel() - 1)].long()
    i = torch.arange(len(choices), device=rows.device)[:, None, None]
    return weights[i, on].masked_fill(~valid, 0.).sum(-1)


def contrastive_terms(real, wrong, valid, active, has_swap):
    n = valid.sum(-1).clamp_min(1)
    live = active & (n > 1)
    lp = torch.logsumexp(real.masked_fill(~valid, -torch.inf), dim=-1) - real[:, 0]
    rank = (lp * live).sum() / live.sum().clamp_min(1)

    def center(x):
        mu = x.masked_fill(~valid, 0.).sum(-1) / n
        return (x - mu[:, None]).masked_fill(~valid, 0.)

    r, w = center(real.detach()), center(wrong)
    rr, ww = r.square().sum(-1) / n, w.square().sum(-1) / n
    corr = ((r * w).sum(-1) / n).square() / (rr.clamp_min(1e-6) * ww.clamp_min(1e-6))
    anti_live = live & has_swap

    def average(x, mask):
        return (x * mask).sum() / mask.sum().clamp_min(1)

    spread = average(torch.log1p(ww / (rr + 1)), anti_live)
    drift = average(corr, anti_live & (n >= 3))
    truth = average(F.relu(w[:, 0]), anti_live)
    return rank, spread, drift, truth


def objective(model, bank, roles, visits, partners, width, anti_weight):
    size = bank["target"].size(0)
    i = visits.clamp_min(0)
    owners = i % size
    spec, donors = resident_inputs(bank, bank["views"].flatten(0, 1)[i], bank["donors"].flatten(0, 1)[i])
    formula = bank["formula"][owners]
    state, prior, residual = model(spec, formula, donors)
    perm = partners.clamp_min(0).long()
    _, neg = model.bit_logits_from_query(state.h_query[perm], state.analog_support[perm],
                                         spec.analog_valid[perm], formula, donors[perm])
    candidates = roles["rival"][owners]
    right = sparse_scores(residual, candidates, roles["fp_off"], roles["fp_idx"], width) / TEMP
    wrong = sparse_scores(neg, candidates, roles["fp_off"], roles["fp_idx"], width) / TEMP
    active = visits >= 0
    rank, spread, drift, truth = contrastive_terms(right, wrong, candidates >= 0, active, partners >= 0)
    target = unpack_bits(bank["target"][owners]).float()
    n = active.sum().clamp_min(1)

    def bce(law):
        return (F.binary_cross_entropy_with_logits(law, target, reduction="none").mean(-1) * active).sum() / n

    prior_bce, post_bce = bce(prior), bce(prior.detach() + residual)
    anti = .5 * spread + .5 * drift + .25 * truth
    val = rank + BCE_WEIGHT * (prior_bce + post_bce) + anti_weight * anti
    return val, torch.stack((rank, spread, drift, truth, prior_bce, post_bce)).detach()


def load_roles(args, bank_meta, positive_proof):
    proofs = json.loads((args.roles / "roles.json").read_text())
    if (proofs["format"] != 1 or proofs["binding"] != bank_meta["binding"]["corpus"]
            or proofs["pack_sha"] != receipt.file_digest(args.pack / "pack.json")
            or proofs["expanded_sha"] != positive_proof["file"]):
        raise ValueError("the signed list and swap tape differs from resident target roles")
    values = {}
    for key in FILES:
        file = args.roles / f"{key}.npy"
        if file.stat().st_size != proofs["files"][key]["bytes"]:
            raise ValueError(f"tampered resident role array: {key}")
        values[key] = torch.from_numpy(np.load(file, mmap_mode="c", allow_pickle=False)).cuda()
    if values["rival"].shape != (bank_meta["owners"], K) or values["visit"].shape[1] != BATCH:
        raise ValueError("listwise role geometry changed")
    return values, proofs["counts"]


def fit(args):
    start = time.perf_counter()
    torch.manual_seed(SEED)
    meta, bank = load_bank(args.pack)
    extra = append_targets(bank, meta, args.targets)
    roles, census = load_roles(args, meta, extra)
    payload = torch.load(args.warmstart, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT or payload["fit_binding"] != meta["binding"] or payload["extra_families"] != extra:
        raise ValueError("model warmstart differs from the V4 expanded-bit checkpoint recipe")
    cfg = SpecWorldConfig(**payload["config"])
    model = SubstructureTrunk(cfg, n_adducts=len(meta["vocab"]), bits=BITS, aligned_donors=True).cuda()
    model.load_state_dict(payload["model"])
    names = ("rank", "null_spread", "null_corr2", "null_truth_hinge", "prior_bce", "posterior_bce")
    params = list(model.parameters())
    lr, ctl = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(param_groups(params, model, .02), lr=lr, capturable=True, fused=True)
    ema = EMA(params, .996, fused=True)
    budget = args.profile_steps or len(roles["visit"])
    v, p = torch.empty_like(roles["visit"][0]), torch.empty_like(roles["swap"][0])
    observed = torch.empty(len(names), device="cuda")
    width = census["max_bits"]
    run = torch.compile(lambda: objective(model, bank, roles, v, p, width, ctl), fullgraph=True)
    schedule = SimpleNamespace(lr=.00015, min_lr_frac=.1)

    def load_step(step):
        v.copy_(roles["visit"][step])
        p.copy_(roles["swap"][step])
        lr.fill_(lr_at(step, len(roles["visit"]), 100, schedule))
        ctl.fill_(SWAP_WEIGHT * min(step / 300., 1.))

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, metrics = run()
        torch._assert_async(torch.isfinite(loss), "nonfinite signed list loss")
        loss.backward()
        opt.step()
        ema.update()
        observed.copy_(metrics)

    side = torch.cuda.Stream()
    for i in range(3):
        load_step(i)
        eager(update, side)
    torch.cuda.synchronize()
    graph = capture(update)
    torch.cuda.synchronize()
    ready = time.perf_counter()
    print(json.dumps({"start_s": ready - start, "steps": budget, **census}), flush=True)
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    stats = []
    for step in range(3, budget):
        load_step(step)
        graph.replay()
        if (step + 1) % (8 if args.profile_steps else 250) == 0 or step + 1 == budget:
            row = {"step": step + 1, "wall_s": time.perf_counter() - ready,
                   **dict(zip(names, observed.tolist(), strict=True))}
            stats.append(row)
            print(json.dumps(row), flush=True)
    end.record()
    end.synchronize()
    live = roles["visit"][:budget] >= 0
    visits = int(live.sum())
    epochs = budget // (len(roles["visit"]) // meta["passes"])
    if not args.profile_steps and (visits != meta["owners"] * meta["passes"] or epochs != meta["passes"]):
        raise ValueError("signed visit plan lost owners across the four passes")
    report = {
        "format": FORMAT, "arm": "listwise-v5", "bits": BITS,
        "config": asdict(cfg), "adduct_vocab": meta["vocab"], "fit_binding": meta["binding"],
        "extra_families": extra, "warmstart": receipt.file_digest(args.warmstart),
        "role_receipt": receipt.file_digest(args.roles / "roles.json"), "coverage": census,
        "max_peaks": PEAKS, "max_scans": SCANS, "analog_peaks": ANALOG_PEAKS,
        "steps": budget, "owner_visits": visits, "epochs_completed": epochs,
        "startup_s": ready - start, "replay_wall_s": time.perf_counter() - ready,
        "replay_cuda_s": begin.elapsed_time(end) / 1000, "metrics": stats,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.profile_steps:
        with ema.applied():
            save_atomic({**report, "model": model.state_dict()}, args.out / "ema.pt")
    (args.out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "targets", "roles", "warmstart", "out"):
        parser.add_argument("--" + key, type=lambda s: check_unsealed(Path(s)), required=True)
    parser.add_argument("--profile-steps", type=int, default=0)
    args = parser.parse_args()
    use_expandable_segments()
    use_blocking_sync()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("requires signed native BF16 GPU admission")
    fit(args)
