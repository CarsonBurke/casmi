"""Fit native listwise and swapped-spectrum 8,192-bit SpecWorld retrieval."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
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
from scripts.specworld.substructure_families import BITS, CANDIDATE_L2_SCALE, FORMAT, append_targets
from scripts.specworld.train_substructure_v2 import load_bank, resident_inputs

TEMP = 8.
BCE_WEIGHT = 4.
SWAP_WEIGHT = .5
V6_SWAP_WEIGHT = 1.75
V6_CE_DROP = .35
V6_ANALOG_DROP = .30
V7_CE_DROP = .50
V7_SWAP_WEIGHT = 2.
V7_K = 32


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


def mask_acquisition(spec, drop_ce, drop_analog):
    """Mask entire CE triplets and use one donor validity mask for both towers."""
    return replace(spec, scan_ce=spec.scan_ce.masked_fill(drop_ce[:, None, None], float("nan")),
                   analog_valid=spec.analog_valid & ~drop_analog)


def objective(model, bank, roles, visits, partners, width, anti_weight, *, recipe="v5"):
    size = bank["target"].size(0)
    i = torch.where(visits >= 0, visits, roles["pad_owner"]) if "pad_owner" in roles else visits.clamp_min(0)
    owners = i % size
    views = roles.get("views", bank["views"]).flatten(0, 1)[i]
    contexts = roles.get("donors", bank["donors"]).flatten(0, 1)[i]
    spec, donors = resident_inputs(bank, views, contexts)
    if recipe != "v5":
        ce_drop = V7_CE_DROP if recipe == "v7" else V6_CE_DROP
        spec = mask_acquisition(spec, torch.rand_like(spec.scan_ce[:, 0, 0]) < ce_drop,
                                torch.rand(spec.analog_valid.shape, device=i.device) < V6_ANALOG_DROP)
    formula = bank["formula"][owners]
    state, prior, residual = model(spec, formula, donors)
    perm = partners.clamp_min(0).long()
    _, neg = model.bit_logits_from_query(state.h_query[perm], state.analog_support[perm],
                                         spec.analog_valid[perm], formula, donors[perm])
    candidates = roles["rival"][owners]
    offsets, indices = roles["fp_off"], roles["fp_idx"]
    right = sparse_scores(residual, candidates, offsets, indices, width)
    wrong = sparse_scores(neg, candidates, offsets, indices, width)
    if recipe == "v7":
        scale = roles["inv_norm"][candidates.clamp_min(0).long()]
        right, wrong = right * scale, wrong * scale
    right, wrong = right / TEMP, wrong / TEMP
    active = visits >= 0
    rank, spread, drift, truth = contrastive_terms(right, wrong, candidates >= 0, active, partners >= 0)
    target = unpack_bits(bank["target"][owners]).float()
    n = active.sum().clamp_min(1)

    def bce(law):
        return (F.binary_cross_entropy_with_logits(law, target, reduction="none").mean(-1) * active).sum() / n

    prior_bce, post_bce = bce(prior), bce(prior.detach() + residual)
    base = rank + BCE_WEIGHT * (prior_bce + post_bce)
    if recipe != "v5":
        val = base + anti_weight * (.5 * spread + .5 * drift) + (.25 * SWAP_WEIGHT) * truth
    else:
        val = base + anti_weight * (.5 * spread + .5 * drift + .25 * truth)
    return val, torch.stack((rank, spread, drift, truth, prior_bce, post_bce)).detach()


def load_roles(args, bank_meta, positive_proof):
    proofs = json.loads((args.roles / "roles.json").read_text())
    if (proofs["format"] != 1 or proofs["binding"] != bank_meta["binding"]["corpus"]
            or proofs["pack_sha"] != receipt.file_digest(args.pack / "pack.json")
            or proofs["expanded_sha"] != positive_proof["file"]):
        raise ValueError("the signed list and swap tape differs from resident target roles")
    values = {}
    v7 = args.recipe == "v7"
    passes = proofs.get("passes", bank_meta["passes"])
    width = V7_K if v7 else K
    if (proofs.get("bag_size", K) != width
            or passes != (6 if v7 else bank_meta["passes"])):
        raise ValueError("signed rival or acquisition plan differs from the recipe")
    for key in (*FILES, "views", "donors") if v7 else FILES:
        file = args.roles / f"{key}.npy"
        if receipt.file_digest(file) != proofs["files"][key]:
            raise ValueError(f"tampered resident role array: {key}")
        values[key] = torch.from_numpy(np.load(file, mmap_mode="c", allow_pickle=False)).cuda()
    if values["rival"].shape != (bank_meta["owners"], width) or values["visit"].shape[1] != BATCH:
        raise ValueError("listwise role geometry changed")
    if v7:
        for key, columns in (("views", SCANS), ("donors", 8)):
            if values[key].shape != (passes, bank_meta["owners"], columns):
                raise ValueError(f"extended signed {key} geometry changed")
        count = values["fp_off"].diff().float()
        values["inv_norm"] = CANDIDATE_L2_SCALE * count.clamp_min(1).rsqrt()
    return values, proofs["counts"], passes


def fit(args):
    start = time.perf_counter()
    v6 = args.recipe == "v6"
    v7 = args.recipe == "v7"
    torch.manual_seed(SEED)
    meta, bank = load_bank(args.pack)
    extra = append_targets(bank, meta, args.targets)
    fold_scope = None
    fitted = meta["owners"]
    if getattr(args, "fold_roles", None) is None:
        if args.roles is None:
            raise ValueError("a nonfold fit needs the archived role packs")
        roles, census, passes = load_roles(args, meta, extra)
        role_digest = receipt.file_digest(args.roles / "roles.json")
    else:
        from scripts.specworld.substructure_fold_roles import BCE_PASSES, V7_PASSES, upload_fold

        passes = V7_PASSES if v7 else BCE_PASSES
        fold_scope, active, roles, max_bits = upload_fold(
            args.fold_roles, args.hold_fold, args.pack, meta, extra, width=V7_K if v7 else K, passes=passes,
        )
        fitted = len(active)
        census = {"max_bits": max_bits, "owners": fitted}
        role_digest = fold_scope["manifest"]
        if v7:
            roles["inv_norm"] = CANDIDATE_L2_SCALE * roles["fp_off"].diff().float().clamp_min(1).rsqrt()
    payload = torch.load(args.warmstart, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT or payload["fit_binding"] != meta["binding"] or payload["extra_families"] != extra:
        raise ValueError("model warmstart differs from the V4 expanded-bit checkpoint recipe")
    if payload.get("fold_scope") != fold_scope:
        raise ValueError("every warm ancestor must share the exact held family complement")
    if fold_scope is not None and not (v6 or v7) and (payload.get("arm") or "warmstart" in payload):
        raise ValueError("fold v5 requires its random-initialized expanded BCE precursor")
    if v6 and (payload.get("arm") != "listwise-v5" or payload.get("role_receipt") != role_digest):
        raise ValueError("v6 continuation requires the verified v5 checkpoint and its signed role tape")
    if v7 and payload.get("arm") != "listwise-v6":
        raise ValueError("v7 requires a fully unfrozen continuation from v6")
    cfg = SpecWorldConfig(**payload["config"])
    model = SubstructureTrunk(cfg, n_adducts=len(meta["vocab"]), bits=BITS, aligned_donors=True).cuda()
    model.load_state_dict(payload["model"])
    names = ("rank", "null_spread", "null_corr2", "null_truth_hinge", "prior_bce", "posterior_bce")
    params = list(model.parameters())
    lr, ctl = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(param_groups(params, model, .02), lr=lr, capturable=True, fused=True)
    ema = EMA(params, .996, fused=True)
    signed_steps = len(roles["visit"])
    steps_per_epoch, rem = divmod(signed_steps, passes)
    if rem:
        raise ValueError("signed visit tape does not contain complete epochs")
    epochs_requested = args.epochs if v6 else passes
    total_steps = epochs_requested * steps_per_epoch
    budget = args.profile_steps or total_steps
    v, p = torch.empty_like(roles["visit"][0]), torch.empty_like(roles["swap"][0])
    observed = torch.empty(len(names), device="cuda")
    width = census["max_bits"]
    run = torch.compile(lambda: objective(model, bank, roles, v, p, width, ctl, recipe=args.recipe), fullgraph=True)
    schedule = SimpleNamespace(lr={"v5": .00015, "v6": .00010, "v7": .00025}[args.recipe], min_lr_frac=.1)
    swap = V7_SWAP_WEIGHT if v7 else V6_SWAP_WEIGHT

    def load_step(step):
        v.copy_(roles["visit"][step % signed_steps])
        p.copy_(roles["swap"][step % signed_steps])
        lr.fill_(lr_at(step, total_steps, 100, schedule))
        ramp = min(step / 300., 1.)
        ctl.fill_(SWAP_WEIGHT + (swap - SWAP_WEIGHT) * ramp if v6 or v7 else SWAP_WEIGHT * ramp)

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
    extension = None
    cadence = 8 if args.profile_steps else (50 if v6 or v7 else 250)
    for step in range(3, budget):
        load_step(step)
        graph.replay()
        done = step + 1
        if done % cadence == 0 or done == budget or ((v6 or v7) and done % steps_per_epoch == 0):
            row = {"step": step + 1, "wall_s": time.perf_counter() - ready,
                   **dict(zip(names, observed.tolist(), strict=True))}
            stats.append(row)
            print(json.dumps(row), flush=True)
        if v6 and not args.profile_steps and epochs_requested > 4 and done == 4 * steps_per_epoch:
            before, after = stats[-17:-9], stats[-9:-1]
            deltas = {k: median(row[k] for row in after) - median(row[k] for row in before)
                      for k in ("rank", "null_corr2")}
            extension = {"continue_to_six": deltas["rank"] < -.015 or deltas["null_corr2"] < -.005,
                         "late_epoch4_delta": deltas}
            print(json.dumps({"epoch4": extension}), flush=True)
            if not extension["continue_to_six"]:
                budget = done
                break
    end.record()
    end.synchronize()
    cycles, end_step = divmod(budget, signed_steps)
    live_per_cycle = int((roles["visit"] >= 0).sum()) if cycles else 0
    visits = cycles * live_per_cycle + int((roles["visit"][:end_step] >= 0).sum())
    epochs = budget // steps_per_epoch
    final_epochs = 4 if extension and not extension["continue_to_six"] else epochs_requested
    if not args.profile_steps and (visits != fitted * final_epochs or epochs != final_epochs):
        raise ValueError("signed visit plan lost owners across complete passes")
    report = {
        "format": FORMAT, "arm": f"listwise-{args.recipe}", "bits": BITS,
        "config": asdict(cfg), "adduct_vocab": meta["vocab"], "fit_binding": meta["binding"],
        "extra_families": extra, "warmstart": receipt.file_digest(args.warmstart),
        "role_receipt": role_digest, "coverage": census,
        "max_peaks": PEAKS, "max_scans": SCANS, "analog_peaks": ANALOG_PEAKS,
        "steps": budget, "owner_visits": visits, "epochs_completed": epochs,
        "startup_s": ready - start, "replay_wall_s": time.perf_counter() - ready,
        "replay_cuda_s": begin.elapsed_time(end) / 1000, "metrics": stats,
    }
    if fold_scope is not None:
        report["fold_scope"] = fold_scope
    if v6:
        report["treatment"] = {"ce_dropout": V6_CE_DROP, "analog_slot_dropout": V6_ANALOG_DROP,
                               "swap_weight": V6_SWAP_WEIGHT, "null_truth_weight": .25 * SWAP_WEIGHT,
                               "signed_views": meta["passes"], "lr": schedule.lr}
        report["epoch4_gate"] = extension
    if v7:
        report["candidate_l2"] = True
        report["treatment"] = {"ce_dropout": V7_CE_DROP, "analog_slot_dropout": V6_ANALOG_DROP,
                               "swap_weight": V7_SWAP_WEIGHT, "null_truth_weight": .25 * SWAP_WEIGHT,
                               "signed_views": passes, "lr": schedule.lr, "bag_size": V7_K,
                               "l2_score_scale": CANDIDATE_L2_SCALE}
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.profile_steps:
        with ema.applied():
            save_atomic({**report, "model": model.state_dict()}, args.out / "ema.pt")
    (args.out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "targets", "warmstart", "out"):
        parser.add_argument("--" + key, type=lambda s: check_unsealed(Path(s)), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--roles", type=lambda s: check_unsealed(Path(s)))
    source.add_argument("--fold-roles", type=lambda s: check_unsealed(Path(s)))
    parser.add_argument("--hold-fold", type=int, choices=range(4))
    parser.add_argument("--profile-steps", type=int, default=0)
    parser.add_argument("--recipe", choices=("v5", "v6", "v7"), default="v5")
    parser.add_argument("--epochs", type=int, choices=(4, 6), default=6)
    args = parser.parse_args()
    if (args.fold_roles is None) != (args.hold_fold is None):
        parser.error("--fold-roles and --hold-fold are required together")
    use_expandable_segments()
    use_blocking_sync()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("requires signed native BF16 GPU admission")
    fit(args)
