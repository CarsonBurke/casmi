"""Profile or fit the guarded Spec2FP reader with resident CUDA batches."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from casmi import receipt, usage
from casmi.cuda_graph import capture, use_blocking_sync, use_expandable_segments
from casmi.spec2fp.fingerprints import BITS, family_weights
from casmi.spec2fp.model import Evidence, SharedSpec2FP, Spec2FP
from casmi.spec2fp.odds import list_logits
from scripts.spec2fp.pack import STRATA, stamp

TENSORS = ("group_start", "group_count", "group_owner", "formula", "fingerprint", "contrast_target",
           "contrast_group", "mz", "precursor", "weight", "ce", "adduct", "fragment", "flags")


def unpack(packed: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2)


def cap_enveda(keep: torch.Tensor, enveda: torch.Tensor) -> torch.Tensor:
    # E180 <= 25% is equivalent to at most one E180 scan per three public scans.
    budget = torch.where(enveda, 0, keep).sum() // 3 - enveda.sum()
    extras = torch.where(enveda, keep - 1, 0)
    allowed = (budget - (extras.cumsum(0) - extras)).clamp_min(0)
    return torch.where(enveda, 1 + torch.minimum(extras, allowed), keep)


def sample(pack: dict[str, torch.Tensor], groups: torch.Tensor, lane: torch.Tensor,
           positions: torch.Tensor, enveda: torch.Tensor) -> tuple[Evidence, torch.Tensor, torch.Tensor]:
    n = len(groups)
    counts = pack["group_count"][groups].long()
    start = pack["group_start"][groups].long()
    first = (torch.rand(n, device=groups.device) * counts).long()
    second = (first + 1 + (torch.rand(n, device=groups.device) * (counts - 1)).long()) % counts
    third = (3 - first - second) % counts
    # Uniform scan-count dropout. One-scan inputs retain their top 64 peaks.
    keep = cap_enveda(1 + (torch.rand(n, device=groups.device) * counts).long(), enveda)
    three = keep == 3
    scans = torch.stack((first, torch.where(three, second, first),
                         torch.where(three, third, second)), dim=1)
    indices = start[:, None] + scans[:, lane]
    peak = positions + ((lane == 1) & ~three[:, None]).long() * 32
    flags = pack["flags"][indices, peak]
    valid = ((flags > 0) & ((lane != 2) | (keep[:, None] > 1))
             & ((torch.rand(flags.shape, device=groups.device) >= 0.08) | (positions == 0)))
    weight = pack["weight"][indices, peak] * torch.exp(0.15 * torch.randn(flags.shape, device=groups.device))
    scan_ce = pack["ce"][start[:, None] + scans].float()
    ce = scan_ce + (scan_ce > 0) * (3 * torch.randn_like(scan_ce))
    owner = pack["group_owner"][groups].long()
    return Evidence(pack["formula"][owner], pack["fragment"][indices, peak], flags == 2,
                    pack["mz"][indices, peak], pack["precursor"][indices].float(),
                    weight, ce[:, lane], pack["adduct"][indices], valid), owner, keep


def objective(model: Spec2FP, pack: dict[str, torch.Tensor], size: tuple[int, int, int], contrast_count: int,
              lane: torch.Tensor, positions: torch.Tensor, shifts: torch.Tensor, weights: torch.Tensor,
              enveda: torch.Tensor) -> tuple[torch.Tensor, ...]:
    device = shifts.device
    stratum_sizes = pack["stratum_sizes"]
    offsets = pack["stratum_offsets"]
    main = torch.cat([(torch.rand(n, device=device) * stratum_sizes[i]).long() + offsets[i]
                      for i, n in enumerate(size)])
    c_idx = torch.randint(len(pack["contrast_group"]), (contrast_count,), device=device)
    groups = torch.cat((main, pack["contrast_group"][c_idx].long()))
    evidence, owners, keep = sample(pack, groups, lane, positions, enveda)
    laws = model(evidence)
    n = len(main)
    target = unpack(pack["fingerprint"][owners[:n]], shifts).float()
    prior, delta = laws.prior[:n].float(), laws.residual[:n].float()
    posterior_loss = F.binary_cross_entropy_with_logits(prior.detach() + delta, target, weights)
    prior_loss = F.binary_cross_entropy_with_logits(prior, target, weights)

    roster = pack["contrast_target"][c_idx].long()
    rivals = unpack(pack["fingerprint"][roster.clamp_min(0)], shifts)
    candidate = model.candidate_latent(rivals)
    compat = (candidate.float() * laws.contrast[n:, None].float()).sum(-1) * 16
    contrast_loss = -F.log_softmax(compat.masked_fill(roster < 0, -torch.inf), dim=-1)[:, 0].mean()
    return (prior_loss + posterior_loss + 0.10 * contrast_loss, prior_loss, posterior_loss, contrast_loss,
            (keep * enveda).sum(), keep.sum())


def shared_objective(model: SharedSpec2FP, pack: dict[str, torch.Tensor], size: tuple[int, int, int],
                     contrast_count: int, lane: torch.Tensor, positions: torch.Tensor,
                     shifts: torch.Tensor, weights: torch.Tensor, enveda: torch.Tensor) -> tuple[torch.Tensor, ...]:
    device = shifts.device
    main = torch.cat([(torch.rand(n, device=device) * pack["stratum_sizes"][i]).long()
                      + pack["stratum_offsets"][i] for i, n in enumerate(size)])
    native = pack["native_lists"]
    native_count = contrast_count // 2
    np_stop = pack["measured_np_stop"]
    measured_np = round(.65 * (contrast_count - native_count))
    other_count = contrast_count - native_count - measured_np
    c_idx = torch.cat((torch.randint(native, (native_count,), device=device),
                       torch.randint(native, np_stop, (measured_np,), device=device),
                       torch.randint(np_stop, len(pack["contrast_group"]), (other_count,), device=device)))
    groups = torch.cat((main, pack["contrast_group"][c_idx].long()))
    evidence, owners, keep = sample(pack, groups, lane, positions, enveda)
    law = model(evidence)
    target = unpack(pack["fingerprint"][owners], shifts).float()
    prior_loss = F.binary_cross_entropy_with_logits(law.prior, target, weights)
    posterior_loss = F.binary_cross_entropy_with_logits(law.prior + law.residual, target, weights)

    roster = pack["contrast_target"][c_idx].long()
    valid = roster >= 0
    rivals = unpack(pack["fingerprint"][roster.clamp_min(0)], shifts)
    llr = list_logits(rivals, law.residual[len(main):], weights, valid)
    candidate = model.candidate_latent(rivals)
    cosine = (candidate.float() * law.contrast[len(main):, None].float()).sum(-1)
    exact_loss = -F.log_softmax(llr.masked_fill(~valid, -torch.inf), dim=-1)[:, 0].mean()
    mixed_loss = -F.log_softmax((llr + 8 * cosine).masked_fill(~valid, -torch.inf), dim=-1)[:, 0].mean()
    return (0.5 * (prior_loss + posterior_loss) + 0.65 * exact_loss + 0.35 * mixed_loss,
            prior_loss, posterior_loss, exact_loss, mixed_loss, (keep * enveda).sum(), keep.sum())


def load_pack(path: Path) -> tuple[dict[str, torch.Tensor], dict, list[str]]:
    metadata = json.loads((path / "pack.json").read_text())
    if metadata["format"] != 1 or metadata["bits"] != BITS or metadata["peaks"] != 64:
        raise ValueError("the resident fit pack uses an incompatible layout")
    proof = json.loads(path.with_suffix(".verified.json").read_text())
    binding = receipt.file_digest(path / "pack.json")
    if proof["pack"] != binding:
        raise ValueError("CPU verification belongs to a different fit pack")
    pack = {}
    for name in TENSORS:
        file = path / f"{name}.npy"
        if stamp(file) != proof["stamps"][file.name]:
            raise ValueError(f"the resident {name} array has a different size from the signed pack")
        arr = np.load(file, mmap_mode="c", allow_pickle=False)
        pack[name] = torch.from_numpy(arr).to("cuda")
    # Groups are physically sorted by alphabetical stratum in the pack.
    boundaries = np.cumsum([0, *(metadata["strata"][s] for s in sorted(STRATA))])
    starts = dict(zip(sorted(STRATA), boundaries[:-1], strict=True))
    pack["stratum_sizes"] = torch.tensor([metadata["strata"][s] for s in STRATA], device="cuda")
    pack["stratum_offsets"] = torch.tensor([starts[s] for s in STRATA], device="cuda")
    adducts = (Path("data/corpus/spectra_store") / "adducts.txt").read_text().split("\n")
    return pack, binding, adducts


def attach_lists(pack: dict, binding: dict, path: Path) -> dict:
    manifest = path / "lists.json"
    meta = json.loads(manifest.read_text())
    if meta["pack"] != binding:
        raise ValueError("the expanded contrastive lists bind another resident pack")
    for name in ("contrast_group", "contrast_target"):
        file = path / f"{name}.npy"
        if stamp(file) != meta["stamps"][file.name]:
            raise ValueError(f"the signed list array {file.name} changed")
        pack[name] = torch.from_numpy(np.load(file, mmap_mode="c", allow_pickle=False)).cuda()
    pack["native_lists"] = int(meta["native_lists"])
    np_start, np_stop = meta["strata"]["public_np"]["measured_slice"]
    if np_start != pack["native_lists"]:
        raise ValueError("the native and natural-product list ranges are not adjacent")
    pack["measured_np_stop"] = int(np_stop)
    if not 0 < pack["native_lists"] < np_stop < len(pack["contrast_group"]):
        raise ValueError("shared-objective batches require both native and additional measured lists")
    return receipt.file_digest(manifest)


def fit(path: Path, out: Path, updates: int, batch: int, profile: bool, architecture: str,
        lists: Path | None) -> dict:
    if batch < 32 or batch % 8 or updates < 1 or (profile and updates != 50):
        raise ValueError("expected a positive update budget and a batch divisible by eight; profile uses 50 steps")
    started = monotonic()
    use_expandable_segments()
    use_blocking_sync()
    torch.manual_seed(20261124)
    pack, binding, adducts = load_pack(path)
    shared = architecture == "shared"
    if shared != (lists is not None):
        raise ValueError("the shared reader requires its verified expanded list sidecar")
    lists_binding = attach_lists(pack, binding, lists) if shared else None
    torch.cuda.synchronize()
    staged = monotonic()
    print(f"resident input arrays placed in {staged - started:.3f} s", flush=True)

    model_class = SharedSpec2FP if shared else Spec2FP
    model = model_class(BITS, len(adducts)).cuda()
    initial_lr = 3e-4 if shared else 4e-4
    lr = torch.tensor(initial_lr, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, fused=True, capturable=True)
    contrast = batch // (2 if shared else 8)
    main = batch - contrast
    np_count, public_count = round(.55 * main), round(.25 * main)
    split = np_count, public_count, main - np_count - public_count
    idx = torch.arange(batch, device="cuda")
    enveda = (idx >= np_count + public_count) & (idx < main)
    kwargs = (model, pack, split, contrast, torch.arange(3, device="cuda").repeat_interleave(32),
              torch.arange(32, device="cuda").repeat(3), torch.arange(8, device="cuda", dtype=torch.uint8),
              torch.from_numpy(family_weights()).cuda(), enveda)
    compiled = torch.compile(shared_objective if shared else objective, fullgraph=True)
    loss_names = ("total", "prior", "posterior", "llr_list", "mixed_list") if shared else (
        "total", "prior", "posterior", "contrast")
    losses = len(loss_names)
    totals = torch.zeros(losses + 2, device="cuda")

    def update() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            values = compiled(*kwargs)
        values[0].backward()
        optimizer.step()
        with torch.no_grad():
            for i, value in enumerate(values):
                totals[i].add_(value)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            update()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    primed = monotonic()
    print(f"compiled and primed three updates in {primed - staged:.3f} s", flush=True)
    graph = capture(update)
    totals.zero_()
    torch.cuda.synchronize()

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    replay_started = monotonic()
    begin.record()
    for step in range(updates):
        if step % 32 == 0:
            fraction = step / updates
            lr.fill_(initial_lr * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2))
        graph.replay()
        if not profile and (step + 1) % 256 == 0:
            print(f"{step + 1}/{updates} mean {loss_names} = "
                  f"{(totals[:losses] / (step + 1)).tolist()}", flush=True)
    end.record()
    end.synchronize()
    replay_seconds = monotonic() - replay_started
    means = (totals[:losses] / updates).tolist()
    enveda_scans, all_scans = map(int, totals[losses:].tolist())
    if 4 * enveda_scans > all_scans:
        raise ValueError("training exceeded the registered acquisition cap")
    optimizer_updates = int(optimizer.state[next(model.parameters())]["step"].item())
    if optimizer_updates != updates + 3:
        raise ValueError(f"expected {updates + 3} optimizer updates, measured {optimizer_updates}")
    if not np.isfinite(means).all():
        raise ValueError("non-finite Spec2FP objective")
    result = {"architecture": architecture, "lists": lists_binding, "loss_names": loss_names, "pack": binding, "updates": updates, "priming_updates": 3, "batch": batch,
              "base_stratum_sizes": split, "contrast_per_batch": contrast,
              "scan_occurrences": all_scans, "enveda_scan_occurrences": enveda_scans,
              "load_seconds": staged - started, "compile_prime_seconds": primed - staged,
              "capture_seconds": replay_started - primed, "replay_seconds": replay_seconds,
              "cuda_event_seconds": begin.elapsed_time(end) / 1000,
              "cuda_allocated_peak": torch.cuda.max_memory_allocated(),
              "cuda_reserved_peak": torch.cuda.max_memory_reserved(), "mean_losses": means,
              "device": torch.cuda.get_device_name(), "sources": receipt.source_digests()}
    if not profile:
        checkpoint = out / "model.pt"
        torch.save({"state": model.state_dict(), "adducts": adducts, "bits": BITS,
                    "updates": updates, "pack": binding, "architecture": architecture, "lists": lists_binding}, checkpoint)
        result["checkpoint"] = receipt.file_digest(checkpoint)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--updates", required=True, type=int)
    p.add_argument("--batch", default=256, type=int)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--architecture", choices=("independent", "shared"), default="independent")
    p.add_argument("--lists", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        result = fit(args.pack, args.out, args.updates, args.batch, args.profile, args.architecture, args.lists)
    result["usage"] = scope.report()
    receipt.write(args.out / "fit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "sources"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
