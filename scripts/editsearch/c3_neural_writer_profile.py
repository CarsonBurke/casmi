"""Time and qualify batched decoding on the signed clean-z prompt tape."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import batched, chain
from math import ceil
from pathlib import Path
from time import monotonic

import torch
from torch.profiler import ProfilerActivity, profile

from casmi import receipt
from casmi.device import cuda_autocast
from scripts.bench.inverse_score_profile import device_times
from scripts.editsearch.c3_neural_writer import (
    Q_BATCH,
    SNAPSHOT,
    WIDTH,
    DecodeSampler,
    Wave,
    decode_blocks,
    decode_inputs,
)

OLD_BATCH = 6
MAX_FULL_SECONDS = 285
MIN_BUSY = .80


def split(wave: Wave) -> list[Wave]:
    return [Wave(rows, offsets, wave.repeats)
            for rows, offsets in zip(batched(wave.prompts, OLD_BATCH), batched(wave.offsets, OLD_BATCH), strict=True)]


def synchronize() -> float:
    torch.cuda.synchronize()
    return monotonic()


def compare_prefix(base: DecodeSampler, grouped: DecodeSampler, wave: Wave) -> dict:
    rows = wave.prompts[:OLD_BATCH]
    heavy = base.bind(rows)
    grouped_heavy = grouped.bind(rows)
    for sam, counts in ((base, heavy), (grouped, grouped_heavy)):
        sam.workspace.reset(counts)
    with cuda_autocast(base.device, base.amp, cache_enabled=False):
        token = base.workspace.token
        errors = []
        for _ in range(6):
            a, b = (sam.model.step(token, sam.workspace.remaining, sam.workspace.cond_cache).float()
                    for sam in (base, grouped))
            errors.append((a.log_softmax(-1) - b.log_softmax(-1)).flatten())
            token = a.argmax(-1)
            for sam in (base, grouped):
                sam.workspace.remaining.sub_(sam.model.token_atoms[token])
    diff = torch.cat(errors)
    return {"max": diff.abs().max().item(), "rms": diff.square().mean().sqrt().item(), "tokens": diff.numel()}


def warm(sampler: DecodeSampler, wave: Wave) -> float:
    began = synchronize()
    heavy = sampler.bind(wave.prompts)
    sampler.workspace.capture(heavy)
    # A first replay materializes the same buffers the steady path uses.
    sampler.draw(wave._replace(repeats=1))
    return synchronize() - began


def timed(sampler: DecodeSampler, waves: list[Wave]) -> float:
    start = synchronize()
    for wave in waves:
        sampler.draw(wave)
    return synchronize() - start


@torch.inference_mode()
def measure(data: Path, prompts: Path, release: Path, out: Path):
    began = monotonic()
    model, vocab, requests, prompt = decode_inputs(data, prompts, release)
    loaded = synchronize() - began
    all_waves = list(chain.from_iterable(decode_blocks(requests, Q_BATCH)))
    by_repeat = Counter(wave.repeats for wave in all_waves)
    # One full matched batch near the centre of each actual repetition group.
    panels = {}
    for repeats in sorted(by_repeat, reverse=True):
        full = [w for w in all_waves if w.repeats == repeats and len(w.prompts) == Q_BATCH]
        panels[repeats] = full[len(full) // 2]
    old = DecodeSampler(model, vocab, prompt, OLD_BATCH, grouped=False)
    paired = DecodeSampler(model, vocab, prompt, OLD_BATCH, grouped=True)
    parity = [compare_prefix(old, paired, wave) for wave in panels.values()]
    paired.close()
    del paired
    fast = DecodeSampler(model, vocab, prompt, Q_BATCH, grouped=True)
    steady = {"old": {}, "grouped": {}}
    first = next(iter(panels.values()))
    setup = {"old": warm(old, split(first)[0]), "grouped": warm(fast, first)}
    for repeats, wave in panels.items():
        for name, sampler, waves in (("old", old, split(wave)), ("grouped", fast, [wave]),
                                     ("grouped", fast, [wave]), ("old", old, split(wave))):
            steady[name].setdefault(repeats, []).append(timed(sampler, waves))
        print(f"{repeats=} old={steady['old'][repeats]} grouped={steady['grouped'][repeats]}", flush=True)
    old.close()
    del old
    torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        profile_wall = timed(fast, [panels[min(panels)]])
    stats = device_times(trace)
    stats["busy"] = stats["busy_seconds"] / profile_wall
    kernels = Counter(event.name for event in trace.events() if event.device_type == torch.autograd.DeviceType.CUDA)
    stats["attention_kernels"] = {name[:160]: n for name, n in kernels.items()
                                  if any(fragment in name.lower() for fragment in ("fmha", "attention", "flash"))}
    fast_reserved = torch.cuda.max_memory_reserved()
    fast.close()

    # Use the slower observation in each repetition group and a sealed-I/O margin.
    estimated_full = loaded + setup["grouped"] + 12 + sum(
        by_repeat[r] * max(steady["grouped"][r]) for r in by_repeat)
    passed = (all(p["max"] <= .25 and p["rms"] <= .03 for p in parity)
              and estimated_full <= MAX_FULL_SECONDS and stats["busy"] >= MIN_BUSY)
    # Include the non-allocator CUDA context, then reserve the project margin.
    full_vram = ceil((fast_reserved / 2**30 + .45) * 1.25 * 4) / 4
    measured = {"prompt_count": len(requests), "attempts": requests["quanta"].sum() * WIDTH,
                "q_batch": Q_BATCH, "width": WIDTH, "waves": dict(by_repeat), "loaded": loaded,
                "warm": setup, "prefix_log_probability_error": parity, "steady": steady, "trace": stats,
                "projected_full_seconds": estimated_full, "pass": passed, "peak_reserved": peak,
                "fast_reserved": fast_reserved, "full_vram": full_vram}
    out.parent.mkdir(exist_ok=True, parents=True)
    seal = receipt.receipt({"prompts": prompts / "prompts.json", "release": release, "snapshot": SNAPSHOT},
                           measured)
    receipt.write(out, seal)
    print(measured, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "prompts", "release", "out"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    measure(**vars(parser.parse_args()))
