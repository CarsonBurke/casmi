"""Qualify the flash-prefix writer on real V3-closed clean-z prompts."""
from __future__ import annotations

import argparse
import os
import subprocess
from collections import Counter
from copy import deepcopy
from itertools import chain
from pathlib import Path
from statistics import mean
from threading import Event, Thread
from time import monotonic

import torch

from casmi import receipt
from casmi.device import cuda_autocast
from scripts.editsearch.c3_neural_writer import (
    MASKED_KERNEL,
    PREFIX_KERNEL,
    Q_BATCH,
    SNAPSHOT,
    WIDTH,
    DecodeSampler,
    Wave,
    cache_decoder_weights,
    decode_blocks,
    decode_inputs,
)
from scripts.host.casmi_admission import parse_pmon

PAIR_BATCH = 6
MAX_FULL_SECONDS = 285
MIN_BUSY = .80
POSITIONS = (0, 5, 17, 47, 95, 137)


def synchronize() -> float:
    torch.cuda.synchronize()
    return monotonic()


def compare_prefix(reference: DecodeSampler, readers: dict[str, DecodeSampler], wave: Wave) -> dict:
    rows = wave.prompts[:PAIR_BATCH]
    samplers = [reference, *readers.values()]
    for sam in samplers:
        heavy = sam.bind(rows)
        sam.workspace.reset(heavy)
    ref = reference.workspace
    ref.rng.manual_seed(rows[0])
    token = ref.token
    errors = {name: {} for name in readers}
    with cuda_autocast(reference.device, reference.amp, cache_enabled=False):
        for step in range(POSITIONS[-1] + 1):
            control = reference.model.step(token, ref.remaining, ref.cond_cache).float()
            for name, sampler in readers.items():
                ws = sampler.workspace
                score = sampler.model.step(token, ws.remaining, ws.cond_cache).float()
                if step in POSITIONS:
                    delta = control.log_softmax(-1) - score.log_softmax(-1)
                    errors[name][step] = (delta, ~ref.done)
            _, _, probs = ref._cond_probs(control)
            token = torch.multinomial(probs, 1, generator=ref.rng)[:, 0]
            for sampler in samplers:
                sampler.workspace.remaining.sub_(sampler.model.token_atoms[token])
                sampler.workspace.done.logical_or_(token == reference.vocab.eos)
    result = {}
    for name, by_position in errors.items():
        active = {}
        for step, (delta, mask) in by_position.items():
            diffs = delta[mask].flatten()
            if diffs.numel():
                active[step] = diffs
        diff = torch.cat(list(active.values()))
        result[name] = {"max": diff.abs().max().item(), "rms": diff.square().mean().sqrt().item(),
                        "terms": diff.numel(),
                        "positions": {step: {"max": x.abs().max().item(), "terms": x.numel()}
                                      for step, x in active.items()}}
    return result


def warm(sampler: DecodeSampler, wave: Wave) -> float:
    began = synchronize()
    heavy = sampler.bind(wave.prompts)
    sampler.workspace.capture(heavy)
    sampler.draw(wave._replace(repeats=1))
    return synchronize() - began


def activity_reader(stop: Event, samples: list[tuple[float, float]]) -> None:
    pid = os.getpid()
    while not stop.is_set():
        try:
            raw = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u"], check=True,
                                 capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"GPU process sampler failed: {error}", flush=True)
            return
        if (util := parse_pmon(raw.stdout).get(pid)) is not None:
            samples.append((monotonic(), util / 100))
        stop.wait(1)


@torch.inference_mode()
def measure(data: Path, prompts: Path, release: Path, out: Path):
    began = monotonic()
    model, vocab, requests, prompt = decode_inputs(data, prompts, release)
    loaded = synchronize() - began
    waves = list(chain.from_iterable(decode_blocks(requests, Q_BATCH)))
    by_repeat = Counter(wave.repeats for wave in waves)
    panels = {}
    for repeats in sorted(by_repeat, reverse=True):
        full = [w for w in waves if w.repeats == repeats and len(w.prompts) == Q_BATCH]
        mid = len(full) // 2
        panels[repeats] = full[mid - 1:mid + 1]

    optimized = cache_decoder_weights(deepcopy(model))
    reference = DecodeSampler(model, vocab, prompt, PAIR_BATCH, live_prefix=False)
    readers = {
        MASKED_KERNEL: DecodeSampler(optimized, vocab, prompt, PAIR_BATCH, live_prefix=False),
        PREFIX_KERNEL: DecodeSampler(optimized, vocab, prompt, PAIR_BATCH, live_prefix=True),
    }
    parity = [compare_prefix(reference, readers, pair[0]) for pair in panels.values()]
    print({"prefix_log_probability_error": parity}, flush=True)
    reference.close()
    for reader in readers.values():
        reader.close()
    del reference, readers, model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    qualified = [kernel for kernel in (PREFIX_KERNEL, MASKED_KERNEL)
                 if all(p[kernel]["max"] <= .25 and p[kernel]["rms"] <= .03 for p in parity)]
    measured = {"prompt_count": len(requests), "attempts": requests["quanta"].sum() * WIDTH,
                "q_batch": Q_BATCH, "width": WIDTH, "waves": dict(by_repeat), "loaded": loaded,
                "prefix_log_probability_error": parity, "qualified_kernels": qualified, "pass": False}
    if qualified:
        measured.update(measure_speed(optimized, vocab, prompt, panels, by_repeat, qualified[0], loaded))
    out.parent.mkdir(exist_ok=True, parents=True)
    seal = receipt.receipt({"prompts": prompts / "prompts.json", "release": release, "snapshot": SNAPSHOT},
                           measured)
    receipt.write(out, seal)
    print(measured, flush=True)


def measure_speed(model, vocab, prompt, panels, by_repeat, kernel, loaded) -> dict:
    fast = DecodeSampler(model, vocab, prompt, Q_BATCH, live_prefix=kernel == PREFIX_KERNEL)
    warm_seconds = warm(fast, next(iter(panels.values()))[0])
    print({"warm_seconds": warm_seconds}, flush=True)
    steady = {}
    observed = []
    stop = Event()
    observer = Thread(target=activity_reader, args=(stop, observed))
    start = synchronize()
    observer.start()
    try:
        for repeats, group in panels.items():
            timings = []
            for wave in group:
                before = synchronize()
                fast.draw(wave)
                timings.append(synchronize() - before)
            steady[repeats] = timings
            print({"repeats": repeats, "seconds": timings}, flush=True)
        end = synchronize()
    finally:
        stop.set()
        observer.join()
    peak_reserved = torch.cuda.max_memory_reserved()
    fast.close()
    # Exclude the partial first window. Time only ordinary graph replays,
    # independent of the profile process's startup and paired prefix reads.
    sm_samples = [sm for at, sm in observed if start + 1 <= at <= end]
    busy = mean(sm_samples) if len(sm_samples) >= 4 else None
    estimated_full = loaded + warm_seconds + 12 + sum(by_repeat[r] * max(steady[r]) for r in by_repeat)
    passed = estimated_full <= MAX_FULL_SECONDS and busy is not None and busy >= MIN_BUSY
    # Separate allocator reservation from the driver context visible to mlq.
    full_vram = round((peak_reserved / 2**30 + .45) * 1.25 + .125, 1)
    return {"kernel": kernel, "warm": warm_seconds, "steady": steady, "sm": {"busy": busy, "samples": sm_samples},
            "projected_full_seconds": estimated_full, "pass": passed,
            "peak_reserved": peak_reserved, "full_vram": full_vram}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "prompts", "release", "out"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    measure(**vars(parser.parse_args()))
