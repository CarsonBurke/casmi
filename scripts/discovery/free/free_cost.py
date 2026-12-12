"""Count active, repeated and schedulable V5 decoder positions on the signed pair.

No molecule decoding, lookup or grading. All branch counts use exact token bytes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import receipt, usage
from scripts.discovery import free_resolve as issue
from scripts.discovery.issue_blind import bound, check

PINS = {
    "native": "635d7bbd07de2c321f628cd583182854e5feba7d1c3a491b7f81cb06b1421930",
    "free": "1c778006788e1f08bf8561d90f54e77a66bf3919d454931da5ccb0daa4f6dd3b",
}
RESOLVER = "2dff3b517dab87848617f43435ceb4052748dc65452d7d8caa49b1cd80c81c55"
PAD, BOS, EOS = 0, 1, 2
CHUNK, WIDTH, BATCH = 23, 32, 32
KV_BYTES = 16384  # 2.53125 GiB for 1024 lanes × 162 steps, confirmed by 37614's KV geometry


def positions(ids, done):
    """One charged output for the first EOS. Only PAD indicates skipped work."""
    body = ids[..., 1:]
    check((ids[..., 0] == BOS).all() and not (body == BOS).any(), "invalid BOS")
    eos = body == EOS
    check(np.array_equal(eos.any(-1), done), "completion differs from EOS")
    first = np.where(done, eos.argmax(-1) + 1, body.shape[-1])
    stop = (body != PAD).sum(-1)
    step = np.arange(1, body.shape[-1] + 1)
    check(
        np.array_equal(step <= stop[..., None], body != PAD)
        and (first <= stop).all()
        and np.array_equal(eos, (step >= first[..., None]) & (body != PAD) & done[..., None]),
        "hole, early PAD or token after EOS",
    )
    return first, stop


def rounds(values):
    """Recover the original slab, round, owner, draw order, zeroing unobserved lanes."""
    check(values.shape[1] % WIDTH == 0, "partial draw group")
    rows = np.pad(values, ((0, -len(values) % BATCH), (0, 0)))
    return (
        rows.reshape(-1, BATCH, values.shape[1] // WIDTH, WIDTH)
        .transpose(0, 2, 1, 3)
        .reshape(-1, BATCH, WIDTH)
    )


def ledger(live, stops):
    """Separate inter-sequence skew from check rounding and padded-lane tails."""
    observed = stops.max((1, 2))
    real_max = live.max((1, 2))
    n = (live > 0).sum((1, 2))
    paid = observed * live.shape[1] * live.shape[2]
    rounded = ((real_max + CHUNK - 1) // CHUNK) * CHUNK
    check(
        np.array_equal(stops == 0, live == 0)
        and ((stops == 0) | (stops == observed[:, None, None])).all()
        and (observed % CHUNK == 0).all()
        and (observed >= rounded).all()
        and ((n < live.shape[1] * live.shape[2]) | (observed == rounded)).all(),
        "invalid graph stop",
    )
    parts = dict(
        active=live.sum(),
        waiting=(real_max * n).sum() - live.sum(),
        rounding=((rounded - real_max) * n).sum(),
        padded_tail=((observed - rounded) * n).sum(),
        padded_lanes=paid.sum() - (observed * n).sum(),
    )
    check(sum(parts.values()) == paid.sum(), "incomplete work ledger")
    return {"executed": paid.sum(), **parts, "round_stops": np.bincount(observed // CHUNK).tolist()}


def compact(live, checks, *, owners):
    """Counterfactual online schedule in 128-lane bins using only prior EOS.

    After each check, shrink a launch if enough slots finished. Keep owner groups
    intact in the owner mode. Charge a conservative copy of every surviving self
    KV on each shrink, including prefix tokens through the preceding check.
    """
    rows = live.max(2) if owners else live.reshape(len(live), -1)
    width = live.shape[2] if owners else 1
    capacity = np.zeros(len(live), np.int64)
    positions = moved = 0
    for start in range(0, 161, checks):
        count = (rows > start).sum(1)
        new = ((count * width + 127) // 128) * 128
        positions += new.sum() * min(checks, 161 - start)
        moved += (count[new < capacity].sum() * width * start) * KV_BYTES
        capacity = new
    return {"positions": positions, "kv_copied_gib": moved / 2**30}


def branches(tokens, lengths, groups, done):
    """Count distinct model inputs by exact sorted adjacent common prefixes.

    Tokens omit BOS and carry an EOS tail even after the observed stop. Groups
    must include owner and condition. At L active outputs the model consumes BOS
    and the first L−1 generated symbols. The final sampled token is not an input.
    """
    tokens = np.ascontiguousarray(tokens)
    words = tokens.view(f"V{tokens.shape[-1]}").ravel()
    order = np.lexsort((words, groups))
    matrix = tokens[order]
    live = lengths[order]
    same = np.r_[False, np.diff(groups[order]) == 0]
    # A differing terminal sentinel makes argmax equal the row width on exact ties.
    differing = np.ones((len(order), matrix.shape[1] + 1), bool)
    np.not_equal(matrix[1:], matrix[:-1], out=differing[1:, :-1])
    common = differing.argmax(1)
    shared = np.where(same, np.minimum(live, common + 1), 0)
    fresh = ~same | (common < matrix.shape[-1])
    return {
        "unique_positions": (live - shared).sum(),
        "distinct_completed": (fresh & done[order]).sum(),
        "depth": {d: [(live > d).sum(), ((live > d) & (shared <= d)).sum()] for d in (0, 4, 8, 16, 32, 64)},
    }


def timed(report, done):
    stages = report["measurements"]["stages"]
    plan = list(issue.chunks(len(done)))
    times = []
    for stage, (name, route, start, width) in zip(stages, plan, strict=True):
        tag = Path(name).stem
        info = stage["arms"][tag]
        offset = sum(issue.DRAWS[:route])
        sample = done[start : start + BATCH, offset : offset + width]
        check(
            (stage["queries"], stage["draws"]) == sample.shape
            and stage["q_batch"] == BATCH
            and not stage["group_formula_size"]
            and info["complete_share"] == sample.mean(),
            "stage mismatch",
        )
        times.append(info["seconds"])
    return {
        "encode_s": sum(stage["encode_s"] for stage in stages),
        "decode_s": sum(times),
        "first_stage_s": times[0],
        "route_s": np.asarray(times).reshape(3, -1).sum(1).tolist(),
    }


def measure(report, tape, strings):
    ids, done = tape.ids, tape.done
    n, draws, length = ids.shape
    check(length == 162 and np.isfinite(tape.scores).all(), "unexpected step cap or nonfinite score")
    menu = issue.formulas(tape.routes, n)
    counts = np.array([len(set(row)) for row in menu])
    formula_ids = np.array([[i * 3 + row.index(f) for f in row] for i, row in enumerate(menu)])
    group = np.repeat(formula_ids, issue.DRAWS, axis=1)
    timing = timed(report, done)
    first, stops = positions(ids, done)
    live = rounds(first)
    cost = ledger(live, rounds(stops))
    # Normalize only post-EOS tails. Every owner, route and draw remains in place.
    body = ids[..., 1:]
    body[body == PAD] = EOS
    flat = body.reshape(-1, length - 1)
    lengths = first.ravel()
    good = done.ravel()
    local = {row[: size - 1].tobytes() for row, size, ok in zip(flat, lengths, good, strict=True) if ok}
    strings.update(local)
    mask = np.tile(issue.PREFIX, n)
    unique = branches(flat, lengths, group.ravel(), good)
    half = branches(flat[mask], lengths[mask], group.ravel()[mask], good[mask])
    per_round = np.arange(n * draws) // WIDTH
    round_only = branches(flat, lengths, per_round, good)
    full = cost["executed"]
    clock = timing["decode_s"]
    return {
        "timing": timing,
        "completed": good.sum(),
        "strings": len(local),
        "spell_bytes": sum(map(len, local)),
        "eos_p10_50_90_99": np.percentile(lengths[good], [10, 50, 90, 99]).tolist(),
        "menus_by_n": np.bincount(counts, minlength=4).tolist(),
        "route_encodes": formula_ids.size,
        "unique_encodes": counts.sum(),
        "ledger": cost,
        "active_per_second": cost["active"] / clock,
        "unique_per_second": unique["unique_positions"] / clock,
        "compact": {
            f"{unit}_{checks}": compact(live, checks, owners=unit == "owners")
            for unit in ("owners", "lanes")
            for checks in (23, 8)
        },
        "branch_full": unique,
        "branch_in_round": round_only,
        "half": {
            "active": lengths[mask].sum(),
            "completed": good[mask].sum(),
            "existing_round_positions": rounds(stops)
            .max((1, 2))
            .reshape(-1, draws // WIDTH)[:, np.reshape(issue.PREFIX, (-1, WIDTH)).any(1)]
            .sum()
            * BATCH
            * WIDTH,
            **half,
        },
        "active_fraction": cost["active"] / full,
    }


def main():
    check(receipt.file_digest(Path(issue.__file__))["sha256"] == RESOLVER, "resolver changed")
    program = issue.source()
    results, strings = {}, set()
    with usage.Scope() as scope:
        for arm, digest in PINS.items():
            issue.authorize(arm, digest, program)
            folder = issue.ROOT / arm
            report = bound(folder / "receipt.json", digest)
            tape = issue.tape(folder, issue.OWNERS)
            results[arm] = measure(report, tape, strings)
            del tape
        results["paired"] = {
            "unique_complete_token_strings": len(strings),
            "variable_token_bytes": sum(map(len, strings)),
            "scope": scope.report(),
            "process": usage.process(),
        }
    print(json.dumps(results, default=lambda x: x.item(), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
