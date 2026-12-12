"""Conditional fingerprint evidence among the exact offered physical representatives."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch
from numba import njit
from scipy.special import logit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_anatomy as study
from scripts.discovery import observed_anatomy_direction as direction
from scripts.discovery import observed_anatomy_head as head
from scripts.discovery import observed_anatomy_report as report
from scripts.discovery import observed_anatomy_scan as scan
from scripts.discovery import observed_bank, observed_bank_io, observed_runtime, round_grade
from scripts.discovery import observed_issue as issue
from scripts.discovery.observed_bank_codec import TILE, WIDTH, _trailing_zeroes
from scripts.discovery.refit_model_data import digest, require

CONTROL = "3304ea0ed7d4f1ea548c01080f61c4f5058be4d323fb7786fc870e49176b21d1"


@njit(cache=True, nogil=True)
def accumulate(raw, first, address, group, counts):
    # Little-endian words and MSB-first unpack align by toggling the low three bits.
    for i in range(len(address)):
        row = address[i] - first
        g = group[i]
        for j in range(raw.shape[1]):
            val = raw[row, j]
            while val:
                counts[g, j * 64 + (_trailing_zeroes(val) ^ 7)] += 1
                val &= val - np.uint64(1)


class Inventory:
    def __init__(self, x):
        self.logical = x.logical
        # Native int32 avoids promoting the multi-million-row index on each lookup.
        edges = np.arange(observed_bank.ROWS // TILE + 2, dtype=x.logical.dtype) * TILE
        self.cuts = np.searchsorted(x.logical, edges)
        self.blocks = np.flatnonzero(np.diff(self.cuts)).astype(x.logical.dtype)
        self.group = x.group
        self.sizes = np.diff(x.off)
        self.assignment = np.repeat(np.arange(len(self.sizes), dtype=np.int32), self.sizes)
        self.counts = np.zeros((len(self.sizes), 8 * WIDTH), np.uint32)
        self.target = x.logical[x.off[x.group] + x.target]
        self.ordered = np.argsort(self.target)
        self.target_cuts = np.searchsorted(self.target[self.ordered], edges)
        self.bits = np.zeros((len(x.target), WIDTH), np.uint8)
        self.processed = 0
        require(
            np.all(np.diff(self.logical) > 0) and np.array_equal(self.sizes[self.group], x.width),
            "invalid inventory",
        )

    def add(self, block, raw):
        first = block * TILE
        lo, hi = self.cuts[block : block + 2]
        if lo == hi:
            return
        self.processed += int(hi - lo)
        accumulate(raw.view(np.uint64), first, self.logical[lo:hi], self.assignment[lo:hi], self.counts)
        a, b = self.target_cuts[block : block + 2]
        slots = self.ordered[a:b]
        self.bits[slots] = raw[self.target[slots] - first]

    def results(self):
        require(
            self.processed == len(self.logical) and np.all(self.counts <= self.sizes[:, None]),
            "incomplete physical census",
        )
        y = np.unpackbits(self.bits, axis=1).astype(bool)
        require(y.any(1).all(), "missing answer")
        p = self.counts[self.group] / self.sizes[self.group, None]
        require(((p > 0) | ~y).all() and ((p < 1) | y).all(), "target outside measured support")
        return y, p


def evaluate(x, y, p, b):
    """Stable finite coordinates even for composition-constant bits."""
    valid = (p > 0) & (p < 1)
    residual = np.where(valid, x, 0.0)
    conditional = logit(np.where(valid, p, 0.5))
    stats = direction.contributions(residual, y, conditional)
    centered = y - p
    require(np.allclose(np.sum(x * centered, axis=1), stats["d"], atol=1e-7), "incorrect empirical frequency")
    stats["gain_prior"] = np.log(np.where(y, p, 1 - p)).sum(1) + np.logaddexp(0.0, np.where(y, -b, b)).sum(
        1, dtype=float
    )
    stats["variable_bits"] = valid.sum(1)
    return stats


def mismatched(x, y, p, d):
    n = len(y)
    require(n > 1, "need multiple owners")
    dot = x.sum(0, dtype=float) @ (y.sum(0, dtype=float) - p.sum(0, dtype=float))
    return float((dot - d.sum()) / (n * (n - 1)))


def describe(x, y, p, b, t, role):
    groups = {name: t[name].to_numpy() for name in study.SOURCES[role]}
    output = {name: {} for name in groups}
    totals = {}
    for channel, s in zip(head.CHANNELS, head.SLICES, strict=True):
        stats = evaluate(x[:, s], y[:, s], p[:, s], b[s])
        for k, v in stats.items():
            totals[k] = totals.get(k, 0) + v
        for name, mask in groups.items():
            off = mismatched(x[mask, s], y[mask, s], p[mask, s], stats["d"][mask])
            output[name][channel] = summary(stats, mask, off)
    for name, mask in groups.items():
        row = output[name]
        off = sum(row[k]["off"] for k in head.CHANNELS)
        row["all"] = summary(totals, mask, off)
        keys = ("gain_prior", "d", "full", "half", "quarter")
        diff = np.column_stack([totals[k][mask] for k in keys])
        point, simultaneous = round_grade.intervals(
            t["family"].to_numpy()[mask], diff[:, :, None], draws=8192
        )
        row["bands"] = {
            k: dict(ci95=point[j, 0].tolist(), simultaneous95=simultaneous[j, 0].tolist())
            for j, k in enumerate(keys)
        }
    return output


def summary(stats, mask, off):
    means = {k: float(v[mask].mean()) for k, v in stats.items()}
    return dict(
        n=int(mask.sum()),
        beyond=int((stats["d"][mask] <= 0).sum()),
        off=off,
        centered=means["d"] - off,
        **means,
    )


def run(profile, scope):
    torch.set_num_threads(grant())
    ref = issue.read_receipt(study.ROOT / "direction.json", CONTROL)
    require(
        ref["issuer"] == digest(direction.__file__)
        and ref["head"] == direction.HEAD
        and not ref["allow_promotion"],
        "changed direction",
    )
    source = observed_runtime.ROOT
    meta = issue.read_receipt(source / "receipt.json", scan.RUNTIME)
    model = observed_runtime.restore(source / "structure.pt", meta["weights"], "cpu")
    prior = model.prior.detach().numpy().copy()
    previous = issue.read_receipt(study.ROOT / "head.json", direction.HEAD)
    require(
        previous["issuer"] == digest(head.__file__)
        and previous["answers"] == report.ASSAY
        and previous["runtime"] == scan.RUNTIME
        and not previous["allow_promotion"],
        "changed head inputs",
    )
    reader = None
    roles = {}
    for role in study.PINS:
        table = report.table(role)
        x, bank, layout = scan.open_role(role, previous["inputs"])
        slots = x.off[x.group] + x.target
        require(
            np.array_equal(x.owner, table["owner"].to_numpy())
            and np.array_equal(x.physical[slots], table["sid"].to_numpy()),
            "question or label drift",
        )
        if reader is not None:
            require(reader.index.sha256 == bank.bits.index.sha256, "physical asset drift")
        reader = replace(bank.bits, row=np.empty(0, np.int32))
        roles[role] = (Inventory(x), table, head.queries(model, x, np.arange(len(table))))
        del x, bank, layout
    del model
    blocks = np.unique(np.concatenate([inv.blocks for inv, _, _ in roles.values()]))
    if profile:
        blocks = blocks[::12]
    census = replace(reader, row=blocks * TILE)
    started = perf_counter()
    ticks = []
    correct = False
    for block, _, _, raw in observed_bank_io.blocks(census, 0, len(census), workers=grant() - 1):
        now = perf_counter()
        for inv, _, _ in roles.values():
            if not correct:
                # Use a nonempty real interval and compare the full 9,216-component sum.
                a, b = inv.cuts[block : block + 2]
                if b > a:
                    inv.add(block, raw)
                    subset = raw[inv.logical[a:b] - block * TILE]
                    literal = np.unpackbits(subset, axis=1).sum(0)
                    require(np.array_equal(inv.counts.sum(0), literal), "MSB order changed")
                    correct = True
                    continue
            inv.add(block, raw)
        ticks.append(perf_counter() - now)
    stats = dict(
        blocks=len(blocks),
        positions=sum(i.processed for i, _, _ in roles.values()),
        gather_s=perf_counter() - started,
        warm_count_s=sum(ticks[1:]),
        first_s=ticks[0],
    )
    print(stats, flush=True)
    require(correct, "no inventory")
    if profile:
        return
    results = {}
    for role, (inventory, t, x) in roles.items():
        y, p = inventory.results()
        score = 40.0 * (x * y).sum(1, dtype=float) / np.linalg.norm(x, axis=1) / np.sqrt(y.sum(1))
        require(np.allclose(score, t["fingerprint_power"].to_numpy(), atol=5e-5, rtol=0), "answer drift")
        results[role] = describe(x, y, p, prior, t, role)
        del y, p
    return dict(
        issuer=digest(__file__),
        source=CONTROL,
        roles=results,
        read=stats,
        allow_promotion=False,
        usage=usage.process(),
        scope=scope.report(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("profile", "measure"))
    profile = parser.parse_args().mode == "profile"
    out = study.ROOT / "formula.json"
    require(not out.exists() and not out.is_symlink(), "already measured")
    with usage.Scope() as scope:
        report = run(profile, scope)
        if not profile:
            raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
            with out.open("x") as f:
                f.write(raw)
            print("Formula", digest(out))
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
