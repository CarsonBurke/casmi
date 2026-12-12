"""Issue frozen inverse scores on full true-formula catalogue sets for TRAIN fold 0.

Query features are measured spectrum channels only. The catalogue is ordered by
physical formula and representative. The separate answer ledger is never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import panel_nested, refit_spectra
from scripts.discovery import refit_model as trainer
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen

ROOT = Path("data/tmp/discovery_refit_model_catalogue_20261211")
TILE = 8192
WIDTH = 1152
COMPARISONS = 88171434
CONSUMER = "f96816eac965443b37078b539a6173e562078739d560380d90e7ae9102eced90"


class Layout:
    """For each ordered query, preserve the exact catalogue slot range."""

    def __init__(self, group, off):
        data.require(
            off.dtype == group.dtype == np.int64
            and off.ndim == group.ndim == 1
            and len(off) > 1
            and off[0] == 0
            and (np.diff(off) > 0).all()
            and np.array_equal(np.unique(group), np.arange(len(off) - 1)),
            "invalid catalogue grouping",
        )
        self.off = off
        self.order = np.argsort(group, kind="stable")
        self.query_off = np.r_[0, np.bincount(group).cumsum()]
        self.starts = off[group]
        self.ends = off[group + 1]
        self.scores = np.r_[0, (self.ends - self.starts).cumsum()]

    def tiles(self, start, stop, *, block=TILE, queries=64):
        """Coalesce small formulas and split large ones without repeating a candidate."""
        data.require(0 <= start < stop <= self.off[-1] and block > 0 and queries > 0, "invalid window")
        cursor = start
        while cursor < stop:
            first = self.off.searchsorted(cursor, side="right") - 1
            last = self.off.searchsorted(min(cursor + block, stop))
            max_last = self.query_off.searchsorted(self.query_off[first] + queries, side="right") - 1
            last = min(last, max(first + 1, max_last))
            end = min(cursor + block, stop, self.off[last])
            yield cursor, end, slice(self.query_off[first], self.query_off[last])
            cursor = end

    def store(self, scores, block, lo, hi, span):
        """Move only in-formula scores from the small dense rectangle to the ragged output."""
        for j, owner in enumerate(self.order[span]):
            start = self.starts[owner]
            a, b = max(lo, start), min(hi, self.ends[owner])
            shift = self.scores[owner] - start
            scores[:, a + shift : b + shift].copy_(block[j, :, a - lo : b - lo])


def open_bank(pin):
    from scripts.discovery import refit_catalogue

    data.require(
        pin == refit_catalogue.RECEIPT_SHA and data.digest(refit_catalogue.__file__) == CONSUMER,
        "unknown catalogue",
    )
    bank = refit_catalogue.load()
    layout = Layout(bank.group, bank.off)
    data.require(
        bank.sha256 == pin
        and len(bank.owners) == len(bank.group) == 18038
        and len(bank.formula) == len(bank.off) - 1 == 8352
        and bank.bits.dtype == np.uint8
        and bank.bits.shape == (20785817, WIDTH)
        and len(bank.bits) == bank.off[-1]
        and layout.scores[-1] == COMPARISONS,
        "changed support",
    )
    return bank, layout


def binding(bank, layout):
    return dict(
        catalogue=bank.sha256,
        consumer=CONSUMER,
        fit=frozen.FIT,
        producer=frozen.PIN,
        issuer=data.digest(__file__),
        frozen_loader=data.digest(frozen.__file__),
        owners=data.sha(bank.owners),
        groups=data.sha(bank.group),
        representative=data.sha(bank.rep_start),
        formula=data.sha(bank.formula),
        offsets=data.sha(bank.off),
        scores=data.sha(layout.scores),
        arms=list(refit.ARMS),
        shape=[2, int(layout.scores[-1])],
        allow_promotion=False,
    )


def queries(models, table, order):
    """Align spectra to the formula order. Pad the control's missing learned tower with zero."""
    device = table.indices.device
    width = models["joint"].log_odds.out_features + models["joint"].query.out_features
    out = torch.zeros((len(order), len(refit.ARMS), width), device=device)
    rows = torch.tensor(order, device=device)
    for lo in range(0, len(order), data.BATCH):
        sl = slice(lo, lo + data.BATCH)
        ids, w = table.observations(rows[sl])
        for j, arm in enumerate(refit.ARMS):
            q, _ = models[arm].spectrum(ids, w.float())
            out[sl, j, : q.shape[1]] = q
    return out


def compare(q, model, packed, shifts):
    # The normalized bit vector is identical in both arms. Compute it once.
    candidate = model.candidate(refit.unpack(packed, shifts).float())
    return (q.flatten(0, 1) @ candidate.T).view(len(q), len(refit.ARMS), -1)


def release_pages(array):
    """Release this process's read-only mappings. Keep the page cache available to other readers."""
    if isinstance(array, np.memmap) and array.mode == "r":
        array._mmap.madvise(mmap.MADV_DONTNEED)


class Stream:
    """Two pinned buffers allow the next mapped read to overlap current device work."""

    def __init__(self, bank, layout):
        self.bits = bank.bits
        self.layout = layout
        self.host = torch.empty((2, TILE, WIDTH), dtype=torch.uint8, pin_memory=True)
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.live = [False, False]
        if isinstance(self.bits, np.memmap):
            self.bits._mmap.madvise(mmap.MADV_SEQUENTIAL)

    def read(self, lo, hi):
        for i, (a, b, span) in enumerate(self.layout.tiles(lo, hi)):
            p = i % 2
            if self.live[p]:
                self.ready[p].synchronize()
            dest = self.host[p, : b - a]
            np.copyto(dest.numpy(), self.bits[a:b])
            device = dest.to("cuda", non_blocking=True)
            self.ready[p].record()
            self.live[p] = True
            yield a, b, span, device
            if i % 16 == 15:
                release_pages(self.bits)
        release_pages(self.bits)


@torch.inference_mode()
def score(plan, models, bank, layout, *, profile):
    spectra = refit_spectra.load().for_fit(plan.rows(0))
    data.require(np.array_equal(spectra.owners, bank.owners), "different receiver order")
    n = len(spectra.owners)
    # No reference structures, bit targets, labels or family assignments.
    table = data.Device(data.Inputs(spectra, np.empty((n, 0), np.uint8), np.zeros(n, np.int64), {}))
    q = queries(models, table, layout.order)
    del spectra, table
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    scores = torch.full((2, COMPARISONS), torch.nan, device="cuda")
    reader = Stream(bank, layout)
    end = len(bank.bits)
    windows = [(0, end)]
    if profile:
        windows = [(a, a + 32 * TILE) for a in (end // 16, end // 2, 7 * end // 8)]
    times = []
    for lo, hi in windows:
        torch.cuda.synchronize()
        before = perf_counter()
        count, computed = 0, 0
        for a, b, span, packed in reader.read(lo, hi):
            z = compare(q[span], models["joint"], packed, shifts)
            layout.store(scores, z, a, b, span)
            count += 1
            computed += int(z.numel() // 2)
        torch.cuda.synchronize()
        times.append(dict(rows=int(hi - lo), seconds=perf_counter() - before, tiles=count, rectangle=computed))
    if profile:
        # Each pair has two scores. Check exact coverage without opening any answer.
        volume = sum(
            np.maximum(0, np.minimum(layout.ends, hi) - np.maximum(layout.starts, lo)).sum()
            for lo, hi in windows
        )
        count = torch.isfinite(scores).sum(dtype=torch.int32)
        data.require(count.item() == 2 * volume, "bad profile coverage")
        return None, times
    arr = scores.cpu().numpy()
    data.require(all(np.isfinite(arm).all() for arm in arr), "incomplete catalogue score")
    return arr, times


def publish(scores, report):
    with TemporaryDirectory(dir=ROOT.parent, prefix=".refit-model-catalogue-") as tmp:
        stage = Path(tmp)
        with (stage / "scores.f32").open("xb") as f:
            f.write(scores)
        report["score_sha256"] = data.sha(scores)
        raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        (stage / "scores.json").write_bytes(raw)
        stage.rename(ROOT)
    return hashlib.sha256(raw).hexdigest()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("command", choices=("profile", "issue"))
    args.add_argument("--catalogue", required=True)
    option = args.parse_args()
    profile = option.command == "profile"
    data.require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    trainer.configure()
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        models = frozen.load(plan, "cuda")
        bank, layout = open_bank(option.catalogue)
        proof = binding(bank, layout)
        scores, times = score(plan, models, bank, layout, profile=profile)
        open_bank(option.catalogue)  # recheck the signed file identity after streaming
    report = dict(
        binding=proof,
        timings=times,
        process=usage.process(),
        scope=scope.report(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    if not profile:
        print("Frozen", publish(scores, report), flush=True)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
