"""Shared issuance path for TRAIN trials that retain one fixed receiver interface."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import (
    adaptive_issue,
    fit_projection,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    refit_spectra,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt


def _blocks(prices, size=2**23):
    """Transfer the next pinned block while writing and hashing the current block."""
    flat = prices.view(-1)
    if not flat.is_cuda:
        for block in flat.split(size):
            yield block.numpy()
        return
    buffers = torch.empty((2, min(size, len(flat))), dtype=flat.dtype, pin_memory=True)
    ready = [torch.cuda.Event(), torch.cuda.Event()]
    yield from _staged(flat.split(size), buffers, ready)


def _staged(pieces, buffers, ready):
    """Alternate two slots. Each yielded view is owned by the consumer until the next request."""
    for i, piece in enumerate(pieces):
        j = i % 2
        buffers[j, : len(piece)].copy_(piece, non_blocking=True)
        ready[j].record()
        if i:
            ready[1 - j].synchronize()
            yield buffers[1 - j, : len(pieces[i - 1])].numpy()
    ready[j].synchronize()
    yield buffers[j, : len(pieces[-1])].numpy()


@dataclass(frozen=True, slots=True)
class Trial:
    issue: Path
    arms: tuple[str, ...]
    learned: int

    def load(self, trainer, plan, pin):
        root = trainer.ROOT / "fit"
        decl = trainer.declaration(root)
        doc = read_receipt(root / "fit.json", pin)
        kernel.check_recipe(doc, fit_projection._binding(), self.arms)
        parent = panel_ancestry.Parent(**doc["parent"])
        path = Path(parent.artifact)
        require(
            tuple(trainer.ARMS) == self.arms
            and doc["contract"] == trainer.contract()
            and doc["trainer"] == data.digest(trainer.DRIVER)
            and tuple(doc["teacher"]) == data.TEACHER
            and plan.sha256 == data.PLAN
            and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
            and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
            and doc["binding"]["n"] == 70902
            and doc["binding"]["scans"] == 424020
            and doc["allow_promotion"] is False
            and path == decl["output"] == root / "weights.pt"
            and Path(parent.receipt) == decl["receipt"]
            and not decl["parents"]
            and decl["schedule"] == ("fit",),
            "unexpected training or checkpoint lineage",
        )
        identity = panel_ancestry._identity(path)
        actual = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
        require(doc["weights"] == actual and doc["weight_bytes"] == identity[2], "unverified checkpoint")
        states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        models = kernel.restore(states, self.arms, trainer.make, "cuda")
        require(panel_ancestry._identity(path) == identity, "checkpoint changed during load")
        return models

    @torch.inference_mode()
    def score(self, models, pairs, bank, layout, *, profile):
        require(
            tuple(models) == self.arms and all(kernel.can_share(m) for m in models.values()),
            "wrong model registry or candidate path",
        )
        x = refit_spectra.load().for_fit(pairs)
        require(
            np.array_equal(x.owners, bank.owners)
            and len(x.scan) == 106004
            and layout.scores[-1] == kernel.stream.COMPARISONS,
            "changed measurement or candidate population",
        )
        q = kernel.queries(
            models, x, layout.order, adapter=lambda _, plain: plain, width=refit.BITS + self.learned
        )
        del x
        end = len(bank.bits)
        stream = kernel.stream
        windows = (
            [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)]
            if profile
            else [(0, end)]
        )
        z, stats = adaptive_issue.sweep(tuple(q), models, stream.Stream(bank, layout), layout, windows)
        return None if profile else z, stats

    def publish(self, scores, report, scope):
        proof = report["binding"]
        require(
            tuple(proof["arms"]) == self.arms
            and tuple(scores.shape) == tuple(proof["shape"])
            and scores.ndim == 2
            and len(scores) == len(self.arms)
            and scores.numel() > 0
            and scores.dtype == torch.float32
            and scores.is_contiguous(),
            "wrong score layout",
        )
        self.issue.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with TemporaryDirectory(dir=self.issue.parent, prefix=".issue-") as tmp:
            stage = Path(tmp)
            with (stage / "scores.f32").open("xb") as f:
                for host in _blocks(scores):
                    require(f.write(host) == host.nbytes, "short score write")
                    h.update(host)
                require(f.tell() == 4 * scores.numel(), "wrong payload length")
            report.update(sha256=h.hexdigest(), usage=usage.process(), scope=scope.report())
            (stage / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
            require(not self.issue.exists() and not self.issue.is_symlink(), "already issued")
            stage.rename(self.issue)
        return data.digest(self.issue / "scores.json")

    def run(self, *, description, binding, load):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("command", choices=("profile", "issue"))
        parser.add_argument("--fit", required=True)
        opts = parser.parse_args()
        require(not self.issue.exists() and not self.issue.is_symlink(), "already issued")
        kernel.base.configure()
        with usage.Scope() as scope:
            bank, layout = kernel.open_bank()
            proof = binding(opts.fit, bank, layout)
            plan = panel_nested.Plan()
            models = load(plan, opts.fit)
            prices, timings = self.score(
                models, plan.rows(0), bank, layout, profile=opts.command == "profile"
            )
            require(proof == binding(opts.fit, *kernel.open_bank()), "changed scoring inputs")
            report = dict(
                binding=proof,
                timings=timings,
                allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
            if prices is not None:
                print("Frozen", self.publish(prices, report, scope), flush=True)
        report.update(usage=usage.process(), scope=scope.report())
        print(json.dumps(report, allow_nan=False))
