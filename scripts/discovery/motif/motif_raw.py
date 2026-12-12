"""Run independent motif checkpoints on exactly the prospective raw precursor hypotheses."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import adaptive_issue, catalogue_trial, observed_bank, observed_bank_io, panel_nested
from scripts.discovery import motif_issue as issue
from scripts.discovery import observed_issue as original
from scripts.discovery import observed_issue_release as release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROLE = "prospective"
PINS = release.PINS[ROLE]
ROOT = issue.ROOT / "raw"
TRIAL = catalogue_trial.Trial(ROOT / "issue", issue.NAMES, 1024)


def binding(fit, bank, layout):
    base = original.binding(ROLE, bank, layout)
    frozen = original.read_receipt(original.ROOT / ROLE / "issue" / "scores.json", PINS[1])
    require(
        frozen["binding"] == base
        and base["owners"] == 1438
        and base["shape"] == [3, 166155157]
        and base["rows"] == 57144709
        and bank.search.sha256 == PINS[0],
        "changed raw problem",
    )
    return dict(
        schema="casmi.motif.raw.v1",
        original=base,
        release=list(PINS),
        fit=fit,
        contract=issue.isomer_fit.contract_digest(issue.motif_fit.contract()),
        arms=list(issue.NAMES),
        shape=[len(issue.NAMES), base["shape"][1]],
        issuer=data.digest(__file__),
        producer=data.digest(issue.__file__),
        trial=data.digest(catalogue_trial.__file__),
        channels=["native"],
        allow_promotion=False,
    )


class Query:
    """Give the original shared projector an index for each raw window without per-tile transfers."""

    def __init__(self, x, routing):
        self.x = x
        self.routing = routing

    def __getitem__(self, span):
        return self.x.index_select(0, self.routing[id(span)])

    @property
    def device(self):
        return self.x.device


def routed(queries, layout, windows):
    spans = [span for start, stop in windows for _, _, span in layout.tiles(start, stop)]
    require(len({id(s) for s in spans}) == len(spans), "repeated physical block")
    ids = torch.as_tensor(
        np.concatenate([s.owners for s in spans]), device=queries[0].device, dtype=torch.long
    )
    indices = ids.split([len(s.owners) for s in spans])
    lookup = {id(s): idx for s, idx in zip(spans, indices, strict=True)}
    return tuple(Query(q, lookup) for q in queries)


def store(prices, block, a, b, span):
    """Copy only the eligible logical owner slots of a dense rectangular product."""
    require(b - a == block.shape[-1] and block.shape[:2] == (len(span.owners), len(prices)), "bad raw tile")
    for row, src, dest, width in span.copies:
        prices[:, dest : dest + width].copy_(block[row, :, src : src + width])


@torch.inference_mode()
def sweep(models, bank, layout, windows):
    queries = tuple(original.encode(m, bank.search.sparse, layout) for m in models.values())
    source = original.Retiring(observed_bank_io.Stream(bank, layout), bank.bits)
    assignment = SimpleNamespace(store=store, scores=layout.offsets, starts=layout.starts, ends=layout.ends)
    return adaptive_issue.sweep(routed(queries, layout, windows), models, source, assignment, windows)


def open_bank():
    bank = observed_bank.open_bank(ROLE, PINS[0])
    return bank, original.Layout(bank)


def tape(pin, fit):
    bank, layout = open_bank()
    scores = issue.kernel.open_prices(TRIAL.issue, pin, binding(fit, bank, layout))
    return bank, layout, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    opts = parser.parse_args()
    require(not TRIAL.issue.exists() and not TRIAL.issue.is_symlink(), "prior raw tape")
    original.refit_model.configure()
    with usage.Scope() as scope:
        bank, layout = open_bank()
        key = binding(opts.fit, bank, layout)
        models = issue.load(panel_nested.Plan(), opts.fit)
        n = layout.rows
        windows = (
            [(a, a + 32 * original.TILE) for a in (n // 16, n // 2, 7 * n // 8)]
            if opts.mode == "profile"
            else [(0, n)]
        )
        values, stats = sweep(models, bank, layout, windows)
        require(key == binding(opts.fit, observed_bank.open_bank(ROLE, PINS[0]), layout), "changed release")
        report = dict(
            binding=key,
            timings=stats,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        if opts.mode == "issue":
            print("Tape", TRIAL.publish(values, report, scope), flush=True)
        print("Raw", stats, report["allocated_gib"], report["reserved_gib"])
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
