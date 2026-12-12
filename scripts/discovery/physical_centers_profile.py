"""Check exact reached FIT residual targets during initial real updates."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import physical_centers_fit as trial
from scripts.discovery import physical_targets, route_training
from scripts.discovery.refit_model_data import require


class Profile:
    def __init__(self):
        self.count = 0
        self.elapsed = 0.0
        self.observations = 0
        self.owners = 0
        self.positions = 0

    def __getattr__(self, key):
        return getattr(trial, key)

    @torch.no_grad()
    def parity(self, table, ids, target, active):
        rows = table.router(ids)
        row, slot, bad = physical_targets.select(rows, target, active)
        require(not (rows.overflow | bad).item(), "invalid physical answer routing")
        reached = active & (target < table.store.width)
        expected = (
            table.router.start[ids] * table.store.width
            + table.router.back[ids, target.masked_fill(~reached, 0)]
        )
        require(torch.equal(slot, torch.where(reached, expected, -1)), "wrong virtual offer")
        got = physical_targets.bounds(table, slot)
        raw = physical_targets.bounds(table, slot, reference=True)
        require(torch.equal(got, raw), "sparse truth residual reduction mismatch")
        reference = table.peaks[rows.ids[row]]
        zero = torch.zeros_like(reference[..., 0])
        _, count, n = physical_targets.robust(reference, got, zero, zero)
        self.observations += n.item()
        self.positions += reached.sum().item()
        self.owners += count.item()
        self.count += 1

    def measure(self, net, arm, table, ids, cap, target, active):
        # Only the first four ordinary updates before graph capture.
        if self.count < 4:
            begin = perf_counter()
            self.parity(table, ids, target, active)
            self.elapsed += perf_counter() - begin
            if self.count == 4:
                require(0 < self.owners <= self.positions <= self.observations, "missing location targets")
                print("verified", vars(self), flush=True)
        return trial.measure(net, arm, table, ids, cap, target, active)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True)
    profile = Profile()
    with usage.Scope() as scope:
        _, report = route_training.run(profile, parser.parse_args().sources, profile=True)
    report.update(allow_promotion=False, parity=vars(profile), scope=scope.report(), process=usage.process())
    print(json.dumps(report, allow_nan=False))
