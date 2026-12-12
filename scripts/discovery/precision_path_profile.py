"""First signed B128 pack, calibrated derivative parity and two live TRAIN profiles."""

from __future__ import annotations

import argparse
import json
from time import perf_counter
from types import SimpleNamespace

import torch

from casmi import usage
from casmi.inverse import precision_density as oracle
from casmi.inverse import precision_density_cuda as cuda
from casmi.inverse import precision_path as model
from scripts.discovery import cleavage_fit, route_training
from scripts.discovery import precision_path_fit as trial
from scripts.discovery.refit_model_data import require


def fixtures():
    # Exercise both rails and the gap between separated windows. Include
    # values close to both extremes of the representable residual.
    d = torch.tensor([-32768, 32767, -70, 56, -32768, 100, -120, -31101, 30978, 0])
    lost = torch.tensor([62, -12, 32767, -32768, 32767, -30124, 30988, -200, -60, 0])
    n = len(d)

    def group(first):
        hit = torch.zeros(n, 8, dtype=torch.uint8)
        hit[:, :1] = torch.arange(n)[:, None]
        hit[:, 4:] = torch.stack((d, lost), 1).short().view(torch.uint8)
        return SimpleNamespace(
            candidate=torch.ones(n, dtype=torch.int32, device="cuda"),
            edge=torch.arange(n, dtype=torch.int32, device="cuda") if first else None,
            hit=hit.cuda(),
            hit_live=(torch.arange(n) < n - 1).cuda(),
        )

    peaks = torch.zeros(1, 96, 16)
    peaks[..., 0] = 137.0
    peaks[..., 2] = 390.0
    return group(True), group(False), peaks.cuda(), 2


def compare(inputs, surviving):
    peaks = inputs[2]
    s = cuda.support(*inputs, surviving=surviving)
    ref = oracle.support(*inputs, surviving=surviving)
    require(torch.equal(s.signature, ref.signature), "different admitted signed mass")
    active = (s.signature >= 0).sum().item()
    logits = torch.randn(len(peaks), 96, 6, device="cuda")
    raw = torch.randn(len(peaks), 96, 4, device="cuda")
    u, v = model.affine(peaks, raw)
    logw = torch.randn_like(u).tanh() * 1.4
    params = model.probabilities(logits, u, v, logw).requires_grad_()
    dy = torch.randn(len(s.signature), device="cuda")
    fast = cuda.relative(s, peaks, params)
    df = torch.autograd.grad(fast, params, dy)[0]
    with torch.no_grad():
        inference = cuda.relative(s, peaks, params.detach())
    reference = oracle.relative(ref, peaks, params)
    dr = torch.autograd.grad(reference, params, dy)[0]
    output = ((fast - reference).abs() / reference.abs().clamp_min(1)).max().item()
    issue = ((fast - inference).abs() / reference.abs().clamp_min(1)).max().item()
    gradients = ((df - dr).norm(dim=0) / dr.norm(dim=0).clamp_min(1e-8)).tolist()
    stats = dict(active=active, forward=output, issue=issue, gradients=gradients)
    require(output < 6e-5 and issue < 6e-5 and max(gradients) < 8e-5, "bad parity " + str(stats))
    return stats


def parity(table):
    torch.manual_seed(37883)
    start = perf_counter()
    order, _, cap = cleavage_fit.schedule(table.cost, trial.EPOCHS, trial.BATCH)
    ids = torch.as_tensor(order[0, 0], device="cuda")
    args, _ = table.batch(ids, cap)
    one, two = args[0][0], args[3].batch
    require(not (one.overflow | two.overflow).item(), "overfilled FIT block")
    rails = compare(fixtures(), True)
    live = compare((one, two, args[1], args[0][4]), False)
    return dict(seconds=perf_counter() - start, live=live, rails=rails)


class Profile:
    def __getattr__(self, name):
        return getattr(trial, name)

    def training_table(self, stats):
        table = trial.training_table(stats)
        stats["verification"] = parity(table)
        print("verified", stats["verification"], flush=True)
        return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True)
    with usage.Scope() as scope:
        _, report = route_training.run(Profile(), parser.parse_args().sources, profile=True)
    report.update(allow_promotion=False, scope=scope.report(), process=usage.process())
    print(json.dumps(report, allow_nan=False))
