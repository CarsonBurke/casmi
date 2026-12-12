"""Profile signed FIT training with no publication. Check live residual parity first."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import torch
import triton
import triton.language as tl

from casmi import usage
from casmi.inverse import residual_background as model
from casmi.inverse import residual_density as oracle
from casmi.inverse import residual_density_cuda as cuda
from scripts.discovery import cleavage_fit, route_training
from scripts.discovery import residual_background_fit as trial
from scripts.discovery.refit_model_data import require


@triton.jit
def _rails(HIT, OUT, N, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    h = tl.load(HIT + x, x < N, 0)
    d = (h >> 32).to(tl.int16).to(tl.int32)
    loss = (h >> 48).to(tl.int16).to(tl.int32)
    a, b = d == 32767, d == -32768
    c, f = loss == 32767, loss == -32768
    counts = (a, b, c, f, (a | b) & (c | f))
    for j in tl.static_range(5):
        tl.store(OUT + tl.program_id(0) * 5 + j, tl.sum(counts[j].to(tl.int32), 0))


def rails(hit):
    n = hit.numel() // 8 if hit.dtype == torch.uint8 else hit.numel()
    count = torch.empty((triton.cdiv(n, 2048), 5), dtype=torch.int32, device=hit.device)
    _rails[(len(count),)](hit.view(torch.int64), count, n, 2048)
    return [n, *count.sum(0).tolist()]


def _error(actual, expected):
    return ((actual - expected).abs() / expected.abs().clamp_min(1)).max().item()


def parity(table):
    start = perf_counter()
    a = rails(table.store.hits)
    b = rails(table.extra.hits)
    require(sum(b[1:5]) - b[5] == 894, "unexpected K2 censored count")
    order, _, cap = cleavage_fit.schedule(table.cost, trial.EPOCHS, trial.BATCH)
    ids = torch.as_tensor(order[0, 0], device="cuda")
    args, _ = table.batch(ids, cap)
    one, two = args[0][0], args[3].batch
    require(not (one.overflow | two.overflow).item(), "overfilled FIT block")
    inputs = (one, two, args[1], args[0][4])
    obs = cuda.support(*inputs)
    ref = oracle.reference(*inputs)
    require(
        torch.equal(obs.signature, ref.signature) and torch.equal(obs.site, ref.site),
        "changed residual signature",
    )
    details = dict(
        k1_bounds=a,
        k2_bounds=b,
        uncensored=int((obs.site >= 0).sum().item()),
        classes=int(oracle.leaders(obs.signature).sum().item()),
        features=_error(obs.features, ref.features),
    )
    require(details["features"] < 3e-5, "bad normalized density " + str(details))
    torch.manual_seed(37883)
    logits = torch.randn((obs.rows // obs.width, 6), device="cuda", requires_grad=True)
    dy = torch.randn(len(obs.site), device="cuda")
    for arm, chem in zip(trial.ARMS, (False, True), strict=True):

        def evaluate(fn, view, chem=chem):
            y = fn(view, model.coefficients(logits), chem)
            return y.detach(), torch.autograd.grad(y, logits, dy)[0]

        y, g = evaluate(cuda.relative, obs)
        z, h = evaluate(oracle.relative_reference, ref)
        result = dict(output=_error(y, z), gradient=((g - h).norm() / h.norm().clamp_min(1e-8)).item())
        require(
            result["output"] < 3e-5 and result["gradient"] < 5e-5, "relative density mismatch " + str(result)
        )
        details[arm] = result
    details["elapsed_s"] = perf_counter() - start
    return details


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
