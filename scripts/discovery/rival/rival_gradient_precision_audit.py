"""Isolate the exact-support fixture's query-cast and logsumexp shape effects."""

from __future__ import annotations

from pathlib import Path
from runpy import run_path

import torch

from casmi import usage
from casmi.inverse import crossfit_mass as baseline
from casmi.inverse import isomer, pair_objective, refit
from casmi.inverse import rival_gradient as rg


def structure_diagnosis(model, data, obs, measured):
    q = model.spectrum(*obs)[0]
    hidden = model.structure(data)
    code = torch.nn.functional.normalize(hidden)
    merged = torch.cat((torch.nn.functional.normalize(data), code), dim=1)
    params = tuple(model.structure.parameters())
    dl, dh, *dp = torch.autograd.grad(q @ merged.T, (code, hidden, *params), measured, retain_graph=True)
    print("reference", dl.stride())
    for name, g in (
        ("native", dl),
        ("wide", (measured.T @ q)[:, 8:]),
        ("narrow", measured.T @ q[:, 8:]),
        ("wide reversed", (q.T @ measured).T[:, 8:]),
        ("narrow reversed", (q[:, 8:].T @ measured).T),
        ("contiguous", dl.contiguous()),
        ("noncontiguous", torch.cat((torch.zeros_like(dl), dl), 1)[:, 8:]),
    ):
        z, *p = torch.autograd.grad(code, (hidden, *params), g, retain_graph=True)
        print(
            name,
            g.stride(),
            (g.detach() - dl).abs().max().item(),
            (z - dh).abs().max().item(),
            max((x - y).abs().max().item() for x, y in zip(p, dp, strict=True)),
        )


def diagnose(dtype):
    drawing = run_path(str(Path("tests/models/test_rival_gradient.py")))["drawing"]
    group, live, local, n, mask, head, _, _ = drawing()
    n = n.clamp_max(3)
    data = torch.randint(0, 2, (19, 8)).float()
    model = isomer.Isomer("catalogue", width=16, hidden=8, channels=(4, 4)).eval()
    negative = torch.cat((data[8:16], data[8:][head.flatten()]))
    obs = torch.randint(0, 16, (8, 5)), torch.rand(8, 5)

    def evaluate(original, separate, pad):
        with torch.autocast("cpu", dtype=dtype, enabled=dtype == torch.bfloat16):
            query, logits = model.spectrum(*obs)
            bce = (
                torch.nn.functional.binary_cross_entropy_with_logits(logits, data[:8], reduction="none").mean(
                    1
                )
                * live
            ).sum()
            if original:
                direct = all_measured = (query @ model.candidate(data[:8]).T).float()
                random, private = baseline.scores(model, query, negative, 8, local)
                loss = baseline.expanded(
                    direct, group, live, random, mask, n, private - torch.inf, uncertainty=False
                )
                actual, hard = direct, direct
                tail = random
            else:
                mean = rg.projection(group, live, query.dtype)
                q = query.to(dtype)
                bits, code = model._structure_parts(data[:8])
                actual, direct, hard = rg._Common.apply(q, bits.to(dtype), code.to(dtype), mean, None, False)
                all_measured = actual
                q = query.to(dtype) if separate else q
                bits, code = model._structure_parts(negative)
                bits, code = bits.to(dtype), code.to(dtype)
                _, random, tail = rg._Common.apply(q, bits[:8], code[:8], mean, local, False)
                private = rg._Private.apply(q, bits[8:], code[8:], mean, False)
                u = baseline.expanded(
                    direct,
                    group,
                    live,
                    random,
                    mask,
                    n,
                    torch.full_like(private, -torch.inf) if pad else None,
                    uncertainty=False,
                )
                h = baseline.expanded(
                    hard, group, live, tail, mask, n, private - torch.inf, uncertainty=False
                )
                loss = h + (u - u.detach())
            retrieval, _ = refit.ranking_loss(actual, group, live)
            paired = pair_objective.paired_loss(actual, group, live)
            out = 64 * bce + retrieval.sum() + loss.sum() + paired.sum()
        params = list(model.parameters())
        if original:
            qgrad, dgrad, rgrad, *grads = torch.autograd.grad(out, [query, direct, random, *params])
        else:
            qgrad, orig, base, chosen, random_a, random_b, *grads = torch.autograd.grad(
                out, [query, all_measured, direct, hard, random, tail, *params]
            )
            dgrad = orig + base + rg.contrast(chosen - base, mean)
            rgrad = random_a + rg.contrast(random_b - random_a, mean)
        return [out.detach(), dgrad, rgrad, qgrad, grads[0], torch.cat([x.ravel() for x in grads])]

    control = evaluate(True, False, False)
    if dtype == torch.float32:
        structure_diagnosis(model, data[:8], obs, control[1])
    print(dtype, ["loss", "measured", "shared", "query", "mass", "all"])
    for separate in (False, True):
        for pad in (False, True):
            result = evaluate(False, separate, pad)
            error = [float((x - y).abs().max()) for x, y in zip(result, control, strict=True)]
            print("separate", separate, "padded", pad, "max", error)
            if separate and pad:
                pos = 0
                for key, tensor in model.named_parameters():
                    stop = pos + tensor.numel()
                    discrepancy = (result[-1][pos:stop] - control[-1][pos:stop]).abs().max().item()
                    if discrepancy:
                        print(key, discrepancy)
                    pos = stop


if __name__ == "__main__":
    with usage.Scope() as scope:
        diagnose(torch.float32)
        diagnose(torch.bfloat16)
    print(usage.process(), scope.report())
