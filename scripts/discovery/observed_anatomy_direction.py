"""Quantify information and excess confidence of a fixed Bernoulli residual."""

from __future__ import annotations

import json
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_anatomy as study
from scripts.discovery import observed_anatomy_head as head
from scripts.discovery import observed_anatomy_report as report
from scripts.discovery import observed_anatomy_scan as scan
from scripts.discovery import observed_bank_io, observed_runtime, round_grade
from scripts.discovery import observed_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

HEAD = "bc2505f86fd9a34e1d7404051f5cafea3b813482410d83350d93fd81916a0fad"


def contributions(x, y, b):
    """At scale zero the derivative determines whether any positive scale helps."""
    x = np.asarray(x, dtype=float)
    p = expit(np.asarray(b, dtype=float))
    slope = np.sum(x * (y - p), axis=1)
    tangent = (x * y).sum(axis=1)
    softplus = np.logaddexp(0, b.astype(float))

    def gain(scale):
        z = np.logaddexp(0, b + scale * x)
        return scale * tangent - (z - softplus).sum(axis=1)

    full, half, quarter = map(gain, (1.0, 0.5, 0.25))
    require(
        np.all(slope + 1e-8 >= 4 * quarter)
        and np.all(4 * quarter + 1e-8 >= 2 * half)
        and np.all(2 * half + 1e-8 >= full),
        "violated concavity",
    )
    return dict(
        d=slope,
        cost=slope - full,
        full=full,
        half=half,
        quarter=quarter,
        half_delta=half - full,
        quarter_delta=quarter - full,
    )


def unrelated(x, y, b, slope):
    """Exact off-diagonal mean, excluding matched x,y pairs even from the centroid."""
    n = len(x)
    require(n == len(y) and n > 1, "need at least two independent observations")
    # Sum over n² pairs by a dot product of marginal sums. Remove the diagonal.
    offset = y.sum(0, dtype=float) - n * expit(b.astype(float))
    return float((x.sum(0, dtype=float) @ offset - slope.sum()) / (n * (n - 1)))


def summarize(x, y, b, stats, mask):
    z = {k: v[mask] for k, v in stats.items()}
    off = unrelated(x[mask], y[mask], b, z["d"])
    fail = z["full"] < 0
    beyond = z["d"] <= 0
    require((fail | ~beyond | (np.abs(z["full"]) < 1e-8)).all(), "impossible positive lift")
    return dict(
        n=len(fail),
        hurt=int(fail.sum()),
        beyond=int(beyond.sum()),
        over=int((fail & ~beyond).sum()),
        half_worse=int((z["half"] < 0).sum()),
        quarter_worse=int((z["quarter"] < 0).sum()),
        off=off,
        centered=float(z["d"].mean() - off),
        **{k: float(v.mean()) for k, v in z.items()},
    )


def describe(t, x, y, b, role, ref):
    masks = {k: t[k].to_numpy() for k in study.SOURCES[role]}
    for name in study.SOURCES[role][:2]:
        masks[name + "_N"] = masks[name] & (t["nitrogen"].to_numpy() > 0)
        masks[name + "_noN"] = masks[name] & (t["nitrogen"].to_numpy() == 0)
        masks[name + "_ce40"] = masks[name] & (t["ce40_count"].to_numpy() > 0)
    result = {k: {} for k, m in masks.items() if m.sum() > 1}
    totals = {}
    for channel, s in zip(head.CHANNELS, head.SLICES, strict=True):
        stats = contributions(x[:, s], y[:, s], b[s])
        for k, v in stats.items():
            totals[k] = totals.get(k, 0) + v
        for name, row in result.items():
            row[channel] = summarize(x[:, s], y[:, s], b[s], stats, masks[name])
    for name, row in result.items():
        mask = masks[name]
        row["all"] = main = summarize(x, y, b, totals, mask)
        require(
            main["hurt"] == ref[name]["hurt"] and abs(main["full"] - ref[name]["lift"]) < 0.001,
            "marginal likelihood changed",
        )
        require(
            abs(sum(row[ch]["off"] for ch in head.CHANNELS) - main["off"]) < 1e-7,
            "inconsistent mismatched pairs",
        )
        keys = ("d", "full", "half", "quarter", "half_delta", "quarter_delta")
        draws = np.column_stack([totals[k][mask] for k in keys])
        point, simultaneous = round_grade.intervals(
            t["family"].to_numpy()[mask], draws[:, :, None], draws=8192
        )
        row["bands"] = {
            k: dict(ci95=point[j, 0].tolist(), simultaneous95=simultaneous[j, 0].tolist())
            for j, k in enumerate(keys)
        }
    return result


def target_bits(index, rows):
    logical, restore = np.unique(rows, return_inverse=True)
    bits = replace(index, row=logical)
    out = np.empty((len(bits), bits.shape[1]), dtype=np.uint8)
    schedule = [(0, len(bits), None)]
    for _ in observed_bank_io.read(bits, schedule, lambda j, n: out, workers=grant()):
        pass
    return np.unpackbits(out[restore], axis=1).astype(bool)


def main():
    out = study.ROOT / "direction.json"
    require(not out.exists() and not out.is_symlink(), "already measured")
    with usage.Scope() as scope:
        torch.set_num_threads(grant())
        ref = issue.read_receipt(study.ROOT / "head.json", HEAD)
        require(
            ref["issuer"] == data.digest(head.__file__)
            and ref["answers"] == report.ASSAY
            and ref["runtime"] == scan.RUNTIME
            and not ref["allow_promotion"],
            "changed controls",
        )
        source = observed_runtime.ROOT
        meta = issue.read_receipt(source / "receipt.json", scan.RUNTIME)
        model = observed_runtime.restore(source / "structure.pt", meta["weights"], "cpu")
        prior = model.prior.detach().numpy().copy()
        reader = None
        roles = {}
        for role in study.PINS:
            table = report.table(role)
            x, bank, layout = scan.open_role(role, ref["inputs"])
            slots = x.off[x.group] + x.target
            require(
                np.array_equal(x.owner, table["owner"].to_numpy())
                and np.array_equal(x.physical[slots], table["sid"].to_numpy()),
                "question or label drift",
            )
            reader = replace(bank.bits, row=np.empty(0, np.int32))
            roles[role] = (table, head.queries(model, x, np.arange(len(table))), x.logical[slots])
            del bank, x, layout
        del model
        start = perf_counter()
        rows = np.concatenate([s for _, _, s in roles.values()])
        y = target_bits(reader, rows)
        print("Packed", len(rows), "rows", round(perf_counter() - start, 3), flush=True)
        result = {}
        lo = 0
        for role, (table, x, slots) in roles.items():
            end = lo + len(slots)
            result[role] = describe(table, x, y[lo:end], prior, role, ref["roles"][role])
            lo = end
        require(lo == len(y), "incomplete materialization")
        proof = dict(
            issuer=data.digest(__file__),
            head=HEAD,
            roles=result,
            allow_promotion=False,
            usage=usage.process(),
            scope=scope.report(),
        )
        raw = json.dumps(proof, indent=2, allow_nan=False) + "\n"
        with out.open("x") as f:
            f.write(raw)
        print("Direction", data.digest(out))
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
