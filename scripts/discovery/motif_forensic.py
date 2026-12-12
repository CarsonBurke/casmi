"""Check the auxiliary objective on post-issue targets, keeping the deployed order fixed."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import torch

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    motif_fit,
    motif_inputs,
    motif_raw_grade,
    rel_bank,
    round_grade,
    round_grade_issue,
)
from scripts.discovery import motif_raw as raw
from scripts.discovery import observed_anatomy_formula as census
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

BASELINE = "4f032492416ae7475f0842e3d76e3a43abca0a182e53e3d13255a177b4b6ca8d"
GRADE = "c7c80ef6b9cbff64d11a042056a79917c4092d24bed47ef0fa6cbef4fcfba138"
ARMS = ("structure", *motif_fit.ARMS)


def sources(physical, off, bank, support):
    """Reuse a census iff interval, cardinality and each physical ID agree."""
    require((np.diff(physical) > 0).all() and (np.diff(bank.rep_start) > 0).all(), "unordered roster")
    starts = physical[off[:-1]]
    idx = np.searchsorted(bank.rep_start, starts).clip(max=len(bank.rep_start) - 1)
    sizes = np.diff(off)
    known = (
        (bank.rep_start[idx] == starts)
        & (np.diff(bank.off)[idx] == sizes)
        & (support.sizes[idx] == sizes)
        & (physical[off[1:] - 1] - starts + 1 == sizes)
    )
    return idx, known


def inventory(x, bits):
    inv = census.Inventory(x)
    bank, _ = rel_bank.open_bank()
    support = motif_inputs.load(bank.owners)
    require(np.array_equal(bank.group, support.group), "physical group mismatch")
    idx, known = sources(x.physical, x.off, bank, support)
    inv.counts[known] = support.counts[idx[known]]
    del support, bank
    pending = ~known[inv.assignment]
    requested = pending.copy()
    requested[x.off[x.group] + x.target] = True
    subset = replace(bits, row=inv.logical[requested])
    inv.processed = int(inv.sizes[known].sum())
    checks = dict(groups=int(known.sum()), reused=inv.processed, total=len(pending), blocks=0)
    for block, _, _, payload in census.observed_bank_io.blocks(subset, 0, len(subset), workers=grant() - 1):
        start = block * census.TILE
        lo, hi = inv.cuts[block : block + 2]
        use = pending[lo:hi]
        if use.any():
            census.accumulate(
                payload.view(np.uint64),
                start,
                inv.logical[lo:hi][use],
                inv.assignment[lo:hi][use],
                inv.counts,
            )
            inv.processed += int(use.sum())
        a, b = inv.target_cuts[block : block + 2]
        slots = inv.ordered[a:b]
        inv.bits[slots] = payload[inv.target[slots] - start]
        checks["blocks"] += 1
    return *inv.results(), checks


def measure(logits, y, p, prior):
    """The directional contrast fixes target length for both member and centroid."""
    norm = np.linalg.norm(logits, axis=1).astype(float)
    require((norm > 0).all(), "zero query norm")
    scale = 40.0 / norm / np.sqrt(y.sum(1))
    channels = {}
    for name, part in zip(census.head.CHANNELS, census.head.SLICES, strict=True):
        score = census.evaluate(logits[:, part], y[:, part], p[:, part], prior[part])
        channels[name] = {k: score[k] for k in ("d", "full", "half", "quarter")}
        channels[name]["direction"] = score["d"] * scale
    totals = {k: sum(s[k] for s in channels.values()) for k in next(iter(channels.values()))}
    fixed = (p == 0) | (p == 1)
    totals.update(
        fixed_power=np.sum(logits**2 * fixed, axis=1, dtype=float) / norm**2,
        norm=norm,
        target_power=scale * (logits * y).sum(1, dtype=float),
    )
    return dict(channels, all=totals)


def estimate(arms, masks, family):
    output = {}
    for name, mask in masks.items():
        result = dict(n=int(mask.sum()))
        for channel, stats in arms[0].items():
            rows = [np.column_stack([arm[channel][k] for k in stats])[mask] for arm in arms]
            values = np.stack(rows, axis=1)
            summary = {k: values[:, :, j].mean(0).tolist() for j, k in enumerate(stats)}
            summary["beyond"] = (values[:, :, 0] <= 0).sum(0).tolist()
            if channel == "all":
                _, ci = round_grade.intervals(family[mask], values[:, 1:] - values[:, :1], draws=8192)
                result["delta95"] = {k: ci[:, j].tolist() for j, k in enumerate(stats)}
            result[channel] = summary
        output[name] = result
    return output


def project(x, t, y, p, pin):
    source = census.observed_runtime
    meta = raw.original.read_receipt(source.ROOT / "receipt.json", census.scan.RUNTIME)
    model = source.restore(source.ROOT / "structure.pt", meta["weights"], "cpu")
    prior = model.prior.detach().numpy().copy()
    selected = np.arange(len(t))
    baseline = measure(census.head.queries(model, x, selected), y, p, prior)
    require(
        np.allclose(baseline["all"]["target_power"], t["fingerprint_power"].to_numpy(), atol=5e-5, rtol=0),
        "baseline power changed",
    )
    del model
    root = motif_fit.ROOT / "fit"
    doc = raw.original.read_receipt(root / "fit.json", pin)
    path = root / "weights.pt"
    require(
        doc["contract"] == motif_fit.contract()
        and doc["weights"] == data.digest(path)
        and doc["allow_promotion"] is False,
        "changed models",
    )
    states = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    models = round_grade_issue.restore(states, motif_fit.ARMS, motif_fit.make, "cpu")
    arms = [baseline]
    for model in models.values():
        require(np.array_equal(model.prior.numpy(), prior), "shared prior drift")
        arms.append(measure(census.head.queries(model, x, selected), y, p, prior))
    return arms


def audit():
    previous = raw.original.read_receipt(census.study.ROOT / "formula.json", BASELINE)
    ref = raw.original.read_receipt(census.study.ROOT / "head.json", census.direction.HEAD)
    label = raw.original.read_receipt(raw.ROOT / "grade.json", GRADE)
    outcome = raw.ROOT / "outcomes.npz"
    require(
        previous["issuer"] == data.digest(census.__file__)
        and previous["source"] == census.CONTROL
        and ref["issuer"] == data.digest(census.head.__file__)
        and ref["runtime"] == census.scan.RUNTIME
        and label["issuer"] == data.digest(motif_raw_grade.__file__)
        and label["outcomes"] == data.digest(outcome)
        and label["arms"] == list(ARMS)
        and not any(doc["allow_promotion"] for doc in (previous, ref, label)),
        "changed grade or channel",
    )
    t = census.report.table(raw.ROLE)
    x, bank, layout = census.scan.open_role(raw.ROLE, ref["inputs"])
    del layout
    with np.load(outcome, allow_pickle=False) as rows:
        require(
            np.array_equal(x.owner, t["owner"].to_numpy())
            and np.array_equal(x.owner, np.flatnonzero(rows["offered"]))
            and np.array_equal(x.physical[x.off[x.group] + x.target], t["sid"].to_numpy()),
            "changed outcome alignment",
        )
        names = ("all", *census.study.SOURCES[raw.ROLE], "no_nitrogen", "oxygen_rich", "both")
        masks = {k: rows[k][x.owner] for k in names}
    y, p, checks = inventory(x, bank.bits)
    print("Coverage", checks)
    models = project(x, t, y, p, label["fit"])
    results = estimate(models, masks, t["family"].to_numpy())
    for name in census.study.SOURCES[raw.ROLE]:
        expected = previous["roles"][raw.ROLE][name]["all"]
        actual = results[name]["all"]
        require(
            results[name]["n"] == expected["n"]
            and actual["beyond"][0] == expected["beyond"]
            and all(abs(actual[k][0] - expected[k]) < 1e-3 for k in ("d", "full", "half", "quarter")),
            "census or baseline disagreement",
        )
    return dict(
        arms=ARMS,
        baseline=BASELINE,
        grade=GRADE,
        fit=label["fit"],
        moments=motif_inputs.PIN,
        issuer=data.digest(__file__),
        checks=checks,
        results=results,
        allow_promotion=False,
    )


def main():
    out = raw.ROOT / "forensic.json"
    require(not out.exists() and not out.is_symlink(), "existing diagnostic")
    with usage.Scope() as scope:
        torch.set_num_threads(grant())
        doc = audit()
        doc.update(usage=usage.process(), scope=scope.report())
        text = json.dumps(doc, indent=2, allow_nan=False) + "\n"
        with out.open("x") as f:
            f.write(text)
    print("Diagnostic", data.digest(out), usage.process(), scope.report())


if __name__ == "__main__":
    main()
