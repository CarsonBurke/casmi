"""Post-grade attribution of exact nearest-rival margins on frozen TRAIN pairs."""

from __future__ import annotations

import argparse
import json
import mmap

import numpy as np
import torch

from casmi import metric, usage
from casmi.inverse import isomer, refit
from scripts.discovery import isomer_grade as judge
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import isomer_grade_issue as issue
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_catalogue_grade as old
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen
from scripts.discovery import refit_spectra
from scripts.discovery.refit_model_data import require


def selection(c):
    e = c.edges
    take = e.value == e.best[e.owner]
    source = e.owner[take]
    owner, query = np.unique(source, return_inverse=True)
    left = c.layout.scores[source] + c.answers[source] - c.layout.starts[source]
    right = e.slot[take]
    axis = np.column_stack((left, right))
    addresses = axis - c.layout.scores[source, None] + c.layout.starts[source, None]
    require(
        (addresses[:, 0] == c.answers[source]).all() and (addresses[:, 1] != addresses[:, 0]).all(),
        "wrong closest rivals",
    )
    physical, slots = np.unique(addresses.ravel(), return_inverse=True)
    return owner, query, axis, physical, slots.reshape(-1, 2)


def reweight(y, channel, head, widths=isomer.CHANNELS):
    """Intervene on precision alone. Keep every unit feature direction unchanged."""
    c = channel.shape[1]
    h = head.shape[1]
    widths = (*widths, *([(y.shape[-1] - sum(widths)) // h] * h))
    contributions = torch.stack([a.sum(-1) for a in y.split(widths, dim=2)], dim=2)
    bits, latent = contributions.split((c, h), dim=2)
    # Decompose y=q*x, then replace a softmax p by 1/n per direction.
    bit_shift = (bits * (1 / (c * channel[:, None, :]) - 1)).sum(-1)
    latent_shift = (latent * (1 / (h * head[:, None, :]) - 1)).sum(-1)
    return dict(uniform_bits=bit_shift, uniform_heads=latent_shift, uniform_both=bit_shift + latent_shift)


def components(q, x, width, weights=None):
    y = q[:, None, :] * x
    shared = (x[:, 0, :width] != 0) & (x[:, 1, :width] != 0)
    bit = y[:, :, :width].sum(2)
    nuisance = (y[:, :, :width] * shared[:, None, :]).sum(2)
    latent = y[:, :, width:].sum(2)
    out = dict(replay=bit + latent, bits=-latent, latent=-bit, without_shared=-nuisance)
    if weights is not None:
        out.update(reweight(y, *weights))
    return out


def win(s):
    higher, tied = metric.place(s[:, 1], s[:, 0])
    return 1.0 - higher - 0.5 * tied


def average(x, query):
    return np.bincount(query, weights=x) / np.bincount(query)


def drawings(c):
    from scripts.discovery import panel_targets, refit_structure

    labels = panel_targets.load()
    loc = labels.indices(c.bank.owners)
    support = refit_structure.load()
    require(np.array_equal(support.owners[loc], c.bank.owners), "changed drawings")
    use = c.answers >= 0
    c.bank.bits._mmap.madvise(mmap.MADV_RANDOM)
    changed = c.bank.bits[c.answers[use]] != support.bits[loc[use]]
    kind = np.full(len(c.answers), -1, int)
    kind[use] = changed.any(1).astype(int) + changed[:, :1024].any(1)
    old_grade = prior.entry(prior.stream.ROOT / "grade.json", prior.GRADE)
    require(data.sha(kind) == old_grade["drawing"], "wrong target drift")
    return kind


@torch.inference_mode()
def project(model, table, owners, query, packed, slots):
    """Score nearest pairs in context-free towers, retaining channel contrasts."""
    precision = []
    hook = None
    if getattr(model, "policy", "joint") == "contrast":
        hook = model.precision.register_forward_hook(lambda module, args, x: precision.append(x.detach()))
    try:
        q = []
        rows = torch.tensor(owners, device="cuda")
        for batch in rows.split(data.BATCH):
            idx, w = table.observations(batch)
            q.append(model.spectrum(idx, w.float())[0])
        q = torch.cat(q)
    finally:
        if hook is not None:
            hook.remove()
    weights = None
    if precision:
        channel, head = torch.cat(precision).split((len(isomer.CHANNELS), isomer.HEADS), dim=1)
        weights = channel.softmax(1), head.softmax(1)
    raw = torch.as_tensor(packed, device="cuda")
    candidates = torch.cat(
        [model.candidate(refit.unpack(a, table.shifts).float()) for a in raw.split(data.BATCH)]
    )
    found = {}
    for a, b in zip(
        torch.tensor(query, device="cuda").split(512),
        torch.tensor(slots, device="cuda").split(512),
        strict=True,
    ):
        parts = components(
            q[a], candidates[b], refit.BITS, None if weights is None else tuple(t[a] for t in weights)
        )
        for k, v in parts.items():
            found.setdefault(k, []).append(v)
    out = {k: torch.cat(v).cpu().numpy().astype(float) for k, v in found.items()}
    require(all(np.isfinite(v).all() for v in out.values()), "nonfinite replay")
    budget = None if weights is None else tuple(w.cpu().numpy().astype(float) for w in weights)
    return out, budget


def stats(w):
    entropy = -np.sum(w * np.log(w), axis=1)
    return dict(mean=w.mean(0).tolist(), sd=w.std(0).tolist(), effective=float(np.exp(entropy).mean()))


def compare(name, raw, parts, weights, query, use, family, record):
    """Keep the production decisions, perturb only each component's two scores."""
    mask = use[query]
    baseline = win(raw)
    values = average(baseline, query)[use]
    if record is not None:
        expected = record["scores"][name]["nearest_win"]
        require(
            len(values) == record["owners"] and abs(values.mean() - expected) < 1.0e-12,
            "nearest comparison drift",
        )
    error = parts["replay"] - raw
    effect = parts["without_shared"][:, 0] - parts["without_shared"][:, 1]
    if weights is not None:
        require(np.count_nonzero(effect) == 0, "shared bits fail to cancel")
    shift = {}
    for key, step in parts.items():
        if key == "replay":
            continue
        y = win(raw + step)
        moved = average(y, query)[use]
        delta = moved - values
        margin = step[:, 0] - step[:, 1]
        shift[key] = dict(
            pair=float(moved.mean()),
            change=frozen.curve(delta, family[use]),
            improved=int((delta > 0).sum()),
            harmed=int((delta < 0).sum()),
            delta_margin=float(average(margin, query)[use].mean()),
            mean_abs_delta_margin=float(average(np.abs(margin), query)[use].mean()),
        )
    return dict(
        owners=int(use.sum()),
        families=len(np.unique(family[use])),
        pairs=int(mask.sum()),
        issued=float(values.mean()),
        changes=shift,
        weight=None if weights is None else [stats(x[use]) for x in weights],
        max_error=float(np.abs(error[mask]).max()),
        replay_flips=int(np.sum(win(parts["replay"])[mask] != baseline[mask])),
    )


def run(args):
    grade = prior.entry(prior.ROOT / "grade" / "grade.json", args.grade)
    require(
        grade["fit"] == args.fit
        and grade["issued"] == args.issue
        and grade["controls"] == judge.CONTROL
        and grade["grader"] == data.digest(judge.__file__),
        "wrong assay",
    )
    c = prior.prepare(judge.CONTROL)
    owner, query, axis, physical, slots = selection(c)
    kind = drawings(c)[owner]
    previous = old.tape(prior.SCORE)[2]
    scores = issue.tape(args.issue, args.fit)
    raw = dict(joint=previous[1][axis].astype(float))
    raw.update({name: scores[i][axis].astype(float) for i, name in enumerate(issue.ARMS)})
    del previous, scores
    packed = c.bank.bits[physical]
    issue.stream.release_pages(c.bank.bits)
    density = np.bitwise_count(packed).sum(axis=1, dtype=np.int32)[slots]
    difference = np.abs(np.diff(density, axis=1)[:, 0])
    same_count = average((difference == 0).astype(float), query)
    plan = issue.panel_nested.Plan()
    models = issue.load(plan, args.fit)
    models["joint"] = frozen.load(plan, "cuda")["joint"]
    spectrum = refit_spectra.load().for_fit(plan.rows(0))
    require(np.array_equal(spectrum.owners, c.bank.owners), "wrong observation axis")
    table = data.Device(data.Inputs(spectrum, np.empty((len(c.answers), 0), np.uint8), c.bank.group, {}))
    cases = {}
    drift = {
        "matching": kind == 0,
        "divergent": kind > 0,
        "torsion": kind == 1,
        "drawing": kind == 2,
        "different_count": same_count == 0,
        "equal_count": same_count == 1,
    }
    for name, model in models.items():
        parts, weights = project(model, table, owner, query, packed, slots)
        cases[name] = {}
        for k, t in zip(("close", "very_close"), prior.THRESHOLDS, strict=True):
            matched = c.edges.best[owner] >= t
            strata = {k: matched, **{k + "_" + s: matched & m for s, m in drift.items()}}
            for key, mask in strata.items():
                if not mask.any():
                    continue
                summary = compare(
                    name,
                    raw[name],
                    parts,
                    weights,
                    query,
                    mask,
                    c.family[owner],
                    grade["cells"][k] if key == k else None,
                )
                summary["density_gap"] = float(average(difference, query)[mask].mean())
                cases[name][key] = summary
    issue.stream.open_bank(issue.BANK)
    return dict(
        grade=args.grade,
        issuer=data.digest(__file__),
        primary=prior.SCORE,
        issued=args.issue,
        fit=args.fit,
        drawings=len(packed),
        pairs=len(query),
        cases=cases,
        allow_promotion=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "issue", "grade"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    output = prior.ROOT / "mechanism.json"
    require(not output.exists() and not output.is_symlink(), "already issued")
    base.configure()
    with usage.Scope() as scope:
        result = run(args)
    result.update(
        scope=scope.report(),
        usage=usage.process(),
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print("Mechanism", data.digest(output), result["usage"], result["allocated"], result["reserved"])


if __name__ == "__main__":
    main()
