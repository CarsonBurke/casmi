"""Matched decisions and rival evidence decomposition from frozen interventions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import cleavage_audit as audit
from scripts.discovery import cleavage_grade as original
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_live_grade as live
from scripts.discovery import rel_reader_grade as reader
from scripts.discovery.refit_model_data import require

PINS = {
    "receiver": "1a72d7ba6ad30b664cbcf315fad861af16f295915038f7009f51b0a669ff730a",
    "historical": "44e2f838edd683ecb7d7381e08e0bbe1f00e14a294d53d39deb841cf8d5faf20",
}
ORIGINAL = {
    "receiver": "ca6ec72c2a79a7ea92e2a54918feb0e2b5da7c9d39d543d8133950da69d013ad",
    "historical": "c671b4c81b5eb86b0ab798b26091c809701c1ac03292116da0d0df5d0db2e9d6",
}
NAMES = ("signed", "offset", "replay", *audit.ARMS[1:])
RANK = ("rr25", "first", "paid")
HISTORY = (
    "all",
    "np250",
    "np_lowlit",
    "np_highlit",
    "heavy550_notwin",
    "pub",
    "e180",
    "c3",
    "v13_C1C2",
    "v13_C1",
    "v13_C2",
    "v13_C2_np",
    "v13_C2_nonnp",
    "single_scan",
    "multiple_scan",
    "no_known_contact_family",
    "contracted_menu",
)
TRAIN = (
    "all",
    "unseen",
    "rotation",
    "rotation_never",
    "neither",
    "reader",
    "reader_never",
    "native_first",
    "native_2_to25",
    "native_26_to128",
)
COVER = (
    "equal",
    "equal_empty",
    "equal_nonempty",
    "unique",
    "bilateral",
    "unilateral",
    "clean_menu",
    "repeated_peak_menu",
    "rail_menu",
)


def attach(role):
    doc, base, tape, response, gradient = audit.read(role, PINS[role])
    archive = original.ROOT / role / "grade.json"
    require(data.digest(archive) == ORIGINAL[role], "wrong comparison")
    ref = json.loads(archive.read_text())
    require(
        ref["menu"] == base.menu == tape.menu and ref["fit"] == audit.FIT and ref["issue"] == tape.sha256,
        "old controls changed",
    )
    valid = np.isfinite(base.transfer)
    pair = original.merge(base, tape, audit.PINS[role], role, tape.menu, valid)
    words, flags, _ = original.census(role, valid, pair, tape.menu)
    # All scores and physical axes verified first.
    keys, rows, smiles, formulas = None, None, None, None
    if role == "receiver":
        menu = original.rel_issue.load_receiver()
        require(menu.sha256 == base.menu and np.array_equal(valid, menu.valid), "changed menu")
        labels = original.rel_issue_grade.attach(menu)
        target, family = labels.target, labels.family
        strata = reader.strata(menu, labels, original.rel_issue.load_fit())
        masks = {k: strata[k] for k in TRAIN}
    else:
        history = live.inputs.load(tape.menu)
        rows = history.selected()
        require(np.array_equal(valid, rows >= 0), "wrong menu")
        keys = history.keys[rows]
        truth, target, family, strata, _ = original.previous.historical_labels(history, rows)
        require(
            np.array_equal(((keys == truth[:, None]) & valid).any(1), target < valid.shape[1]),
            "wrong answers",
        )
        masks = {k: strata[k] for k in HISTORY}
        _, _, tab = live.inputs.source.offers()
        require(np.array_equal(tab["mk"].to_numpy(), history.keys), "wrong structures")
        smiles = tab["smiles"].to_numpy()[rows]
        formulas = tab["formula"].to_numpy()[rows]
    same, support = original.support(words, flags, valid, target)
    masks.update({k: support[k] for k in COVER})
    masks = {k: v for k, v in masks.items() if v.any()}
    all_channels = (*audit.ARMS, *audit.COUNTS, *("d_" + k for k in audit.PROJECTIONS))
    channels = dict(zip(all_channels, response, strict=True))
    require(
        np.allclose(channels["paired"], channels["no_absence"] + channels["absence_only"], atol=2e-5),
        "decomposition failed",
    )
    return SimpleNamespace(
        role=role,
        base=base,
        tape=tape,
        ref=ref,
        doc=doc,
        valid=valid,
        keys=keys,
        channels=channels,
        grad=gradient,
        target=target,
        family=family,
        same=same,
        masks=masks,
        smiles=smiles,
        formulas=formulas,
    )


def ordered(z, target, keys):
    if keys is None:
        return reader.positions(z, target)[0], z.argmax(1)
    require(keys.shape == z.shape and np.isfinite(z).any(1).all(), "invalid lexical scores")
    order = np.lexsort((keys, -z), axis=1)
    match = order[:, :25] == target[:, None]
    rr = np.where(match.any(1), 1.0 / (1 + match.argmax(1)), 0.0)
    return np.column_stack((rr, rr == 1, rr > 0)), order[:, 0]


def rivals(z, target, valid, which):
    rows = np.arange(len(target))
    hit = target < z.shape[1]
    col = np.where(hit, target, 0)
    price = z[rows, col]
    ok = valid & hit[:, None] & (np.arange(z.shape[1]) != col[:, None])
    require(np.isfinite(price[hit]).all() and not (which & ~ok).any(), "invalid target")
    credit = (z < price[:, None]).astype(np.float32)
    credit += (z == price[:, None]) * 0.5
    out = []
    for pair in (which, ok & ~which):
        size = pair.sum(1)
        out.append(np.where(size > 0, (pair * credit).sum(1) / np.maximum(1, size), np.nan))
    top = z.max(1)
    nll = np.log(np.exp(z - top[:, None]).sum(1).astype(float)) + top - price
    return np.column_stack((*out, np.where(hit, nll, np.nan)))


def summaries(metrics, mask):
    out = {}
    for i, k in enumerate((*RANK, "same_auc", "other_auc", "conditional_nll")):
        v = metrics[mask, :, i]
        active = np.isfinite(v[:, 0])
        require(np.array_equal(np.isfinite(v), np.broadcast_to(active[:, None], v.shape)), "changed support")
        if active.any():
            out[k] = dict(zip(NAMES, v[active].mean(0).tolist(), strict=True))
    return out


def intervals(p, metrics):
    if p.role == "receiver":
        delta = metrics[:, 1:, :3] - metrics[:, :1, :3]
        bands, simultaneous = reader.round_grade.intervals(p.family, delta, draws=reader.DRAWS)
        return dict(
            draws=reader.DRAWS,
            comparisons={
                k: {
                    key: dict(
                        delta=float(delta[:, i, j].mean()),
                        ci95=bands[i, j].tolist(),
                        simultaneous95=simultaneous[i, j].tolist(),
                    )
                    for j, key in enumerate(RANK)
                }
                for i, k in enumerate(NAMES[1:])
            },
        )
    return live.judge.intervals(
        p.family,
        p.masks,
        dict(zip(NAMES, metrics[:, :, 0].T, strict=True)),
        [(k, "signed") for k in NAMES[1:]],
    )


def summary_stats(x):
    return dict(
        mean=float(np.mean(x)),
        q10_median_q90=np.quantile(x, [0.1, 0.5, 0.9]).tolist(),
        positive=float((x > 0).mean()),
    )


def derivatives(p, mask):
    row = mask & (p.target < p.valid.shape[1])
    sums = p.grad[row].sum(0, dtype=float)
    norm = np.array(
        [np.sum(p.channels[name][row], dtype=float) * mult for name, mult in (("cuts", 2), ("events", 1))]
    )
    strength = sums / np.maximum(1, norm.repeat(32))
    return dict(
        mean_l1=dict(zip(audit.COLUMNS, strength.tolist(), strict=True)),
        cut_sides=float(norm[0]),
        events=float(norm[1]),
    )


def evidence(p, mask, primary, timing):
    """Truth minus selected rival. Fix rival identity before probing any counterfactual."""
    k = p.valid.shape[1]
    rows = np.flatnonzero(mask & (p.target < k) & (p.target != primary))
    if not len(rows):
        return {"n": 0}
    a, b = p.target[rows], primary[rows]

    def diff(x):
        return (x[rows, a] - x[rows, b]).astype(float)

    d = {k: diff(x) for k, x in p.channels.items()}
    out = dict(
        n=len(rows),
        same=int(p.same[rows, b].sum()),
        q={k: summary_stats(x) for k, x in d.items()},
        strength={k: summary_stats(d["paired"] - d[k]) for k in audit.ARMS[1:]},
        before=summary_stats(diff(timing)),
    )
    projections = {}
    for name, k in zip(
        audit.PROJECTIONS, ("exchange_root", "exchange_inventory", *audit.PROJECTIONS[2:]), strict=True
    ):
        derivative = d["d_" + name]
        actual = d[k] - d["paired"]
        projections[k] = dict(
            finite=float(actual.mean()),
            linearized=float(derivative.mean()),
            agreement=float(np.mean(derivative * actual > 0)),
            cosine=float(
                np.dot(derivative, actual) / max(1e-12, np.linalg.norm(derivative) * np.linalg.norm(actual))
            ),
        )
    out["directions"] = projections
    return out


def turnover(p, mask, metrics, leaders, source, full, *, details):
    after, before = leaders[:, 0], leaders[:, 1]
    new, old = metrics[:, 0, 0], metrics[:, 1, 0]
    row = np.arange(len(mask))
    wins = mask & (after == p.target) & (before != p.target)
    costs = mask & (after != p.target) & (before == p.target)
    delta = new - old
    equal_cost = mask & p.same[row, after]
    lost = np.where(mask, np.maximum(-delta, 0.0), 0.0)
    gained = np.where(mask, np.maximum(delta, 0.0), 0.0)
    same_score = np.where(p.same, full, -np.inf)
    best_same = same_score.argmax(1)
    shared = mask & p.same.any(1)
    report = dict(
        n=int(mask.sum()),
        retained=int((mask & (p.target < p.valid.shape[1])).sum()),
        changed=int((mask & (before != after)).sum()),
        gains=int(wins.sum()),
        losses=int(costs.sum()),
        gains_equal=int((wins & p.same[row, before]).sum()),
        losses_equal=int((costs & equal_cost).sum()),
        gained_rr=float(gained.sum() / mask.sum()),
        lost_rr=float(lost.sum() / mask.sum()),
        lost_to_equal_leader_rr=float(lost[equal_cost].sum() / mask.sum()),
        leader_switch_loss_rr=float(lost[costs].sum() / mask.sum()),
        largest_twelve_rr=float(np.sort(lost)[-12:].sum() / mask.sum()),
        winners=evidence(p, wins, before, source),
        reversals=evidence(p, costs, after, source),
        same_rival=evidence(p, shared, best_same, source),
        failed=evidence(p, mask, after, source),
    )
    if details and p.smiles is not None:
        cases = []
        # Individual top-one switches and large paid losses retain their literal
        # source strings. Both support and hypothesis counts refer to the same tape.
        for i in np.flatnonzero(wins | costs | (mask & (lost > 0.2))):
            a = p.target[i]
            b = before[i] if wins[i] else after[i]
            cases.append(
                dict(
                    row=int(i),
                    rr=[float(old[i]), float(new[i])],
                    same=bool(p.same[i, b]),
                    smiles=[str(p.smiles[i, a]), str(p.smiles[i, b])],
                    formula=[str(p.formulas[i, a]), str(p.formulas[i, b])],
                    channels={k: [float(x[i, a]), float(x[i, b])] for k, x in p.channels.items()},
                    offset=[float(source[i, a]), float(source[i, b])],
                    final=[float(full[i, a]), float(full[i, b])],
                    credit=dict(zip(NAMES, metrics[i, :, 0].tolist(), strict=True)),
                )
            )
        report["cases"] = cases
    return report


def compare(p, kind, slices):
    source = getattr(p.base, kind)
    tag = "paired" if kind == "transfer" else "paired_joint"
    full = p.tape.logits[p.tape.arms.index(tag)]
    metrics = np.empty((len(p.valid), len(NAMES), 6), float)
    leaders = np.empty((len(p.valid), len(NAMES)), int)
    for i, name in enumerate(NAMES):
        if name == "signed":
            z = full
        elif name == "offset":
            z = source
        else:
            z = source + p.channels["paired" if name == "replay" else name]
        metrics[:, i, :3], leaders[:, i] = ordered(z, p.target, p.keys)
        metrics[:, i, 3:] = rivals(z, p.target, p.valid, p.same)
    points = {key: summaries(metrics, mask) for key, mask in p.masks.items()}
    for key, value in points.items():
        if key not in p.ref["cells"]:
            continue
        for branch, ref in (("signed", tag), ("offset", kind)):
            for m in RANK:
                require(
                    abs(p.ref["cells"][key]["scores"][ref][m] - value[m][branch]) < 1e-10,
                    "control score changed",
                )
    attribution = {
        key: turnover(p, p.masks[key], metrics, leaders, source, full, details=key == "np250")
        for key in slices
    }
    bands = intervals(p, metrics)
    if p.role == "historical":
        for branch, ref in (("signed", tag), ("offset", kind)):
            require(
                abs(bands["scores"]["exact"][branch] - p.ref["full"]["scores"]["exact"][ref]) < 1e-10,
                "wrong mixture",
            )
    return dict(points=points, attribution=attribution, intervals=bands)


def run(role, scope):
    p = attach(role)
    slices = (
        ["all", "equal", "unique", "neither"]
        if role == "receiver"
        else [
            "all",
            "np250",
            "v13_C2_np",
            "c3",
            "e180",
            "heavy550_notwin",
            "contracted_menu",
            "no_known_contact_family",
        ]
    )
    slices = [k for k in slices if k in p.masks]
    result = dict(
        inputs=p.doc["binding"],
        issue=PINS[role],
        original=ORIGINAL[role],
        role=role,
        allow_promotion=False,
        names=list(NAMES),
        usage=usage.process(),
        issuer=data.digest(__file__),
        derivatives={k: derivatives(p, p.masks[k]) for k in slices},
        code={
            m.__name__: data.digest(m.__file__)
            for m in (audit, original, reader, reader.round_grade, live, live.judge, original.previous)
        },
    )
    for kind in ("transfer", "joint"):
        result[kind] = compare(p, kind, slices)
        if role == "receiver":
            scores = result[kind]["points"]["all"]["rr25"]
        else:
            scores = result[kind]["intervals"]["scores"]["exact"]
        print(role, kind, {k: round(v, 6) for k, v in scores.items()}, flush=True)
    result["usage"] = usage.process()
    result["scope"] = scope.report()
    root = audit.ROOT / "grade" / role
    require(not root.exists(), "already graded")
    root.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root.parent) as temp:
        d = Path(temp) / "grade"
        d.mkdir()
        (d / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        d.rename(root)
    print("Graded", data.digest(root / "report.json"), result["scope"], result["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=list(PINS))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(parser.parse_args().role, scope)
