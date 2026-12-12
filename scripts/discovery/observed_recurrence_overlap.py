"""Compare signed omitted trajectory support on retained answer and isomer pairs."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np

from casmi import usage
from scripts.discovery import observed_cross_scale_rivals as rivals
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_product_event as issue
from scripts.discovery import observed_product_event_grade as grade
from scripts.discovery import observed_recurrence_phase as phase
from scripts.discovery import observed_scan_constant_grade as scan
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import recurrence_batch as rb
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

GRADES = {
    "history": "e4724b82d6ebbb7a79ccdd1e2e044664c1dd70a2b6d6bc34473b20722e97246d",
    "prospective": "23b210fff2dd66df35be1b58ae767735c362a7a4e5336abce39309b0789b04ce",
}
SELECTORS = ("symmetric", "original", "prior")
TOL = rivals.first.TOL
DRAWS = 8192


def choose(menu, values, slot):
    """As in the previous grade, prefer the largest within-formula posterior under either arm."""
    g = rivals.issue.Geometry(menu.groups, menu.scores)
    hit = np.flatnonzero(slot < menu.sid.shape[1])
    require((menu.sid[hit, slot[hit]] >= 0).all(), "padded answer")
    truth = g.recover(np.arange(len(g.base)))[hit, slot[hit]].astype(np.int64)
    q = rivals.exposures(g.structure, hit, truth)
    indices = rivals.select(
        g.structure, q, g.base, values["quality"][g.cells], values["conditional"][g.cells]
    )
    columns = np.column_stack([q.answer[q.index.starts], *(q.other[indices[k]] for k in SELECTORS)])
    row, col = g.cells
    require(
        np.all(row[columns] == q.owner[:, None])
        and np.array_equal(col[columns[:, 0]], slot[q.owner])
        and np.all(columns[:, 1:] != columns[:, :1]),
        "changed isomer or answer",
    )
    return q.owner, col[columns]


@dataclass(frozen=True)
class Profiles:
    # First coordinate is query. Second is answer followed by the chosen rivals.
    # Final coordinate is actual, positive shift, negative shift.
    unique: np.ndarray
    paths: np.ndarray
    weighted: np.ndarray
    shared: np.ndarray


def profiles(x, position, span, local, owner, slots):
    """Gather each selected physical drawing once, then intersect verified component buckets."""
    width = position.shape[1]
    valid = position >= 0
    physical = position[valid]
    require(
        position.shape == (len(x.owner), width)
        and np.array_equal(physical // width, x.owner[np.nonzero(valid)[0]])
        and np.unique(physical).size == physical.size
        and span.shape == (position.size + 1, 2)
        and x.off.shape == (len(span),)
        and len(local) == len(x.events) == x.off[-1]
        and len(owner) == len(slots)
        and slots.ndim == 2
        and (np.diff(owner) > 0).all()
        and np.all((owner >= 0) & (owner < len(x.axis) - 1))
        and np.all((slots >= 0) & (slots < width)),
        "invalid physical addresses",
    )
    inverse = np.full((len(x.axis) - 1) * width, -1, np.int64)
    inverse[physical] = np.flatnonzero(valid)
    chosen = inverse[owner[:, None] * width + slots]
    require((chosen >= 0).all(), "missing drawing")
    p, back = np.unique(chosen.ravel(), return_inverse=True)
    back = back.reshape(chosen.shape)
    start = x.off[p]
    length = x.off[p + 1] - start
    row = np.repeat(np.arange(len(p)), length)
    j = np.arange(len(row)) + (start - (np.cumsum(length) - length))[row]
    r = x.events[j]
    q = x.owner[p // width]
    component = r[:, 0].astype(np.int32) + 256 * r[:, 1].astype(np.int32) + x.axis[q[row]]
    window = r[:, 5] & 3
    bucket = span[p[row], 1] + ((local[j] >> 16) & 65535)
    _, first, reverse = np.unique(bucket, return_index=True, return_inverse=True)
    key = 3 * component + window
    require(
        np.all(component < x.axis[q[row] + 1])
        and np.all(window < 3)
        and np.all(r[:, 10] > 0)
        and np.all(bucket < span[p[row] + 1, 1])
        and np.array_equal(np.bincount(row[first], minlength=len(p)), span[p + 1, 1] - span[p, 1])
        and np.array_equal(key[first][reverse], key)
        and np.array_equal(r[first, 10][reverse], r[:, 10])
        and np.all(x.support.ravel()[key] >= r[:, 10]),
        "changed route or bucket",
    )
    # Answer/rival can share an observed component even if the directing paths disagree.
    # Encode the global component and phase. Owner is therefore part of the key.
    draw = row[first]
    mark = key[first]
    occurrence = np.zeros(3 * int(x.axis[-1]), np.bool_)
    is_answer = np.zeros(len(p), bool)
    is_answer[back[:, 0]] = True
    occurrence[mark[is_answer[draw]]] = True
    require(
        np.unique(draw * len(occurrence) + mark).size == len(draw),
        "split component bucket",
    )

    def counts(index, weights=None):
        table = np.bincount(index, weights=weights, minlength=3 * len(p)).reshape(-1, 3)
        return table[back]

    names = 3 * row + window
    selected = names[first]
    return Profiles(
        unique=counts(selected),
        paths=counts(names),
        weighted=counts(selected, 1.0 / r[first, 10]),
        shared=counts(selected[occurrence[mark]]),
    )


def contrast(table, i):
    gap = table[:, 0] - table[:, i]
    return gap[:, 0] - 0.5 * (gap[:, 1] + gap[:, 2])


def signs(x, eps=TOL):
    return (x > eps).astype(np.int8) - (x < -eps)


def agreement(a, b):
    use = (a != 0) & (b != 0)
    return dict(defined=int(use.sum()), agreed=int(np.sum(use & (a == b))))


def margin(old, new):
    wrong = old < -TOL
    positive = new - old > TOL
    subset = wrong & positive
    return dict(
        wrong=int(wrong.sum()),
        improved=int(subset.sum()),
        still_wrong=int(np.sum(subset & (new < -TOL))),
        recovered=int(np.sum(wrong & (new > TOL))),
        lost=int(np.sum((old > TOL) & (new < -TOL))),
    )


def describe(p, owner, slots, prices, base, family, i, *, draws=DRAWS):
    pair = (owner, slots[:, 0]), (owner, slots[:, i])

    def gap(x):
        return x[pair[0]] - x[pair[1]]

    score = {k: gap(prices[k]) for k in ("conditional", "quality", "erased", "location", "common_penalty")}
    prior = gap(base)
    old, new = score["erased"], score["conditional"]
    delta = new - old
    location = score["location"] - old
    penalty = score["common_penalty"] - old
    np.testing.assert_allclose(location + penalty, delta, rtol=0, atol=1e-10)
    shared = p.shared[:, i]
    left, right = p.unique[:, 0] - shared, p.unique[:, i] - shared
    require((left >= 0).all() and (right >= 0).all(), "invalid shared components")
    total = left + right + shared
    active = total.sum(1) > 0
    different = left[:, 0] + right[:, 0] > 0
    require(
        not (np.abs(delta[~active]) > TOL).any() and not (np.abs(location[~active]) > TOL).any(),
        "changed unsupported pair",
    )
    direction = dict(
        measured=signs(left[:, 0] - right[:, 0], 0),
        counts=signs(contrast(p.unique, i), 0),
        weighted=signs(contrast(p.weighted, i), 1e-12),
        path_count=signs(contrast(p.paths, i), 0),
        location=signs(location),
        net=signs(delta),
        common_penalty=signs(penalty),
        fewer_paths=signs((p.paths[:, i] - p.paths[:, 0]).sum(1), 0),
    )
    cells = {
        "all": np.ones(len(owner), bool),
        "supported": active,
        "measured_union": total[:, 0] > 0,
        "measured_different": different,
        "only_shared_measured": (total[:, 0] > 0) & ~different,
        "displaced_only": active & (total[:, 0] == 0),
        "identical_all_windows": active & ((left + right).sum(1) == 0),
    }
    result = {}
    for name, mask in cells.items():
        if not mask.any():
            continue
        local = {k: x[mask] for k, x in direction.items()}
        signed = np.column_stack(list(local.values()))
        preference = (signed + 1) * 0.5
        rates = {
            k: dict(
                positive=int((v > 0).sum()),
                tied=int((v == 0).sum()),
                preference=float(preference[:, j].mean()),
            )
            for j, (k, v) in enumerate(local.items())
        }
        size = scan.size(family, mask)
        if i == 1 and name in ("all", "supported", "measured_different") and size["families"] > 1:
            _, bands = round_grade.intervals(family[mask], preference[:, :, None], draws=draws)
            for metric, interval in zip(rates.values(), bands[:, 0], strict=True):
                metric["simultaneous95"] = interval.tolist()
        result[name] = dict(
            n=int(mask.sum()),
            concentration=size,
            answer_only=left[mask].sum(0).tolist(),
            rival_only=right[mask].sum(0).tolist(),
            shared=shared[mask].sum(0).tolist(),
            signals=rates,
            sign_agreement={
                f"{k} vs {signal}": agreement(local[k], local[signal])
                for k, signal in (
                    ("counts", "location"),
                    ("weighted", "location"),
                    ("path_count", "location"),
                    ("counts", "net"),
                    ("fewer_paths", "common_penalty"),
                )
            },
            physical=margin((old - prior)[mask], (new - prior)[mask]),
            posterior=margin(old[mask], new[mask]),
            prior_overturns=int(((new > TOL) & (new - prior < -TOL) & mask).sum()),
            prior_erases=int(((new < -TOL) & (new - prior > TOL) & mask).sum()),
            abs_mean={
                k: float(np.abs(v[mask]).mean())
                for k, v in dict(
                    location=location, penalty=penalty, change=delta, previous=old, prior=prior
                ).items()
            },
        )
    return result


def verify_rivals(previous, owner, slots, values, base):
    """Match prior physical and posterior comparisons, including rescued and lost pairs."""
    ref = previous["rivals"]["structure"]
    require(len(owner) == ref["owners"], "lost eligible rival")
    controls = ref["contrasts"]["conditional - quality"]
    for signal in ("posterior", "physical"):
        for i, selector in enumerate(SELECTORS[:2], start=1):

            def score(arm, i=i, signal=signal):
                v = values[arm] if signal == "posterior" else values[arm] - base
                return rivals.preference(v[owner, slots[:, 0]] - v[owner, slots[:, i]])

            old, new = score("quality"), score("conditional")
            report = dict(
                old=old.mean(),
                new=new.mean(),
                won=np.mean((old == 0) & (new == 1)),
                lost=np.mean((old == 1) & (new == 0)),
            )
            require(
                all(abs(controls[signal][selector][k] - v) < 1e-12 for k, v in report.items()),
                "different previous pair scores",
            )


def assess(role):
    require(role in GRADES, "no protected outcomes")
    run = issue.trial("recurrence_contrast_issue")
    previous = json.loads(issue.checked(run.root / f"{role}_grade.json", GRADES[role]))
    require(previous["role"] == role and previous["grader"] == data.digest(grade.__file__), "wrong grade")
    effects, doc = issue.load(run, previous["fit"], previous["pin"])
    grade.controls(run, effects, doc)
    terms, *_ = phase.verify(run, previous["fit"], previous["pin"], effects, doc, previous["phase"]["pin"])[
        role
    ]
    order, source = issue.event.products.menus()
    menu = order[role]["products"]
    require(
        issue.axes(menu) == doc["reports"][role]["axes"]
        and source["reports"][role]["owners"] == previous["owners"],
        "different menu",
    )
    values = dict(zip(run.ARMS, effects[role]["products"], strict=True))
    prices = {k: menu.scores + v for k, v in (values | terms).items()}
    del effects, values, terms
    bank, layout, z, raw = rank.open_all(role, *judge.closure()[role])
    del z
    require(data.sha(bank.ids) == previous["owners"], "crossed owner order")
    labels = judge.labels(bank, layout, raw)
    del bank, layout, raw
    require(
        data.sha(labels.family) == previous["family"] and data.sha(labels.truth_key) == previous["truth"],
        "changed outcome geometry",
    )
    owner, slots = choose(menu, prices, ladder.target_slots(menu, labels))
    verify_rivals(previous, owner, slots, prices, menu.scores)

    # Reconstruct the virtual-to-physical permutation on the original signed channel profiles.
    model = issue.resolve
    virtual = issue.project(
        role,
        order[role],
        previous["owners"],
        model.ext.load(model.products.EXTENDED)[0][role],
        model.products.load(model.PIN)[0][role],
    )
    x = rb.rr.load(role, rb.segments.PINS[role])
    x.bind(virtual)
    position = virtual.position
    del virtual, order
    ids = rb._read_segments(role, None)
    p = profiles(x, position, ids["span"][0], ids["local"][0], owner, slots)
    del ids, x
    result = {
        k: describe(p, owner, slots, prices, menu.scores, labels.family[owner], i)
        for i, k in enumerate(SELECTORS, start=1)
    }
    return dict(
        role=role,
        grade=GRADES[role],
        trial=run.name,
        pin=previous["pin"],
        components=previous["phase"]["pin"],
        segments=rb.PINS[role],
        routes=rb.segments.PINS[role],
        answer=data.sha(slots[:, 0]),
        comparisons={k: data.sha(slots[:, i]) for i, k in enumerate(SELECTORS, start=1)},
        grader=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (grade, issue, phase, rivals, rb, rb.rr, judge, rank, ladder, scan, round_grade)
        },
        tolerance=TOL,
        draws=DRAWS,
        results=result,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(GRADES))
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = assess(args.role)
    report.update(usage=usage.process(), scope=scope.report())
    path = issue.event.ROOT / report["trial"] / f"{args.role}_overlap.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(args.role, data.digest(path), report["usage"], report["scope"])
    print(report["results"]["symmetric"].get("measured_different"))
