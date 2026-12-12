"""After issue, distinguish training exposure from changed chemical discrimination."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import cross_formula_issue as trial
from scripts.discovery import event_grade as grade
from scripts.discovery import (
    fit_routes_target,
    route_training,
    transfer_exchange,
    yield_reader_issue,
    yield_reissue,
)
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import rel_reader_grade as reader
from scripts.discovery.refit_model_data import require, sha

PINS = {
    "receiver": "fe82df252d7f49acd63101bee477602b10bd90c04372162b5b46f5660be71151",
    "historical": "b296730f3f3f9a4015b13c2377c969a3c60fa435d76680d7d5495097fb620ce8",
}
PAIRS = (
    ("cross", "repeat"),
    ("cross", "restricted"),
    ("cross_joint", "repeat_joint"),
    ("cross_joint", "restricted_joint"),
    ("outside_joint", "cross_joint"),
)


def exposure(truth, sid, groups, target):
    """Count exact SID occurrences in four disjoint sets of training slots.

    A missed owner gives no conditional ranking gradient. Its choices are
    negative examples only in the outside arm. On reached owners, extra
    formula competitors enter the cross objective but not the restricted one.
    """
    n, k = sid.shape
    valid = sid >= 0
    require(
        groups.shape == valid.shape
        and np.array_equal(groups >= 0, valid)
        and valid.any(1).all()
        and target.shape == (n,)
        and ((target >= 0) & (target <= k)).all(),
        "wrong training support",
    )
    hit = target < k
    own = groups[np.arange(n), np.where(hit, target, 0)]
    require((own[hit] >= 0).all(), "positive in padding")
    positive = target[:, None] == np.arange(k)
    same = valid & hit[:, None] & (own[:, None] == groups) & ~positive
    extra = valid & hit[:, None] & (own[:, None] != groups)
    failed = valid & ~hit[:, None]
    fields = dict(positive=positive, same=same, extra=extra, failed=failed)
    counts = {key: int(mask.sum()) for key, mask in fields.items()}
    require(sum(counts.values()) == valid.sum(), "unassigned FIT positions")
    counts.update(
        reached_with_extra=int(extra.any(1).sum()),
        reached_without_same=int((hit & ~same.any(1)).sum()),
        missed=int((~hit).sum()),
    )
    contacts = {}
    for key, mask in fields.items():
        ids = sid[mask]
        ids.sort()
        contacts[key] = reader.contacts(truth, ids)
    return contacts, counts


def groups(p, use):
    """Owner estimates with family bands per subgroup, never used as decisions."""
    out = dict(n=int(use.sum()))
    if not out["n"]:
        return out
    m = p.metrics
    change = grade.intervals(m.names, m.rank[use, :, :1], ("rr",), p.family[use], PAIRS, p.draws)
    out["pairs"] = {label: [v["rr"]["delta"], *v["rr"]["simultaneous95"]] for label, v in change.items()}
    out["cross_joint"] = m.rank[use, m.names.index("cross_joint"), 0].mean()
    return out


def matched(group, target, contact, width, delta):
    """Contrast groups sharing the same composition and original rank band.

    Weight each common stratum equally. Other properties of the answer and
    query can still differ between contacted and uncontacted owners.
    """
    yes, no = reader.shared_support(group, target, contact, width)
    out = dict(contact=int(yes.sum()), uncontacted=int(no.sum()))
    if not out["contact"]:
        return out
    band = 3 * group + (target > 0) + (target >= metric.MAX_RANK)
    strata = np.unique(band[yes])
    require(np.array_equal(strata, np.unique(band[no])), "different support")
    out["strata"] = len(strata)
    for key, mask in (("yes", yes), ("no", no)):
        b = band[mask]
        out[key] = float((np.bincount(b, weights=delta[mask])[strata] / np.bincount(b)[strata]).mean())
    return out


def supplied(p, ref):
    menu = grade.old.rel_issue.load_receiver()
    bank = menu.bits.bank
    truth = reader.rel_bank.sids(bank, reader.catalogue_replay.answers(bank))
    hit = p.masks["retained"]
    require(
        menu.sha256 == ref["menu"]
        and np.array_equal(truth >= 0, p.masks["indexed"])
        and np.array_equal(truth[hit], menu.sid[np.flatnonzero(hit), p.target[hit]]),
        "wrong evaluation address",
    )
    labels = fit_routes_target.load(trial.TRAIN.TARGET)
    require(labels.menu == trial.TRAIN.MENU, "wrong FIT menu")
    fit = route_training.extras(labels.menu, ("sid", "groups"))
    counts, support = exposure(truth, fit["sid"], fit["groups"], labels.target)
    del fit
    masks = {k: values > 0 for k, values in counts.items()}
    extra, failed, same = (masks[k] for k in ("extra", "failed", "same"))
    masks.update(
        extra_only=extra & ~same & ~failed,
        failed_only=failed & ~same & ~extra,
        clean=~(extra | failed | same | masks["positive"]),
        no_extra=~extra,
        no_failed=~failed,
    )
    comparisons = {}
    m = p.metrics
    for key, a, b in (
        ("extra", "cross_joint", "restricted_joint"),
        ("failed", "outside_joint", "cross_joint"),
    ):
        d = m.rank[:, m.names.index(a), 0] - m.rank[:, m.names.index(b), 0]
        comparisons[key] = matched(bank.group, p.target, masks[key], menu.sid.shape[1], d)
    return dict(
        support=support,
        queries={k: [int((v > 0).sum()), int(v.sum())] for k, v in counts.items()},
        retained={k: groups(p, hit & use) for k, use in masks.items()},
        common=comparisons,
    )


def compositions(formula, valid, target):
    """Identify heterogeneous historical menus. An empty formula is unknown."""
    n, k = valid.shape
    require(
        formula.shape == valid.shape
        and valid.any(1).all()
        and target.shape == (n,)
        and ((target >= 0) & (target <= k)).all(),
        "bad historical composition",
    )
    row = np.arange(n)
    known = np.ones(n, bool) if formula.dtype.kind in "iu" else ~((formula == "") & valid).any(1)
    mixed = (valid & (formula != formula[row, valid.argmax(1), None])).any(1)
    hit = target < k
    choice = np.where(hit, target, 0)
    require(valid[row[hit], choice[hit]].all(), "invalid historical answer")
    same = valid & known[:, None] & hit[:, None] & (formula == formula[row, choice, None])
    return dict(unknown=~known, mixed=known & mixed, single=known & ~mixed), same


def within(z, target, lexical, same):
    """Conditional on reach, remove all different formulas and split the log loss exactly."""
    hit = target < z.shape[1]
    row = np.flatnonzero(hit)
    col = target[row]
    require(same[row, col].all() and np.isfinite(z[same]).all(), "wrong oracle mask")
    masked = np.where(same[row], z[row], -np.inf).astype(float)
    order = np.lexsort((lexical[row], -masked), axis=1)
    rank = 1 + (order == col[:, None]).argmax(1)
    rr = np.zeros(len(z))
    rr[row] = np.where(rank <= metric.MAX_RANK, 1.0 / rank, 0)
    logp = np.logaddexp.reduce(masked, axis=1)
    nll = np.zeros((len(z), 2))
    nll[row, 0] = logp - z[row, col]
    nll[row, 1] = np.logaddexp.reduce(z[row].astype(float), axis=1) - logp
    return rr, nll


def decomposition(p, history, tape, ref):
    """Audit formula metadata with the authenticated raw atom inventory on all archived menus."""
    selected = history.selected()
    valid = selected >= 0
    formula = transfer_exchange.historical_formula(history, selected)
    known, labelled = compositions(formula, valid, p.target)
    b = grade.old.ion_bridge_live.load()
    require(
        b.sha256 == ref["physical"]["bridge"] and np.array_equal(b.index != 0, valid),
        "changed historical inventory",
    )
    # Complete element-count vectors on the original drawing, including
    # attached H. No adduct inference or assumed charge neutralization.
    atoms = np.ascontiguousarray(b.whole[:, 8:24]).view("V16").ravel()
    _, codes = np.unique(atoms, return_inverse=True)
    physical = codes[b.index]
    masks, same = compositions(physical, valid, p.target)
    reached = same.any(1)
    require(np.array_equal(reached, p.masks["retained"]), "changed retained answers")
    compare = ~known["unknown"] & reached
    lexical = history.keys[selected]
    owner, slot = np.nonzero((same != labelled) & compare[:, None])
    witnesses = np.column_stack((p.target[owner], slot))
    drawings = b.whole[b.index[owner[:, None], witnesses]]
    disagreement = dict(
        archived=formula[owner[:, None], witnesses].tolist(),
        elemental=drawings[:, :, 8:24].tolist(),
        charge=(drawings[:, :, 6].astype(int) - 128).tolist(),
        wrong_first_changes={},
        within_rr_changes={},
    )
    summary, oracle, loss = {}, {}, {}
    for i, key in enumerate(tape.arms):
        rr, nll = within(tape.logits[i], p.target, lexical, same)
        actual = p.metrics.rank[:, i, 0]
        risk = p.metrics.risk[:, i]
        require(
            (rr >= actual).all() and np.allclose(nll.sum(1), risk[:, 0] - risk[:, 1], atol=1e-12, rtol=1e-10),
            "invalid loss decomposition",
        )
        wrong = reached & ~same[np.arange(len(selected)), p.metrics.first[:, i]]
        archived_rr, _ = within(tape.logits[i, owner], p.target[owner], lexical[owner], labelled[owner])
        leaders = p.metrics.first[owner, i]
        disagreement["wrong_first_changes"][key] = int(
            np.count_nonzero(same[owner, leaders] != labelled[owner, leaders])
        )
        disagreement["within_rr_changes"][key] = int(np.count_nonzero(archived_rr != rr[owner]))
        oracle[key] = rr
        loss[key] = rr - actual
        heavy = p.masks["heavy550_notwin"]
        summary[key] = dict(
            within_nll=nll[:, 0].mean(),
            formula_nll=nll[:, 1].mean(),
            wrong=int(wrong.sum()),
            heavy_wrong=int(wrong[heavy].sum()),
            heavy_oracle=rr[heavy].mean(),
        )
    cells = {k: p.masks[k] for k in ("v13_C1C2", "c3")}
    results = {}
    for key, values in (("within", oracle), ("penalty", loss)):
        stats = grade.live.judge.intervals(p.family, cells, values, PAIRS)
        results[key] = dict(
            scores=stats["scores"]["exact"],
            contrasts={
                k: [v["exact"]["delta"], *v["exact"]["simultaneous95"]] for k, v in stats["contrasts"].items()
            },
        )
    return dict(
        mixed=int(masks["mixed"].sum()),
        mixed_retained=int((masks["mixed"] & reached).sum()),
        charged=int(np.count_nonzero(b.whole[b.index[valid], 6] != 128)),
        known_mismatch=len(owner),
        disagreement=disagreement,
        known_owners=int(compare.sum()),
        summary=summary,
        **results,
    )


def historical(p, history, tape):
    selected = history.selected()
    formula = transfer_exchange.historical_formula(history, selected)
    masks, same = compositions(formula, selected >= 0, p.target)
    active = masks["mixed"] & same.any(1)
    out = {k: groups(p, use) for k, use in masks.items()}
    if active.any():
        row = np.flatnonzero(active)
        target = p.target[row]
        lexical = history.keys[selected[row]]
        summary = {}
        for i, arm in enumerate(tape.arms):
            oracle, _ = within(tape.logits[i, row], target, lexical, same[row])
            overall = p.metrics.rank[row, i, 0]
            wrong = ~same[row, p.metrics.first[row, i]]
            summary[arm] = [overall.mean(), oracle.mean(), int(wrong.sum())]
        out["reached_mixed"] = dict(n=len(row), scores=summary)
    return out


def chemistry(tape, baseline):
    """Separate owner-constant shifts from relative chemical score variation."""
    valid = np.isfinite(baseline)
    size = valid.sum(1)
    norms, offsets, centered = {}, {}, {}
    for key in trial.MODELS:
        energy = np.zeros(valid.shape, dtype=np.float64)
        np.subtract(tape.logits[tape.arms.index(key)], baseline, out=energy, where=valid, dtype=np.float64)
        offsets[key] = energy.sum(1) / size
        centered[key] = (energy - offsets[key][:, None])[valid]
        norms[key] = np.sqrt(np.mean(np.square(centered[key])))
    out = {}
    for a, b in (*PAIRS[:2], ("restricted", "repeat"), ("outside", "cross"), ("separated", "cross")):
        x, y = centered[a], centered[b]
        out[f"{a} - {b}"] = dict(
            shift_rms=np.sqrt(np.mean(np.square(offsets[a] - offsets[b]))),
            relative_rms=np.sqrt(np.mean(np.square(x - y))),
            cosine=np.mean(x * y) / (norms[a] * norms[b]),
        )
    return dict(rms=norms, contrasts=out)


def run(role, *, decompose=False):
    ref = grade.context.reference(role)
    doc, tape = audit.reopen(trial, role, PINS[role], ref)
    require(doc["primary"] == "cross - repeat", "wrong benchmark")
    p = grade.population(role, tape, ref)
    require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "changed exposed labels")
    history = grade.live.inputs.load(ref["menu"]) if role == "historical" else None
    if decompose:
        require(history is not None, "only historical menus permit formula variation")
        return decomposition(p, history, tape, ref)
    old_doc, old = audit.reopen(yield_reader_issue, role, yield_reissue.PINS[role], ref)
    require(old_doc["fit"] == trial.PARENT, "wrong reference fit")
    lexical = None if history is None else history.keys[history.selected()]
    replay = {
        key: yield_reissue.positions(
            old.logits[old.arms.index(key)], tape.logits[tape.arms.index(key)], p.target, lexical
        )
        for key in ("repeat", "repeat_joint")
    }
    del old
    base = grade.old.cleavage_base.load(role)
    require(base.menu == ref["menu"] and base.sha256 == ref["offsets"], "changed transfer baseline")
    diagnostic = supplied(p, ref) if history is None else historical(p, history, tape)
    return dict(replay=replay, chemistry=chemistry(tape, base.transfer), support=diagnostic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    parser.add_argument("--decompose", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role, decompose=args.decompose)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
