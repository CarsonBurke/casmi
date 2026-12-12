"""Independent two-population adjudication for sealed conditional correction tapes."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    rel_ions,
    rel_issue,
    rel_issue_grade,
    rel_issue_release,
    rel_live_swap_grade,
    rel_switch,
    rel_switch_grade,
    transfer_exchange,
    transfer_prior,
)
from scripts.discovery import rel_live_grade as live
from scripts.discovery import rel_reader_grade as reader
from scripts.discovery import transfer_grade_metrics as stats
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_transfer_grade_20261212")
CONTROL = stats.CONTROL
ROLES = ("historical", "receiver")


def prior_cells(tape, role, target, valid):
    """Measure sensitivity to public signals only after the decision tape has been frozen."""
    table = transfer_prior.load(role)
    p = table.values
    require(
        table.menu == tape.menu
        and p.shape[:2] == valid.shape
        and not p[~valid].any()
        and np.isfinite(p).all(),
        "changed public evidence or position mask",
    )
    row = np.arange(len(target))
    hit = target < valid.shape[1]
    col = np.where(hit, target, 0)
    at = p[row, col]
    changed = np.zeros(len(target), bool)
    for a in range(0, len(row), 1024):
        s = slice(a, a + 1024)
        other = np.take_along_axis(p[s], tape.reorder[s, :, None], axis=1)
        changed[s] = (valid[s] & (p[s] != other).any(2)).any(1)
    lit, syn = (at[:, table.names.index(k)] > 0 for k in ("pc_literature", "pc_synonyms"))
    curated = at[:, 6:].any(1)
    cells = dict(
        prior_changed=changed,
        prior_unchanged=~changed,
        target_prior_changed=hit & (p[row, tape.reorder[row, col]] != at).any(1),
        target_any_prior=hit & at.any(1),
        target_no_prior=hit & ~at.any(1),
        target_cited=hit & lit,
        target_uncited=hit & ~lit,
        target_synonym=hit & syn,
        target_no_synonym=hit & ~syn,
        target_curated=hit & curated,
        target_uncurated=hit & ~curated,
    )
    if "swap_prior" in tape.arms:
        a, b = tape.arms.index("joint"), tape.arms.index("swap_prior")
        require(
            np.array_equal(tape.logits[a, ~changed], tape.logits[b, ~changed])
            and np.array_equal(tape.miss[a, ~changed], tape.miss[b, ~changed]),
            "swapping identical public vectors changed a prediction",
        )
    return cells, table.sha256, p.any(2)


def public_support(active, valid, generated, target, masked, m):
    """Separate extraction failures or censoring, generation source and actual application."""
    k = valid.shape[1]
    keys = valid & (np.arange(k) == target[:, None])
    leaders = np.arange(k) == m.first[:, :, None]
    require(not active[~valid].any(), "public evidence on padding")
    result = {}
    for label, subset in (("members", ~masked), ("c3", masked)):
        for origin, source in (("generated", generated), ("catalogue", ~generated)):
            pos = subset[:, None] & valid & source
            t = pos & keys
            result[f"{label}/{origin}"] = dict(
                positions=int(pos.sum()),
                positions_with_prior=int((pos & active).sum()),
                truths=int(t.sum()),
                truths_with_prior=int((t & active).sum()),
                first={
                    name: dict(
                        owners=int((lead & pos).sum()),
                        with_prior=int((lead & pos & active).sum()),
                        correct=int((lead & t).sum()),
                    )
                    for name, lead in zip(m.names, leaders.swapaxes(0, 1), strict=True)
                },
            )
    require(
        sum(x["positions"] for x in result.values()) == valid.sum()
        and sum(x["truths"] for x in result.values()) == (target < k).sum(),
        "incomplete source accounting",
    )
    return result


def changes(m, masks):
    """Count changes in issued winners. These are descriptive, independent of answer presence."""
    out = {}
    if "joint" not in m.names:
        return out
    i = m.names.index("joint")
    for name in ("swap_prior", "swap_ions"):
        if name in m.names:
            j = m.names.index(name)
            out[name] = {k: int(((m.first[:, i] != m.first[:, j]) & mask).sum()) for k, mask in masks.items()}
    return out


def peer_direction(tape, menu, target, peer_key):
    """Cancel candidate-only log odds by pricing both isomers under each observation."""
    n, k = menu.shape
    other = (menu == peer_key[:, None]) & (peer_key[:, None] >= 0)
    require((other.sum(1) <= 1).all(), "duplicate donor in physical menu")
    position = other.argmax(1)
    keep = other.any(1) & (target < k) & (position != target)
    use = np.flatnonzero(keep)
    z = tape.logits

    def odds(name):
        x = z[tape.arms.index(name)]
        return x[use, target[use]].astype(float) - x[use, position[use]]

    delta = odds("joint") - odds("swap_ions")
    require(np.isfinite(delta).all(), "invalid pair price")
    values = np.zeros((n, 1, 2))
    values[keep, 0, 0] = delta
    values[keep, 0, 1] = (delta > 0) + 0.5 * (delta == 0)
    return keep, values


def assignment_effect(tape, menu, labels, pairing):

    bank = menu.bits.bank
    sid = reader.rel_bank.sids(bank, reader.catalogue_replay.answers(bank))
    keep, values = peer_direction(tape, menu.sid, labels.target, sid[pairing.source])
    result = {}
    for name, use in (("both_keys", keep), ("matched", keep & pairing.matched)):
        if use.any():
            result[name] = rel_switch_grade.summarize(
                labels.family, pairing.source, use, values, ("joint_minus_swap",), ("log_odds", "positive")
            )
    return result


def report(tape, family, target, m, masks, role, weight, valid, *, draws, generated=None):
    prior, digest, active = prior_cells(tape, role, target, valid)
    cells = {k: v for k, v in {**masks, **prior}.items() if v.any()}
    require(
        all(v.dtype == bool and v.shape == family.shape for v in cells.values())
        and cells["all"].all()
        and np.array_equal(cells["outside"], m.outside),
        "incorrect population",
    )
    # Keep the fixed-family comparison for continuity; also link ion donors and recipients.
    linked = rel_live_swap_grade.linked(family, tape.peer)
    compared = ("all", "peer_changed", "matched", "adduct_matched", "c3", "v13_C1C2")
    paired = ("all", "matched", "c3", "v13_C1C2", "catalogue_truth", "generated_truth", "target_no_prior")
    return dict(
        prior=digest,
        public_support=(
            public_support(active, valid, generated, target, cells["c3"], m)
            if generated is not None
            else None
        ),
        arms=m.names,
        draws=draws,
        ties=m.tied,
        positions=int(valid.sum()),
        turnover=stats.turnover(m, weight),
        changed_first=changes(m, cells),
        cells={k: stats.summarize(m, family, mask, draws=draws) for k, mask in cells.items()},
        linked={k: stats.summarize(m, linked, cells[k], draws=draws) for k in compared if k in cells},
        rivals={
            k: stats.comparisons(m.names, family, cells[k], m.count, m.comparisons, draws=draws)
            for k in paired
            if k in cells
        },
        calibration={
            k: {
                name: reader.calibration(prob[mask], m.outside[mask])
                for name, prob in zip(tape.arms, m.probability.T, strict=True)
            }
            for k, mask in cells.items()
            if k in ("all", "absent", "pruned", "c3", "v13_C1C2", "outside", "retained")
        },
        masks={k: data.sha(v) for k, v in cells.items()},
        peer=data.sha(tape.peer),
        reorder=data.sha(tape.reorder),
        family=data.sha(family),
        target=data.sha(target),
    )


def receiver(tape, pin):
    menu = rel_issue.load_receiver()
    valid = menu.valid
    stats.verify_tape(tape, pin, menu.sha256, valid)
    pairing = rel_switch.pairing(menu)
    changed = stats.verify_swaps(tape, valid, pairing.source, transfer_exchange.provenance(valid))
    require(
        np.array_equal(menu.bits.bank.group, menu.bits.bank.group[tape.peer])
        and changed["swap_ions"].sum() == 12750
        and pairing.matched.sum() == 4367,
        "changed acquisition mapping",
    )
    labels = rel_issue_grade.attach(menu)
    native = np.where(valid, menu.scores, -np.inf)
    m = stats.evaluate(tape, labels.target, native)
    reader.verify_reference(menu, labels, m.rank[:, -1])
    fit = rel_issue.load_fit()
    cells = reader.strata(menu, labels, fit)
    require(
        cells["all"].sum() == 18038
        and cells["outside"].sum() == 1188
        and cells["absent"].sum() == 446
        and cells["pruned"].sum() == 742,
        "changed receiver coverage",
    )
    cells.update(
        peer_changed=changed["swap_ions"],
        matched=pairing.matched,
        adduct_matched=pairing.adduct,
        unmatched=changed["swap_ions"] & ~pairing.matched,
    )
    result = report(
        tape,
        labels.family,
        labels.target,
        m,
        cells,
        "receiver",
        np.full(len(valid), 1 / len(valid)),
        valid,
        draws=reader.DRAWS,
    )
    result.update(
        control=reader.read_depth.GRADE,
        labels=labels.sha256,
        fitting_menu=fit.sha256,
        primary="cells.all",
        decision="Supplied composition, all owners, expected tie credit through rank 25.",
    )
    if "swap_ions" in tape.arms:
        result["donor_assignment"] = assignment_effect(tape, menu, labels, pairing)
    return result


def historical_labels(history, selected):
    """Run only after the score order and physical identifiers are fixed."""
    root = live.inputs.source.base.DATA
    panel, masks = live.roster(root)
    exact = masks["v13_C1C2"] | masks["c3"]
    frame, qids = live.domains._design(root, panel, masks)
    family = frame[qids]["family"].to_numpy()
    pop = live.population(root).sort("uid")
    truth = pop["truth_key"].to_numpy()
    cells = {k: v[exact] for k, v in masks.items()}
    ids, owner, tab = live.inputs.source.offers()
    require(
        ids.equals(pop["uid"])
        and np.array_equal(panel["uid"].to_numpy()[exact], ids.to_numpy())
        and np.array_equal(cells["c3"], pop["masked_c3"].to_numpy())
        and np.array_equal(owner, history.owner)
        and np.array_equal(history.keys, tab["mk"].to_numpy()),
        "changed historical roster or physical order",
    )
    hits = (selected >= 0) & (history.keys[selected] == truth[:, None])
    require(hits.sum() == 792 and hits.sum(1).max() == 1, "changed retained answers")
    target = np.where(hits.any(1), hits.argmax(1), selected.shape[1])
    prior = live.slate_prior.load(live.judge.PRIOR)
    require(np.array_equal(prior["owner"], owner), "changed candidate origin")
    generated = prior["generated"][selected]
    seen = hits.any(1)
    writer = (generated & hits).any(1)
    exact = (history.sites[:, :, 2] & 192) == 0
    limited = np.bincount(owner[~exact.all(1)], minlength=len(pop)) > 0
    multi = history.values[:, 0, 9] > 1
    cells.update(
        **live.previous.nearest(owner, history.keys, truth),
        all=np.ones(len(pop), bool),
        single_scan=~multi,
        multiple_scan=multi,
        outside=~seen,
        retained=seen,
        native_first=target == 0,
        native_2_to25=(target > 0) & (target < live.judge.DEPTH),
        native_26_plus=(target >= live.judge.DEPTH) & seen,
        generated_truth=writer,
        catalogue_truth=seen & ~writer,
        c3_generated=cells["c3"] & writer,
        c3_outside=cells["c3"] & ~seen,
        contracted_menu=limited,
        exact_menu=~limited,
        no_known_contact_family=live.previous.origin.untouched(pop, family),
    )
    return truth, target, family, cells, generated


def historical(tape, pin):
    history = live.inputs.load(transfer_exchange.HISTORY)
    selected = history.selected()
    valid = selected >= 0
    stats.verify_tape(tape, pin, transfer_exchange.HISTORY, valid)
    formula = transfer_exchange.historical_formula(history, selected)
    peer, _, _ = transfer_exchange.rel_live_swap.assignment(history)
    moved = stats.verify_swaps(tape, valid, peer, transfer_exchange.provenance(valid, formula))
    require(
        moved["swap_ions"].sum() == 646
        and np.array_equal(formula[valid], np.take_along_axis(formula, tape.reorder, axis=1)[valid]),
        "wrong historical intervention",
    )
    physical, _ = live.issue.restore(tape.logits, tape.miss, valid, selected[valid])
    names = (*tape.arms, CONTROL)
    scores = dict(zip(tape.arms, physical, strict=True))
    scores[CONTROL] = history.prices
    start = np.flatnonzero(np.r_[True, np.diff(history.owner) != 0])
    order = {k: live.judge.order(start, history.keys, v) for k, v in scores.items()}
    truth, target, family, cells, generated = historical_labels(history, selected)
    code, adduct = rel_switch.acquisition(history)
    cells.update(
        peer_changed=moved["swap_ions"],
        matched=moved["swap_ions"] & (code == code[peer]),
        adduct_matched=moved["swap_ions"] & (adduct == adduct[peer]),
    )
    native = np.where(valid, history.prices[selected], -np.inf)
    rr = {k: live.judge.paid(x, truth) for k, x in order.items()}
    leader = np.stack([(history.keys[selected] == p[:, :1]).argmax(1) for p in order.values()])
    m = stats.evaluate(tape, target, native, lexical=np.stack(list(rr.values())), order=leader)
    require(np.array_equal(m.rank[:, -1, 1].astype(bool), target == 0), "wrong native control")
    _, explicit, learned = live.inputs.components()
    fail, errors = live.errors(
        history.owner, history.keys == truth[history.owner], (learned, explicit), scores, rr
    )
    cells["both_coordinates_lost"] = fail
    c3 = cells["c3"]
    weight = 0.85 * (~c3) / (~c3).sum() + 0.15 * c3 / c3.sum()
    result = report(
        tape,
        family,
        target,
        m,
        cells,
        "historical",
        weight,
        valid,
        draws=live.judge.DRAWS,
        generated=generated,
    )
    pairs = list(combinations(names, 2))
    for name in ("all", "no_known_contact_family"):
        result["full" if name == "all" else name] = live.report(family, cells, rr, pairs, cells[name])
    live.verify(result)
    result["linked_mixed"] = live.report(
        rel_live_swap_grade.linked(family, peer), cells, rr, pairs, cells["all"]
    )
    same = (
        valid
        & (formula != "")
        & (formula == formula[np.arange(len(target)), np.minimum(target, len(valid[0]) - 1), None])
    )
    for name, mask in (
        ("same_formula", same),
        ("generated_vs_catalogue", same & ~generated & cells["generated_truth"][:, None]),
        ("catalogue_vs_generated", same & generated & cells["catalogue_truth"][:, None]),
    ):
        comparisons = [stats.rivals(z, target, mask) for z in (*tape.logits, native)]
        result["rivals"][name] = stats.comparisons(
            names,
            family,
            cells["all"],
            comparisons[0][1],
            np.stack([x for x, _ in comparisons], 1),
            draws=live.judge.DRAWS,
        )
    result.update(
        control=live.partition.PIN,
        blockers=errors,
        primary="full.scores.exact",
        decision="Historical, .85 members and .15 masked, lexical key tie resolution through rank 25.",
    )
    return result


def run(role, pin, fit):
    from scripts.discovery import transfer_issue

    require(role in ROLES, "unknown scoring role")
    tape = transfer_issue.load(pin, fit, role)
    result = historical(tape, pin) if role == "historical" else receiver(tape, pin)
    result.update(
        schema="casmi.discovery.transfer-grade.v1",
        role=role,
        issue=pin,
        fit=fit,
        menu=tape.menu,
        evaluator=data.digest(__file__),
        sources={
            mod.__name__: data.digest(mod.__file__)
            for mod in (
                transfer_issue,
                transfer_exchange,
                transfer_prior,
                stats,
                reader,
                reader.round_grade,
                reader.metric,
                rel_issue,
                rel_issue_release,
                rel_issue_grade,
                rel_ions,
                rel_switch,
                rel_switch_grade,
                live,
                live.judge,
                live.inputs,
                live.domains,
                live.previous,
                live.previous.origin,
                live.partition,
                live.issue,
                live.slate_prior,
                transfer_exchange.rel_live_swap,
                rel_live_swap_grade,
            )
        },
        simultaneous="Every issued arm pair including Structure per endpoint and cell. Only primary RR for decisions.",
        allow_promotion=False,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    target = ROOT / args.role
    require(not target.exists() and not target.is_symlink(), "existing transfer grade")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role, args.issue, args.fit)
    result.update(usage=usage.process(), scope=scope.report())
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / "grade"
        stage.mkdir()
        (stage / "grade.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        stage.rename(target)
    print(data.digest(target / "grade.json"), result["usage"], result["scope"])
    if args.role == "historical":
        print(result["full"]["scores"]["exact"])
        print({k: v["exact"] for k, v in result["full"]["contrasts"].items() if k.endswith(" - structure")})
    else:
        print({k: v["rr25"] for k, v in result["cells"]["all"]["scores"].items()})
        print(
            {k: v["rr25"] for k, v in result["cells"]["all"]["matched"].items() if k.endswith(" - structure")}
        )


if __name__ == "__main__":
    main()
