"""Attach raw outcomes to sealed writer prefixes. No path to competition labels."""

import json

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.digests import skeletons
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_transfer_grade as controls
from scripts.discovery import rel_completion_raw_emit as emission
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery import round_grade, system_grade
from scripts.discovery import unified_grade as metric
from scripts.discovery.frontier_real import require

OUTPUT = "4540e458c6428315d8af0b8cf64c9b185a742b8a91a9c11e880f48f771d60b63"
ORDERS = ("control", *emission.order.selection.BRANCHES)
REFERENCES = dict(
    history="4cbabcb36fd1cddf31dab3fca9860b065696913058cc1c672ad8f6d77f0a996a",
    prospective="89a5dd341cb02bd7bde6e7acebf81a9ea57c33541d70fc07d9cec0545c899266",
)


def target(role, start, rows):
    bank, layout, _, menus = emission.rank.open_all(role, *judge.closure()[role])
    m = menus["evidence"]
    stop = start + len(m.sid)
    require(np.array_equal(m.sid, rows["sid"][start:stop]), "different emitted catalogue")
    labels = judge.labels(bank, layout, menus)
    source = judge.history if role == "history" else judge.prospective
    _, _, names, smiles, known = source(bank.search)
    require(
        np.array_equal(labels.truth_key, judge.masked_policy.as_keys(names))
        and np.array_equal(labels.known, known),
        "identity address mismatch",
    )
    slot = controls.target_slots(m, labels)
    old = controls.outcome(m, slot, np.where(m.valid, rows["joint"][start:stop], 0.0))
    path = controls.issue.ROOT.parent / f"{role}_grade.json"
    reference = json.loads(checked(path, REFERENCES[role]).read_bytes())
    baseline = reference["details"]["all"]["scores"]["evidence.joint.cross"]
    require(
        reference["family"] == controls.data.sha(labels.family)
        and reference["scores"] == supply.JOINT
        and all(abs(old[k].mean() - baseline[k]) < 1e-12 for k in ("rr", "first", "paid")),
        "different 38753 control",
    )
    return (
        labels,
        skeletons(smiles, workers=grant(), extend=False),
        slot,
        np.stack([old[k] for k in ("rr", "first", "paid")], 1),
    )


def addresses(menu, doc, ptr, sk, truth, keys):
    """Sparse exact key queries use actual exported strings, never slot or proposal order."""
    require(len(truth) == len(keys) == len(ptr) - 1 and truth.all() and sk.all(), "unknown skeleton")
    observed = sk[menu["slots"]]
    candidates = np.flatnonzero(observed == np.repeat(truth, np.diff(ptr)))
    owner = np.searchsorted(ptr[1:], candidates, side="right")
    physical, ix = np.unique(menu["slots"][candidates], return_inverse=True)
    raw, offset = emission.ids.drawings(menu, doc)
    names = emission.emit.literals(raw, offset, physical, 1)
    words = chem.metric_keys([n or None for n in names], workers=grant())
    keep = words[ix] == keys[owner]
    hits = np.zeros(len(observed), bool)
    hits[candidates[keep]] = True
    return hits, dict(keys=len(words), empty=int((words == b"").sum()), matches=int(keep.sum()))


def evaluate(owner, old_target, menu, ptr, rows, emitted, hit):
    width = rows["sid"].shape[1]
    n = len(owner)
    count = len(ORDERS) - 1
    attempts = np.zeros((n, count, 2), np.int64)
    paid = np.zeros((n, count), bool)
    written = np.zeros((n, count, 2), np.int64)
    for i, k in enumerate(owner):
        sl = slice(*ptr[k : k + 2])
        for j in range(count):
            r = k * count + j
            pos = emitted["position"][slice(*emitted["off"][r : r + 2])]
            require(
                np.array_equal(pos, emission.law.prefix(rows["joint"][k], rows["scores"][j, sl])),
                "different sealed prefix",
            )
            old = pos[pos < width]
            fresh = sl.start + pos[pos >= width] - width
            physical = menu["slots"][fresh]
            saved = np.searchsorted(emitted["physical"], physical)
            require(
                np.array_equal(emitted["physical"][saved], physical)
                and (emitted["smiles"][saved] != b"").all(),
                "unemitted answer",
            )
            answer = np.r_[old == old_target[i], hit[fresh]]
            require(answer.sum() <= 1, "metric alias survived prefix cleaning")
            scores = np.r_[rows["joint"][k, old], rows["scores"][j, fresh]]
            attempts[i, j] = metric.rank(scores, answer)
            paid[i, j] = answer.any()
            written[i, j] = ((pos[:25] >= width).sum(), int(len(pos) > 0 and pos[0] >= width))
    return metric.credit(attempts), written, paid


def support(owner, known, menu, ptr, hits, rows):
    cells = {}
    match = (
        menu["group"]
        == np.pad(known, (owner[0], len(ptr) - 1 - owner[-1] - 1), constant_values=-1)[menu["owner"]]
    )
    owners = menu["owner"][match]
    cells["correct_route"] = np.isin(owner, owners)
    cells["donor_pairs"] = np.isin(owner, owners[menu["counts"][match] > 0])
    cells["edited_seed"] = np.isin(owner, owners[(menu["seed"][match] >= 0).any(1)])
    true = np.flatnonzero(hits)
    member = np.searchsorted(ptr[1:], true, side="right")
    for name, mask in dict(
        direct=menu["mass"][true, 2] > 0,
        edit=menu["mass"][true, 5] > 0,
        any_offer=np.ones(len(true), bool),
        duplicate=menu["duplicate"][true],
        fresh=~menu["duplicate"][true],
    ).items():
        cells[name] = np.isin(owner, member[mask])
    for j, k in enumerate(("direct_live", "expanded_live")):
        cells[k] = np.isin(owner, member[np.isfinite(rows["scores"][j * 4, true])])
    return cells


def cells(role, labels, old_target):
    section = dict(labels.cells)
    section["all"] = np.ones(len(old_target), bool)
    section["unindexed"] = ~labels.indexed
    section["absent"] = ~labels.visible
    section["visible"] = labels.visible
    section["lost_formula"] = labels.visible & ~section["offered"]
    section["pruned"] = section["offered"] & (old_target == 128)
    section["kept"] = old_target < 128
    for k, v in labels.cells.items():
        section["absent_" + k] = v & ~labels.visible
    return {k: v for k, v in section.items() if v.any()}


def summarize(role, labels, old_target, results, written, audit, volumes):
    subsets = cells(role, labels, old_target)
    rr = results[:, :, 0]
    delta = rr[:, 1:] - rr[:, :1]
    first = results[:, :, 1]
    summary = {}
    for k, v in subsets.items():
        d = delta[v]
        summary[k] = dict(
            n=int(v.sum()),
            audit={name: int(a[v].sum()) for name, a in audit.items()},
            means=results[v].mean(0).tolist(),
            mass=volumes[v].mean(0).tolist(),
            rr_delta=d.mean(0).tolist(),
            gross=np.maximum(0, d).mean(0).tolist(),
            loss=np.maximum(0, -d).mean(0).tolist(),
            wins=(d > 0).sum(0).tolist(),
            losses=(d < 0).sum(0).tolist(),
            lost_first=((first[v, 1:] < 1) & (first[v, :1] == 1)).sum(0).tolist(),
            rescued=((first[v, 1:] == 1) & (first[v, :1] < 1)).sum(0).tolist(),
            proposals=written[v].sum(0).tolist(),
        )
    if role == "history":
        masks = {k: subsets[k] for k in ("all", "outside")}
        confidence = {}
        for k, v in masks.items():
            axes = {q: subsets[q][v] for q in ("v13_C1C2", "c3")}
            s = {name: x[v] for name, x in zip(ORDERS, rr.T, strict=True)}
            confidence[k] = system_grade.intervals(
                labels.family[v], axes, s, [(x, "control") for x in ORDERS[1:]], draws=8192
            )
        primary = list(confidence["all"]["scores"]["exact"].values())
    else:
        confidence = {}
        for k in ("all", "tims", "train_and_v13_clear", "unindexed", "kept"):
            if k not in subsets:
                continue
            v = subsets[k]
            ci, band = round_grade.intervals(labels.family[v], delta[v, :, None], draws=8192)
            confidence[k] = dict(ci95=ci[:, 0].tolist(), simultaneous95=band[:, 0].tolist())
        primary = rr.mean(0).tolist()
    print(
        role,
        "RR",
        primary,
        "absent",
        summary["absent"]["audit"],
        "paid",
        results[subsets["absent"]].sum(0).tolist(),
        flush=True,
    )
    return dict(primary=primary, details=summary, confidence=confidence)


def run():
    rows, emitted = emission.load(OUTPUT)
    menu, _, doc, ptr = emission.order.prices.load(emission.order.COSTS)
    sk = emission.ids.load(emission.SKELETON)
    require(
        len(rows["sid"]) == len(ptr) - 1 and emitted["off"][-1] == len(emitted["position"]), "unclosed roster"
    )
    targets = {}
    start = 0
    for role in supply.ROLES:
        targets[role] = target(role, start, rows)
        start += doc["roles"][role]["n"]
    hits, checked_keys = addresses(
        menu,
        doc,
        ptr,
        sk,
        np.concatenate([v[1] for v in targets.values()]),
        np.concatenate([v[0].truth_key for v in targets.values()]),
    )
    output = {"hits": np.flatnonzero(hits)}
    report = {}
    start = 0
    for role, (labels, _, old_target, baseline) in targets.items():
        stop = start + len(old_target)
        owner = np.arange(start, stop)
        values, written, paid = evaluate(owner, old_target, menu, ptr, rows, emitted, hits)
        results = np.concatenate([baseline[:, None, :], values], 1)
        audit = support(owner, labels.known, menu, ptr, hits, rows)
        report[role] = summarize(
            role, labels, old_target, results, written, audit, rows["probabilities"][owner]
        )
        output.update(
            {
                f"{role}_{k}": v
                for k, v in dict(
                    owner=owner,
                    known=labels.known,
                    old_target=old_target,
                    results=results,
                    written=written,
                    paid=paid,
                    family=labels.family,
                    **audit,
                    **{"subset_" + k: v for k, v in cells(role, labels, old_target).items()},
                ).items()
            }
        )
        start = stop
    path = emission.ROOT / "grade.npz"
    with path.open("xb") as f:
        np.savez(f, **output)
    return dict(
        receipt=OUTPUT,
        code=grammar.digest(__file__),
        sha=grammar.digest(path),
        orders=list(ORDERS),
        reference=REFERENCES,
        results=report,
        keys=checked_keys,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc["keys"], doc["usage"], doc["scope"])
    grammar.stamp(emission.ROOT / "grade.json", doc)
