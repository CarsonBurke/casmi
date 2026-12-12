"""Grade signed admissions and trace the remaining losses back through the physical choices."""

import argparse
import json
from itertools import combinations

import numpy as np

from casmi import usage
from scripts.discovery import observed_early_issue as sweep
from scripts.discovery import observed_early_rank as gate
from scripts.discovery import observed_early_release as orders
from scripts.discovery import observed_early_table as basis
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_transfer_grade as base
from scripts.discovery import observed_transfer_issue as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade, system_grade
from scripts.discovery.refit_model_data import require

PIN = "0254d786aecb18919ceb8fd8c9aa8f85c8866bd18d4592c20c13043b10164216"
REFERENCE = {
    "history": "4cbabcb36fd1cddf31dab3fca9860b065696913058cc1c672ad8f6d77f0a996a",
    "prospective": "89a5dd341cb02bd7bde6e7acebf81a9ea57c33541d70fc07d9cec0545c899266",
}
WIDTHS = (1, 25, 128, 256, 512, 1024, 4096, 16384, 65536)
PAIRS = tuple(combinations(reversed(gate.ARMS), 2))


def rank_of(x, positions):
    """Best physical occurrence with exact ties resolved by earlier source index."""
    require(
        positions.ndim == 1 and len(positions) and np.all((positions >= 0) & (positions < len(x))),
        "unknown physical answer",
    )
    best = x[positions].max()
    first = int(positions[x[positions] == best].min())
    return 1 + np.count_nonzero(x > best) + np.count_nonzero(x[:first] == best), first


def strength(native, graph, public, coeff, widths, offsets, targets, rival):
    """Linear-time audit of all gate positions and best attainable same-formula logit."""
    values = gate.prices(native, graph, public, coeff, widths, offsets)
    address = {k: rank_of(gate_price, targets) for k, (gate_price, _) in values.items()}
    result = {k: r for k, (r, _) in address.items()}
    full = values["full"][0]
    slot = np.r_[0, np.cumsum(widths)]
    r = address["full"][1]
    within = oracle = 0.0
    for target in targets:
        i = np.searchsorted(slot, target, side="right") - 1
        a, b = slot[i : i + 2]
        x = full[a:b]
        within = max(within, judge.reciprocal(x, target - a)[0])
        oracle = max(oracle, judge.reciprocal(full, a + x.argmax())[0])
    result.update(within=within, oracle=oracle, exact=judge.reciprocal(full, r)[0])
    if rival is not None:
        own, other = np.searchsorted(slot, [r, rival], side="right") - 1
        components = dict(
            formula=offsets[own] - offsets[other],
            native=coeff * (float(native[r]) - float(native[rival])),
            public_term=float(public[r]) - float(public[rival]),
            graph_term=float(graph[r]) - float(graph[rival]),
        )
        require(
            np.isclose(sum(components.values()), full[r] - full[rival], atol=2e-6, rtol=1e-6),
            "incomplete logit decomposition",
        )
        result.update(components)
    return result


def physical(bank, layout, z, x, labels, menu):
    attrs = {
        k: np.zeros(len(bank.ids), float)
        for k in (
            *gate.ARMS,
            "within",
            "oracle",
            "exact",
            "aliases",
            "rival",
            "formula",
            "graph_term",
            "public_term",
            "native",
        )
    }
    coeff = float(basis.load_weights()[0])
    routes = bank.search.routes
    public = x["public"][bank.sid]
    graph = x[bank.search.binding["role"]]
    late = menu["late"]
    for i, p in enumerate(labels.positions):
        if not len(p):
            continue
        a, b = layout.offsets[i : i + 2]
        sl = slice(*layout.route_off[i : i + 2])
        route = layout.routes[sl]
        widths = routes.visible[route]
        offsets = np.log(routes.probability[route]) - np.log(widths)
        compact = np.arange(a, b) + np.repeat(layout.starts[sl] - layout.slot[sl.start : sl.stop], widths)
        require(np.array_equal(labels.offered[i], bank.sid[compact[p - a]]), "different offered address")
        rivals = (late.sid[i] >= 0) & ~np.isin(late.positions[i], p)
        other = (
            late.positions[i, np.where(rivals, late.scores[i], -np.inf).argmax()] - a
            if rivals.any()
            else None
        )
        attrs["rival"][i] = other is not None
        attrs["aliases"][i] = len(p) > 1
        stats = strength(z[0, a:b], graph[a:b], public[compact], coeff, widths, offsets, p - a, other)
        for k, v in stats.items():
            attrs[k][i] = v
    return attrs


def summarize(arms, physical, mask):
    result = {}
    late = arms["late"]
    offered = (physical["full"] > 0) & mask
    for k, row in arms.items():
        gain = row["rr"] - late["rr"]
        added = mask & row["match"] & ~late["match"]
        dropped = mask & ~row["match"] & late["match"]
        both = mask & row["match"] & late["match"]
        report = {
            field: float(row[field][mask].mean())
            for field in ("rr", "first", "paid", "within", "oracle", "ordered")
        }
        report.update(
            retained=int(row["match"][mask].sum()),
            added=int(added.sum()),
            dropped=int(dropped.sum()),
            rescued=int((mask & (row["rank"] == 1) & (late["rank"] != 1)).sum()),
            spoiled=int((mask & (row["rank"] != 1) & (late["rank"] == 1)).sum()),
            win=float(gain[mask & (gain > 0)].sum() / mask.sum()),
            loss=float(-gain[mask & (gain < 0)].sum() / mask.sum()),
            entering=float(gain[added].sum() / mask.sum()),
            exiting=float(gain[dropped].sum() / mask.sum()),
            both=float(gain[both].sum() / mask.sum()),
            rank_support={str(w): int((offered & (physical[k] <= w)).sum()) for w in WIDTHS},
        )
        require(
            abs(report["entering"] + report["exiting"] + report["both"] - gain[mask].mean()) < 1e-12,
            "missing reciprocal rank contributions",
        )
        result[k] = report
    rival = mask & (physical["rival"] > 0)
    terms = (
        {k: float(physical[k][rival].mean()) for k in ("formula", "native", "public_term", "graph_term")}
        if rival.any()
        else {}
    )
    oracle = {k: float(physical[k][mask].mean()) for k in ("within", "oracle", "exact")}
    return dict(
        n=int(mask.sum()),
        offered=int(offered.sum()),
        aliases=int(physical["aliases"][mask].sum()),
        physical=oracle,
        scores=result,
        vs_late_rival=dict(n=int(rival.sum()), mean=terms),
    )


def infer(role, labels, arms):
    scores = {k: row["rr"] for k, row in arms.items()}
    if role == "history":
        masks = {k: labels.cells[k] for k in ("all", "v13_C1C2", "c3")}
        return system_grade.intervals(labels.family, masks, scores, PAIRS, draws=8192)
    require(role == "prospective", "no test labels")
    matrix = np.column_stack([scores[a] - scores[b] for a, b in PAIRS])
    ci, sim = round_grade.intervals(labels.family, matrix[:, :, None], draws=8192)
    report = {
        f"{a} - {b}": dict(
            exact=dict(
                delta=float(matrix[:, j].mean()), ci95=ci[j, 0].tolist(), simultaneous95=sim[j, 0].tolist()
            )
        )
        for j, (a, b) in enumerate(PAIRS)
    }
    points = {k: float(v.mean()) for k, v in scores.items()}
    return dict(
        draws=8192, n_families=len(np.unique(labels.family)), scores=dict(exact=points), contrasts=report
    )


def control(role, labels, menu, old, doc):
    path = prior.ROOT.parent / f"{role}_grade.json"
    require(data.digest(path) == REFERENCE[role], "changed old comparison")
    previous = json.loads(path.read_bytes())
    require(
        previous["scores"] == basis.TAPE
        and previous["script"] == data.digest(base.__file__)
        and previous["owners"] == doc["owners"]
        and previous["family"] == data.sha(labels.family),
        "different labels or preceding scores",
    )
    target = base.target_slots(menu, labels)
    ref = base.outcome(menu, target, old.cross[old.arms.index("joint")])
    expected = previous["details"]["all"]["scores"]["evidence.joint.cross"]
    require(
        all(abs(ref[k].mean() - expected[k]) < 1e-12 for k in ("rr", "first", "paid", "within", "oracle")),
        "failed to reproduce previous grade",
    )
    return ref


def run(role):
    require(role in REFERENCE, "no visible test labels")
    release, doc = orders.load(PIN)
    x = sweep.load(orders.SWEEP)
    old, _ = prior.load(basis.TAPE)
    bank, layout, z, menus = rank.open_all(role, *judge.closure()[role])
    m = release[role]
    authority = doc["reports"][role]
    require(
        data.sha(bank.ids) == authority["owners"]
        and all(
            np.array_equal(getattr(m["late"], k), getattr(menus["evidence"], k))
            for k in ("positions", "groups", "sid", "native")
        ),
        "changed owner or menu",
    )
    labels = judge.labels(bank, layout, menus)
    ref = control(role, labels, m["late"], old[role]["evidence"], authority)
    arms = {k: base.outcome(t, base.target_slots(t, labels), t.scores) for k, t in m.items()}
    delta = ref["rr"] - arms["late"]["rr"]
    audit = physical(bank, layout, z, x, labels, m)
    for k, row in arms.items():
        require(((audit[k] > 0) & (audit[k] <= rank.DEPTH) <= row["match"]).all(), "lost physical prefix")
    late, full = arms["late"]["match"], arms["full"]["match"]
    cells = dict(labels.cells)
    cells.update(
        pruned=cells["offered"] & ~late,
        admitted=full & ~late,
        lost=late & ~full,
        absent_both=cells["offered"] & ~late & ~full,
        common=late & full,
        spoiled=(arms["late"]["rank"] == 1) & (arms["full"]["rank"] != 1),
        rescued=(arms["late"]["rank"] != 1) & (arms["full"]["rank"] == 1),
    )
    return dict(
        role=role,
        orders=PIN,
        previous=REFERENCE[role],
        script=data.digest(__file__),
        family=data.sha(labels.family),
        owners=data.sha(bank.ids),
        old_credit_changes=int((delta != 0).sum()),
        old_minus_late=float(delta.mean()),
        details={k: summarize(arms, audit, mask) for k, mask in cells.items() if mask.any()},
        inference=infer(role, labels, arms),
        allow_promotion=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=tuple(REFERENCE))
    role = p.parse_args().role
    with usage.Scope() as scope:
        report = run(role)
    report.update(usage=usage.process(), scope=scope.report())
    path = basis.ROOT / f"{role}_grade.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(role, data.digest(path), report["usage"], report["scope"])
    print(report["inference"]["scores"]["exact"], report["inference"]["contrasts"]["full - late"]["exact"])
    print(report["details"]["all"])
