"""Judge the signed old and fresh writer distributions at measured exposure."""

import argparse

import numpy as np

from casmi import cache, usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_trace as trace
from casmi.structure.certify import atom_label
from casmi.structure.digests import DigestStore
from casmi.structure.pickled import ATOMIC_NUMBERS
from scripts.discovery import (
    adaptive_issue,
    join_decisions,
    join_fixed,
    rel_issue,
    rel_site_inputs,
    round_grade,
)
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_density as density
from scripts.discovery import rel_completion_grade as old
from scripts.discovery import rel_completion_issue as controller
from scripts.discovery import rel_completion_rewire as rw
from scripts.discovery import rel_completion_search as search
from scripts.discovery import rel_completion_search_issue as issue
from scripts.discovery import rel_completion_search_prices as prices
from scripts.discovery import unified_grade as grade
from scripts.discovery.frontier_real import require

ARMS = ("plain", "independent", "rewired")
PRIORS = join_decisions.PRIORS
POLICIES = (*join_decisions.POLICIES, *(f"{law}_{prior}" for law in ("max", "sum") for prior in PRIORS))
RELATED = ("tanimoto", "same_skeleton", "h_transfer", "raw_margin", "graph_routes", "max_path_probability")
EXPOSURE = (
    "max_all",
    "sum_all",
    "max_fresh",
    "sum_fresh",
    "raw_generated_share",
    "lawful_count",
    "fresh_count",
    "db_count",
)


def flags(menu, bank, sample, columns, identity):
    repeated = np.zeros(len(menu["exact"]), bool)
    for k, (a, b) in enumerate(zip(menu["off"][:-1], menu["off"][1:], strict=True)):
        if a == b:
            continue
        idx = sample[np.flatnonzero(menu["group"] == k)[0]]
        group = bank.group[idx]
        first = bank.rep_start[group]
        rows = np.arange(first, first + bank.off[group + 1] - bank.off[group])
        repeated[a:b] = grade.database.duplicates(menu["exact"][a:b], rows, identity, columns)
        if k % 16 == 15:
            cache.release_random()
    cache.release_random()
    return repeated[menu["slots"]]


def related(graph, exact, truth, other):
    atoms, ends, features = graph
    empty = np.zeros(len(atoms), np.int64)
    labels = atom_label(np.asarray(ATOMIC_NUMBERS)[atoms[:, 0]], atoms[:, 3], atoms[:, 2], empty, empty)
    same, transfer = trace.related(labels, ends.astype(np.int64), features[:, 0].astype(np.int64), exact)
    x, y = truth[:256], other[:256]
    tan = float(np.bitwise_count(x & y).sum()) / int(np.bitwise_count(x | y).sum())
    return tan, same, transfer


def decide(indexed, answer, raw, hits, duplicates, mass, geometry):
    active = ~duplicates
    coverage = mass[active, :2].sum(0)
    require(coverage[0] <= coverage[1] <= 1 + 1e-9, "invalid coverage")
    adjusted = density.correction(raw, geometry[:, :2], active)
    counts = []
    heads = []
    db_log, _ = join_decisions.normalize(indexed)
    truth = np.r_[np.arange(len(indexed)) == answer, hits[active]]
    for row in (raw, *adjusted.T):
        ranks, audit, evidence = join_decisions.decide(indexed, answer, row, hits, duplicates)
        novel_log, _ = join_decisions.normalize(row[active])
        for share in coverage:
            for p in PRIORS.values():
                logits = trace.allocate(db_log, novel_log, p, share)
                ranks.append(grade.rank(logits, truth))
        if not counts:
            raw_audit = audit
            exposure = (*mass[:, :2].sum(0), *coverage, evidence[-1])
        else:
            require(abs(evidence[-1] - exposure[-1]) < 1e-10, "raw mass shifted")
        counts.append(ranks)
        heads.append(np.where(active, row, -np.inf).argmax() if active.any() else -1)
    return counts, raw_audit, exposure, heads


def evaluate(menu, values, mass, geometry, stats, packed, context):
    bank, layout, answers, family, truth, columns, identity, db_geometry, leader = context
    owners = menu["owners"]
    idx = np.searchsorted(bank.owners, owners)
    n = len(idx)
    grade.check_menu(menu, bank.owners[idx], bank.formula[bank.group[idx]], values)
    fresh = n == search.N
    missing = answers[idx] < 0
    if fresh:
        require(not missing.any(), "expected all absences on earlier panel")
    else:
        require(np.array_equal(idx, grade.sample(bank.owners, answers < 0)), "incorrect receiver")
    tape = join_fixed.matching_tape(
        adaptive_issue, source.STRUCTURE, source.DATABASE, layout, idx, ("structure",)
    )["structure"]
    dbptr = np.r_[0, np.diff(layout.scores)[idx].cumsum()]
    duplicates = flags(menu, bank, idx, columns, identity)
    answer = np.where(missing, -1, answers[idx] - layout.starts[idx])
    target = truth.indices(owners)
    require((truth.fold[target] == 0).all(), "non-TRAIN target")
    counts = np.empty((n, len(ARMS), len(POLICIES), 2), np.int32)
    audit = np.empty((n, len(join_decisions.AUDIT)), np.int32)
    exposure = np.empty((n, len(EXPOSURE)), np.float64)
    diagnostics = np.full((n, len(ARMS), len(RELATED)), np.nan)
    physical = np.full((n, len(ARMS) + 1, len(rw.calc.COLUMNS)), np.nan)
    hits = np.zeros(len(values), bool)
    for i, q in enumerate(idx):
        sl = slice(*menu["ptr"][i : i + 2])
        slots = menu["slots"][sl]
        graph = grammar.graph_arrays(columns, truth.rows[target[i]])
        key = grade.certificates.key(graph)
        hits[sl] = grade.certificates.grade.locate(menu["exact"][slots], key)
        db = tape[dbptr[i] : dbptr[i + 1]]
        counts[i], audit[i], prob, heads = decide(
            db, answer[i], values[sl], hits[sl], duplicates[sl], mass[sl], geometry[slots]
        )
        exposure[i] = (*prob, stats[i, 1], len(slots) - audit[i, 1], len(db))
        if (counts[i, 0, 0] == 0).all() and heads[0] >= 0:
            sid = bank.rep_start[bank.group[q]] + answer[i]
            require(sid == leader[q], "different indexed head")
            physical[i, 0] = db_geometry[q]
            indexed_graph = grammar.graph_arrays(columns, sid)
            indexed_bits = bank.bits[answers[q]]
            for h, r in enumerate(heads):
                slot = slots[r]
                physical[i, h + 1] = geometry[slot]
                if r in heads[:h]:
                    diagnostics[i, h] = diagnostics[i, heads.index(r)]
                else:
                    info = related(indexed_graph, menu["exact"][slot], indexed_bits, packed[slot])
                    diagnostics[i, h] = (*info, values[sl][r] - db[answer[i]], mass[sl][r, 2], mass[sl][r, 0])
        if i % 32 == 31:
            cache.release_random()
    cache.release_random()
    if not fresh:
        control, logs, _ = old.prior_grade(owners, missing, family[idx])
        require(
            np.array_equal(control, counts[:, 0, : len(join_decisions.POLICIES)])
            and np.array_equal(logs, audit),
            "differs from 38424",
        )
    return dict(
        owners=owners,
        family=family[idx],
        missing=missing,
        counts=counts,
        audit=audit,
        exposure=exposure,
        diagnostics=diagnostics,
        physical=physical,
        formula_shared=np.isin(bank.group[idx], bank.group[answers < 0]),
        duplicate=duplicates,
        hit=hits,
    )


def opening(pin):
    fresh, values, meta = prices.load(pin)
    prior, original = source.issued("structure", search.caps.PRICES)
    packing = source.read_receipt(source.ROOT / "structure" / "menus.json", controller.STRUCTURE)
    earlier = np.memmap(
        checked(source.ROOT / "structure" / "bits.u8", packing["bits"]),
        mode="r",
        dtype="u1",
        shape=(len(prior["exact"]), issue.graphs.pack.bits.WIDTH),
    )
    novel = np.memmap(
        checked(issue.ROOT / "bits.u8", meta["packed"]),
        mode="r",
        dtype="u1",
        shape=(len(fresh["exact"]), issue.graphs.pack.bits.WIDTH),
    )
    physical = rw.load(issue.REWIRE)
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    answers, _, family = grade.catalogue.receiver(bank)
    leader = rel_issue.load_receiver()
    inputs = rel_site_inputs.load("receiver")
    require(
        np.array_equal(bank.owners, leader.owners) and inputs.menu == leader.sha256,
        "unaligned physical addresses",
    )
    db_physical = physical["indexed"][inputs.index[:, 0]]
    archive = DigestStore()
    archive.check()
    context = (
        bank,
        layout,
        answers,
        family,
        grade.panel_targets.load(),
        grammar.model.store_columns(),
        archive.identity,
        db_physical,
        leader.sid[:, 0],
    )
    n = search.ORIGINAL
    require(
        np.intersect1d(
            np.unique(bank.group[np.searchsorted(bank.owners, prior["owners"])]),
            np.unique(bank.group[np.searchsorted(bank.owners, fresh["owners"])]),
        ).size
        == 0,
        "formula leak",
    )
    a = evaluate(
        prior, original, fresh["oldmass"], physical["generated"], fresh["stats"][:n], earlier, context
    )
    b = evaluate(fresh, values, fresh["mass"], fresh["geometry"], fresh["stats"][n:], novel, context)
    return a, b


def displacement(rows):
    result = {}
    for h, name in enumerate(ARMS):
        info = rows["diagnostics"][:, h]
        active = np.isfinite(info[:, 0])
        lost = active & (rows["counts"][:, h, 2, 0] > 0)
        diagnostics = info[lost]
        a = rows["physical"][lost, 0]
        b = rows["physical"][lost, h + 1]
        common = a[:, 2] > 0
        result[name] = dict(
            correct_head=int((rows["counts"][:, h, 0] == 0).all(axis=1).sum()),
            active=int(active.sum()),
            lost=int(lost.sum()),
            same=int(diagnostics[:, 1].sum()),
            transfer=int(diagnostics[:, 2].sum()),
            either=int((diagnostics[:, 1:3] > 0).any(axis=1).sum()),
            tan50=int((diagnostics[:, 0] >= 0.5).sum()),
            tan80=int((diagnostics[:, 0] >= 0.8).sum()),
            multiple=int((diagnostics[:, 4] > 1).sum()),
            median=np.median(diagnostics, axis=0).tolist(),
            paired=int(common.sum()),
            lower=(b[common] < a[common]).sum(0).tolist(),
            indexed_median=np.median(a[common], axis=0).tolist(),
            generated_median=np.median(b[common], axis=0).tolist(),
            generated_negative=(b[:, :2] < 0).sum(0).tolist(),
            indexed_negative=(a[:, :2] < 0).sum(0).tolist(),
            all_median=np.median(b, axis=0).tolist(),
            retained_median=np.median(rows["physical"][active & ~lost, h + 1], axis=0).tolist(),
            raw_head_shifted=int(((rows["counts"][:, 0, 2, 0] == 0) & lost).sum()),
        )
    return result


def summaries(a, b):
    summary = dict(
        treatments=ARMS,
        policies=POLICIES,
        metrics=grade.METRICS,
        exposure=EXPOSURE,
        physical=rw.calc.COLUMNS,
        related=RELATED,
        priors=PRIORS,
        audit=join_decisions.AUDIT,
        draws=grade.DRAWS,
    )
    for name, rows in (("earlier", a), ("fresh", b)):
        credit = grade.credit(rows["counts"])
        missing = rows["missing"]
        masks = {"indexed": ~missing}
        if missing.any():
            masks.update(
                missing=missing,
                shared=~missing & rows["formula_shared"],
                unshared=~missing & ~rows["formula_shared"],
            )
        report = {}
        for label, select in masks.items():
            report[label] = dict(
                n=int(select.sum()),
                means=credit[select].mean(0).tolist(),
                totals=credit[select].sum(0).tolist(),
                median_exposure=np.median(rows["exposure"][select], axis=0).tolist(),
                mean_exposure=rows["exposure"][select].mean(axis=0).tolist(),
                gained=(credit[select, :, :, 0] > credit[select, 0, 0, 0][:, None, None]).sum(0).tolist(),
                lost=(credit[select, :, :, 0] < credit[select, 0, 0, 0][:, None, None]).sum(0).tolist(),
            )
        report["displacement"] = displacement(rows)
        rr = credit[..., 0]
        delta = (rr[:, :, 2:] - rr[:, 0:1, 0:1]).reshape(len(rows["family"]), -1)
        # Explicitly compare both physical counterfactuals on the same generated products.
        chem = rr[:, [1, 2, 2], 2] - rr[:, [0, 0, 1], 2]
        delta = np.column_stack((delta, chem))
        report["contrasts"] = [f"{h} {k} vs indexed" for h in ARMS for k in POLICIES[2:]] + [
            "independent raw vs plain",
            "rewired raw vs plain",
            "rewired raw vs independent",
        ]
        if missing.any():
            rates = np.array([0, 1, *PRIORS.values()])
            weights = np.stack((1 - rates, rates), axis=1)
            means = np.stack([delta[~missing].mean(0), delta[missing].mean(0)])
            rep = grade.resample(delta, missing, rows["family"])
            report["contrasts_rr"] = old.simultaneous(weights @ means, weights @ rep)
            report["rates"] = rates.tolist()
        else:
            _, bands = round_grade.intervals(rows["family"], delta[:, :, None], draws=grade.DRAWS)
            report["contrasts_rr"] = dict(point=delta.mean(0).tolist(), simultaneous95=bands[:, 0].tolist())
        summary[name] = report
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    pin = parser.parse_args().pin
    with usage.Scope() as scope:
        rows = opening(pin)
        summary = summaries(*rows)
        with (search.ROOT / "decisions.npz").open("xb") as f:
            np.savez_compressed(
                f,
                **{
                    f"{k}_{field}": values
                    for k, item in zip(("earlier", "fresh"), rows, strict=True)
                    for field, values in item.items()
                },
            )
        summary.update(
            code=grammar.digest(__file__),
            trace=grammar.digest(trace.__file__),
            pin=pin,
            decisions=grammar.digest(search.ROOT / "decisions.npz"),
            allow_promotion=False,
            oracle_inventory=True,
        )
    summary.update(usage=usage.process(), scope=scope.report())
    for role in ("earlier", "fresh"):
        print(role, np.array(summary[role]["indexed"]["means"])[..., 0])
        print(summary[role]["displacement"]["plain"])
    print("missing", np.array(summary["earlier"]["missing"]["means"])[..., 0])
    print(summary["usage"], summary["scope"])
    grammar.stamp(search.ROOT / "grade.json", summary)
