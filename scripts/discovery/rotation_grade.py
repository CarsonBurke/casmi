"""Grade rotating catalogue samples against the identical fixed-arm spectrum fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import catalogue_replay as catalogue
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

REFERENCE = "9405efa699d54fcb74957fc16f79668eea98468e4f4fed76fe0bdbee19a5f95f"
PARENTS = ("catalogue", "pair")
PARENT_JUDGE = "1a1561cdb39c50681a49ebbd096153133d8eaebc696a881db4a48b088e584fa5"


def comparisons(arms):
    """Each rotated fit gets exactly one control. Catalogue is always the first comparator."""
    names = tuple(a[4:] for a in arms if a.startswith("rot_"))
    fixed = ("catalogue", *(a for a in names if a != "catalogue"))
    paired = tuple(("rot_" + a, a) for a in names)
    require(
        1 <= len(names) <= 3
        and len(set(names)) == len(names)
        and set(names) <= set(lab.ARMS)
        and arms == (*fixed, *(a for a, _ in paired)),
        "unmatched rotation menu",
    )
    return fixed, paired


def contrast(arms, paired, family, values, *, bootstrap=True):
    """Pair every rotating treatment with its own fixed counterpart on the same clusters."""
    result = lab.judge.summarize(family, arms, paired, values, intervals=False)
    if bootstrap:
        array = np.stack(tuple(values.values()), axis=2).astype(float)
        delta = array[:, [arms.index(a) for a, _ in paired]] - array[:, [arms.index(b) for _, b in paired]]
        point, combined = lab.intervals(family, delta)
        for i, (a, b) in enumerate(paired):
            for j, key in enumerate(values):
                result["paired"][f"{a} - {b}"][key].update(
                    bootstrap95=point[i, j].tolist(), simultaneous95=combined[i, j].tolist()
                )
    return result["paired"]


def owner_comparisons(c, arms, paired, cells, counts, uniform, nearest, restricted):
    """Reuse the original strata and recompute paired intervals on matched differences."""
    credit, placebo = (lab.frozen.credit(*arr.reshape(-1, 2).T).reshape(*arr.shape[:2], 3) for arr in counts)
    width = np.diff(c.layout.scores)
    groups = c.bank.group
    subsets = {
        "all": width > 0,
        "covered": c.answers >= 0,
        "trial_population": np.bincount(groups)[groups] > 1,
        "close": c.edges.best >= lab.prior.THRESHOLDS[0],
        "very_close": c.edges.best >= lab.prior.THRESHOLDS[1],
        "under128": width < 128,
        "128_2047": (width >= 128) & (width < 2048),
        "2048_9999": (width >= 2048) & (width < 10000),
        "10000plus": width >= 10000,
    }
    for key, cell in cells.items():
        use = subsets[key]
        values = {k: credit[use, :, i] for i, k in enumerate(lab.judge.METRICS)}
        if key in ("close", "very_close"):
            details = lab.prior.near.parts(
                nearest[use], counts[0, use], restricted[use, int(key == "very_close")]
            )
            require(np.array_equal(details.pop("all"), values["rr25"]), "changed nearest ranks")
            values.update(details)
        if key == "trial_population":
            values.update(
                rotated=placebo[use, :, 0], uniform=uniform[use], excess=credit[use, :, 0] - uniform[use]
            )
        cell["matched"] = contrast(
            arms, paired, c.family[use], values, bootstrap=key in ("all", "close", "very_close")
        )


def pair_comparisons(arms, paired, cells, measurements, family, subsets):
    aa, ab, bb, ba = measurements.astype(np.float64, copy=False)
    u, v = aa - ab, bb - ba
    for key, cell in cells.items():
        use = subsets[key]
        x, y = u[use], v[use]
        comp = lab.exchange.component_labels(family[use])
        values = dict(
            assigned=lab.exchange.credit(x, y),
            both=((x > 0) & (y > 0)).astype(float),
            same=(x * y < 0).astype(float),
            directional=0.5 * ((x > 0).astype(float) + (y > 0)),
            positive_same=((x * y < 0) & (x + y > 0)).astype(float),
        )
        cell["matched"] = contrast(arms, paired, comp, values, bootstrap=cell["effective"] >= 20)


def check_matches(paired, cells):
    """Check matched identities and signs against the complete unpaired means."""
    for cell in cells.values():
        scores = cell["scores"]
        for a, b in paired:
            comparison = cell["matched"][f"{a} - {b}"]
            require(
                comparison.keys() == scores[a].keys() == scores[b].keys()
                and all(
                    abs(comparison[k]["delta"] - (scores[a][k] - scores[b][k])) < 1e-12 for k in comparison
                ),
                "matched delta drift",
            )


def verify_arrays(root, reference, fixed, order, counts):
    """The signed first issue determines all original representative and target orders."""
    require(tuple(reference["arms"]) == lab.ARMS, "unexpected parent arm order")
    take = [lab.ARMS.index(a) for a in fixed]
    n = len(fixed)
    for name, actual, axis in (("order", order, 0), ("counts", counts, 2)):
        path = root / f"{name}.i32"
        shape = list(actual.shape)
        shape[axis] = len(lab.ARMS)
        require(
            reference["payload_shapes"][name] == shape
            and path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == 4 * int(np.prod(shape))
            and lab.data.digest(path) == reference[name],
            "unexpected fixed grade payload",
        )
        archived = np.memmap(path, mode="r", dtype="<i4", shape=tuple(shape))
        require(
            np.array_equal(archived.take(take, axis=axis), actual.take(range(n), axis=axis)),
            "changed parent ranking or counts",
        )


def verify_cells(old, new, fixed):
    require(old.keys() == new.keys(), "different strata")
    for key, ref in old.items():
        row = new[key]
        for col in ("owners", "families", "matches", "pairs", "components", "effective"):
            require(ref.get(col) == row.get(col), "changed stratum size")
        for arm in fixed:
            a, b = ref["scores"][arm], row["scores"][arm]
            require(
                ref.get("ties", {}).get(arm) == row.get("ties", {}).get(arm)
                and a.keys() == b.keys()
                and all(abs(a[k] - b[k]) < 1e-12 for k in a),
                "different parent outcomes",
            )


def run(pin, fit, reference):
    from scripts.discovery import rotation_grade_issue as issuer
    from scripts.discovery import rotation_support, round_grade_issue

    require(lab.data.digest(lab.__file__) == PARENT_JUDGE, "changed reference judge")
    arms = tuple(issuer.arms())
    fixed, paired = comparisons(arms)
    require(
        reference == REFERENCE and fixed == PARENTS and tuple(b for _, b in paired) == PARENTS,
        "unexpected fixed grade or roster",
    )
    scores, binding = issuer.tape(pin, fit)
    root = round_grade_issue.ROOT / "grade"
    old = lab.prior.entry(root / "grade.json", reference)
    require(
        old["evaluator"] == PARENT_JUDGE
        and binding["round"] == old["issued"]
        and binding["round_fit"] == old["fit"]
        and binding["rotation"] == rotation_support.RECEIPT_SHA
        and binding["fit"] == fit
        and tuple(binding["arms"]) == arms
        and old["controls"] == lab.judge.CONTROL
        and old["baseline"] == lab.REFERENCE
        and old["exchange_reference"] == lab.EXCHANGE
        and old["catalogue"] == catalogue.RECEIPT_SHA
        and old["answers"] == catalogue.ANSWER_SHA
        and old["allow_promotion"] is False,
        "wrong parent grade or rotation receipt",
    )
    c = catalogue.prepare(lab.judge.CONTROL)
    slots, family, owners, subsets, ex_ref = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, measurements = lab.reduce_rows(c, arms, scores, slots)
    verify_arrays(root, old, fixed, order, counts)
    cells = lab.owner_cells(c, arms, counts, uniform, nearest, restricted)
    pairs = lab.reciprocal(arms, measurements, family, owners, subsets)
    ref = lab.prior.entry(lab.prior.ROOT / "grade" / "grade.json", lab.REFERENCE)
    lab.match_controls(cells, pairs, order[0], ref, ex_ref)
    verify_cells(old["cells"], cells, fixed)
    verify_cells(old["exchange"]["cells"], pairs, fixed)
    owner_comparisons(c, arms, paired, cells, counts, uniform, nearest, restricted)
    pair_comparisons(arms, paired, pairs, measurements, family, subsets)
    check_matches(paired, cells)
    check_matches(paired, pairs)
    issuer.open_bank()
    report = dict(
        fit=fit,
        issued=pin,
        parent_grade=reference,
        round_issue=old["issued"],
        round_fit=old["fit"],
        catalogue=c.bank.sha256,
        answers=catalogue.ANSWER_SHA,
        rotation=binding["rotation"],
        baseline=lab.REFERENCE,
        controls=lab.judge.CONTROL,
        exchange_reference=lab.EXCHANGE,
        arms=arms,
        matched=paired,
        bootstrap_draws=lab.judge.DRAWS,
        simultaneous="max absolute standardized deviation across matched changes or catalogue changes, per metric and subset",
        cells=cells,
        exchange=dict(cells=pairs),
        order=lab.data.sha(order),
        counts=lab.data.sha(counts),
        payload_shapes=dict(order=order.shape, counts=counts.shape),
        evaluator=lab.data.digest(__file__),
        allow_promotion=False,
        scope_note="Adaptively selected parent models on exposed TRAIN fold 0 with supplied formula.",
    )
    return order, counts, report


def main():
    from scripts.discovery import rotation_grade_issue as issuer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--reference", default=REFERENCE)
    args = parser.parse_args()
    root = issuer.ROOT / "grade"
    require(not root.exists() and not root.is_symlink(), "already judged")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        order, counts, report = run(args.pin, args.fit, args.reference)
    report.update(usage=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=root.parent, prefix=".grade-") as tmp:
        stage = Path(tmp)
        for name, value in (("order", order), ("counts", counts)):
            path = stage / f"{name}.i32"
            value.tofile(path)
            require(lab.data.digest(path) == report[name], "grade payload integrity")
        (stage / "grade.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(root)
    print("Grade", lab.data.digest(root / "grade.json"), report["usage"], report["scope"])
    print(report["cells"]["all"]["scores"])
    for name, metrics in report["cells"]["all"]["matched"].items():
        print(name, metrics["rr25"])


if __name__ == "__main__":
    main()
