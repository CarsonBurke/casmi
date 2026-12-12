"""Compare two training gradients to three signed controls on the exposed catalogue."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    catalogue_replay,
    challenge_grade,
    crossfit_mass_bank,
    panel_nested,
    rel_bank,
    rotation_grade,
    verify_pair_decisions,
)
from scripts.discovery import crossfit_mass_grade as previous
from scripts.discovery import crossfit_mass_pressure as pressure
from scripts.discovery import rival_gradient_issue as issue
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import digest, require

REFERENCE = "4ea6ed2427c8ec10537b4f00a8f774d12e52d9571320cee40b00fcddab2d5ea0"
CONTROLS = ("structure", "uniform", "leaders")
ARMS = (*CONTROLS, *issue.NAMES)
SLOTS = (challenge_grade.CONTROL, *ARMS[1:])
PAIRS = tuple((a, b) for i, a in enumerate(ARMS) for b in ARMS[:i])
PRESSURE_PAIRS = tuple((a, b) for a in issue.NAMES for b in ("uniform", "leaders"))


@dataclass(frozen=True, slots=True)
class Rows:
    """A logical stack over the three sources with no stacked price tensor."""

    sources: tuple[tuple[np.memmap, int], ...]

    @property
    def shape(self):
        return (len(self.sources), self.sources[0][0].shape[1])

    def __iter__(self):
        for tape, i in self.sources:
            try:
                yield tape[i]
            finally:
                issue.kernel.stream.release_pages(tape)


def check_issuance(old, current):
    require(
        current["fit"] != old["fit"] == current["control_fit"] == issue.FIT
        and current["control_tape"] == issue.TAPE
        and current["control_contract"] == old["contract"]
        and current["control_issuer"] == old["issuer"]
        and tuple(current["arms"]) == issue.NAMES
        and current["projections"] == dict.fromkeys(issue.NAMES, "original")
        and current["latent"] == dict.fromkeys(issue.NAMES, 1024)
        and current["shape"] == [2, 88_171_434]
        and current["allow_evaluation"] is current["allow_promotion"] is False
        and all(
            current[k] == old[k]
            for k in (*issue.control.AXES, "observations", "bank", "inherited", "readers")
        ),
        "changed controls, observations or candidate prices",
    )


def release(pin, fit):
    require(
        digest(previous.__file__) == "8b89348ee672cae5582d1e9c16f2557f0273756dc442f8248a5cb5d85f437651"
        and digest(pressure.__file__) == "0c6453e8f8debfaf5d28a21b8a5225f3da2218c63dd173da477389996c77c24b",
        "changed grading protocol",
    )
    current, proof = issue.tape(pin, fit)
    prior, old, _ = previous.release(issue.TAPE, issue.FIT)
    check_issuance(old, proof)
    ref = issue.read_receipt(issue.control.ROOT / "grade/grade.json", REFERENCE)
    require(
        ref["issued"] == issue.TAPE
        and ref["fit"] == issue.FIT
        and ref["binding"] == old
        and tuple(ref["arms"][:3]) == CONTROLS
        and ref["evaluator"] == digest(previous.__file__)
        and ref["answers"] == catalogue_replay.ANSWER_SHA
        and ref["verifier"] == digest(verify_pair_decisions.__file__)
        and ref["allow_promotion"] is False
        and len(prior.indices) == 1
        and tuple(old["arms"][:2]) == CONTROLS[1:],
        "wrong control grade",
    )
    rows = Rows(
        (
            (prior.control, prior.indices[0]),
            (prior.current, 0),
            (prior.current, 1),
            (current, 0),
            (current, 1),
        )
    )
    return rows, proof, ref


def verify_controls(root, ref, order, counts):
    for name, payload, axis in (("order", order, 0), ("counts", counts, 2)):
        path = root / f"{name}.i32"
        require(
            ref["payload_shapes"][name] == list(payload.shape)
            and payload.dtype == np.int32
            and path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == payload.nbytes
            and digest(path) == ref[name],
            "wrong compact control",
        )
        stored = np.memmap(path, mode="r", dtype="<i4", shape=payload.shape)
        sl = [slice(None)] * payload.ndim
        sl[axis] = slice(len(CONTROLS))
        require(np.array_equal(stored[tuple(sl)], payload[tuple(sl)]), "changed control order or count")


def named(cells, archive):
    for row in cells.values():
        for key in ("scores", "ties"):
            if key in row:
                require(tuple(row[key]) == SLOTS, "different arm labels")
                row[key] = dict(zip(ARMS, row[key].values(), strict=True))
        matches = row["matched"]
        require(
            tuple(matches) == tuple(f"{k} - {SLOTS[0]}" for k in ARMS[1:]), "changed diagnostic contrasts"
        )
        row["matched"] = {f"{k} - structure": matches[f"{k} - {SLOTS[0]}"] for k in ARMS[1:]}
    rotation_grade.verify_cells(archive, cells, CONTROLS)
    rotation_grade.check_matches(tuple((k, ARMS[0]) for k in ARMS[1:]), cells)
    return cells


def compare(family, values, metrics, pairs=PAIRS, *, draws=lab.judge.DRAWS):
    require(
        values.shape == (len(family), len(ARMS), len(metrics)) and np.isfinite(values).all(),
        "invalid comparisons",
    )
    a, b = zip(*((ARMS.index(x), ARMS.index(y)) for x, y in pairs), strict=True)
    differences = values[:, a] - values[:, b]
    _, joint = lab.intervals(family, differences, draws=draws)
    changes = differences.mean(0)
    return {
        metric: {
            f"{x} - {y}": dict(delta=float(changes[i, j]), simultaneous95=joint[i, j].tolist())
            for i, (x, y) in enumerate(pairs)
        }
        for j, metric in enumerate(metrics)
    }


def populations(c, pin):
    native, _ = rel_bank.open_bank()
    bank = crossfit_mass_bank.read(pin)
    category = pressure.partition(native, rel_bank.answers(native), bank, c.bank)
    owners = np.flatnonzero(c.answers >= 0)
    exposure = category[c.answers[owners]]
    slot = previous.compact(native, rel_bank.sids(c.bank, c.answers[owners]))
    uniform, head, prefix = previous.proposal_contacts(bank, slot)
    require(
        np.array_equal(np.bincount(exposure, minlength=5), [9695, 3460, 2591, 1846, 0])
        and np.array_equal(exposure == 3, head)
        and np.array_equal(exposure >= 2, prefix)
        and np.array_equal(exposure == 1, uniform & ~prefix)
        and (head & ~uniform).sum() == 1163,
        "changed exposed candidates",
    )
    masks = dict(
        indexed=np.ones(len(owners), bool),
        head=head,
        extra=head & ~uniform,
        other=~head,
        wide=np.diff(c.layout.scores)[owners] >= 10000,
    )
    return category, owners, masks, native


def support_masks(receiver, fitted, scans, extra):
    """A lone FIT owner cannot receive a nonzero centered adjustment within its inventory."""
    roles = challenge_grade.training_slices(
        receiver.formula[receiver.group], fitted.formula, np.bincount(fitted.group), scans
    )
    require(
        extra.shape == receiver.group.shape and not (extra & roles["unseen"]).any(),
        "impossible head contact in unseen composition",
    )
    return dict(
        unseen=roles["unseen"],
        one=roles["one_fit"],
        multiple=roles["multiple_fit"],
        one_extra=extra & roles["one_fit"],
        multiple_extra=extra & roles["multiple_fit"],
    )


def training_support(c, native, extra, credit):
    plan = panel_nested.Plan()
    owners, scans = np.unique(plan.rows(0)[:, 1], return_counts=True)
    require(
        plan.sha256 == lab.data.PLAN and np.array_equal(owners, c.bank.owners) and scans.sum() == 106004,
        "changed TRAIN observations",
    )
    masks = support_masks(c.bank, native, scans, extra)
    require(masks["unseen"].sum() == 2931, "changed FIT composition membership")
    return {
        k: dict(
            owners=int(mask.sum()),
            families=len(np.unique(c.family[mask])),
            means=dict(zip(ARMS, credit[mask, :, 0].mean(0).tolist(), strict=True)),
            rr25=compare(c.family[mask], credit[mask, :, :1], ("rr25",))["rr25"],
        )
        for k, mask in masks.items()
    }


def summaries(values):
    return {
        arm: dict(zip(pressure.METRICS, row.tolist(), strict=True))
        for arm, row in zip(ARMS, values.mean(0), strict=True)
    }


def partition(c, rows, credit, pin):
    category, owners, masks, native = populations(c, pin)
    extra = np.zeros(len(c.answers), bool)
    extra[owners] = masks["extra"]
    support = training_support(c, native, extra, credit)
    values = np.empty((len(owners), len(ARMS), len(pressure.METRICS)))
    for k, row in enumerate(rows):
        for j, i in enumerate(owners):
            lo, hi = c.layout.scores[i : i + 2]
            a, b = c.layout.starts[i], c.layout.ends[i]
            values[j, k] = pressure.row(row[lo:hi], c.answers[i] - a, category[a:b])
    require(
        np.isfinite(values).all()
        and (values[:, :, :3] >= -1e-9).all()
        and np.allclose(values[:, :, 0], values[:, :, 1] + values[:, :, 2], atol=1e-12, rtol=0)
        and np.allclose(values[:, :, 4:].sum(2), 1.0, atol=1e-12, rtol=0)
        and np.allclose(
            values.mean(0)[:3, 0],
            [2.3376108554145674, 2.3463374097025342, 2.4230351786672264],
            atol=1e-10,
            rtol=0,
        ),
        "invalid exposure partition or changed conditional losses",
    )
    result = {}
    for k, mask in masks.items():
        use = owners[mask]
        family = c.family[use]
        data = values[mask]
        rr = credit[use, :, :1]
        result[k] = dict(
            owners=len(use),
            families=len(np.unique(family)),
            loss=summaries(data),
            means=dict(zip(ARMS, rr[:, :, 0].mean(0).tolist(), strict=True)),
            rr25=compare(family, rr, ("rr25",))["rr25"],
            effects=compare(family, data, pressure.METRICS, PRESSURE_PAIRS),
        )
    return result, support


def run(pin, fit):
    rows, proof, ref = release(pin, fit)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    require(len(c.answers) == 18038 and (c.answers < 0).sum() == 446, "wrong roster")
    slots, family, owners, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, pairs = lab.reduce_rows(c, ARMS, rows, slots)
    verify_controls(issue.control.ROOT / "grade", ref, order, counts)
    cells, credit = challenge_grade.owner_grade(c, SLOTS, counts, uniform, nearest, restricted)
    exchange, stages = challenge_grade.pair_grade(SLOTS, pairs, family, owners, subsets, credit)
    loss, support = partition(c, rows, credit, proof["bank"])
    report = dict(
        issued=pin,
        fit=fit,
        binding=proof,
        reference=REFERENCE,
        arms=ARMS,
        answers=catalogue_replay.ANSWER_SHA,
        bootstrap=lab.judge.DRAWS,
        effects=compare(c.family, credit, lab.judge.METRICS),
        cells=named(cells, ref["cells"]),
        pressure=loss,
        support=support,
        exchange=dict(
            cells=named(exchange, ref["exchange"]["cells"]),
            stages=named(stages, ref["exchange"]["stages"]),
        ),
        transitions=challenge_grade.rank_transitions(ARMS, c.answers, credit),
        order=lab.data.sha(order),
        counts=lab.data.sha(counts),
        payload_shapes=dict(order=order.shape, counts=counts.shape),
        evaluator=digest(__file__),
        verifier=digest(verify_pair_decisions.__file__),
        pressure_reader=digest(pressure.__file__),
        allow_promotion=False,
    )
    report["verification"] = verify_pair_decisions.verify(c, ARMS, rows, report)
    return order, counts, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--issue", required=True)
    args = parser.parse_args()
    root = issue.ROOT / "grade"
    require(not root.exists() and not root.is_symlink(), "grade exists")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        order, counts, report = run(args.issue, args.fit)
        with TemporaryDirectory(dir=root.parent, prefix=".grade-") as folder:
            stage = Path(folder)
            for k, array in (("order", order), ("counts", counts)):
                path = stage / f"{k}.i32"
                array.tofile(path)
                require(digest(path) == report[k], "changed payload")
            report.update(process=usage.process(), scope=scope.report())
            (stage / "grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            stage.rename(root)
    print("Grade", digest(root / "grade.json"), usage.process(), scope.report())
    print(report["cells"]["all"]["scores"], report["effects"]["rr25"])


if __name__ == "__main__":
    main()
