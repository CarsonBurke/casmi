"""Post-seal comparison against the exact independent K2 catalogue, with alias-checked private writes."""

import argparse

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_grade as wide
from scripts.discovery import novel_physical_order as order
from scripts.discovery import rel_completion_raw_k2_hurdle as fixed
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "d3813190965d949f41458f001cbdb432553e3abe213a8e855611d033ec50a04a"
ROOT = order.ROOT
ARMS = ("db", *order.ARMS)
base = fixed.grade
RAW = ARMS.index("raw")
PAIR = ARMS.index("pair")


def binding(pin):
    return dict(
        order=pin,
        arms=list(ARMS),
        earlier=fixed.PIN,
        writer=PIN,
        addresses=wide.H,
        operator=io.digest(__file__),
        judge=io.digest(base.__file__),
        allow_promotion=False,
    )


def split(arrays, prefix):
    return {key.removeprefix(prefix): val for key, val in arrays.items() if key.startswith(prefix)}


def summarize(role, cells, family, result, writer, losses, support):
    out = {}
    labels = (
        "all",
        "v13_C1C2",
        "c3",
        "outside",
        "np",
        "enveda",
        "np_outside",
        "np_contact",
        "train_and_v13_clear",
        "tims",
        "unindexed",
        "unindexed_clear",
        "no_formula",
    )
    for name in labels:
        mask = cells.get(name)
        if mask is None or not mask.any():
            continue
        x, w = result[mask], writer[mask]
        d = x[:, :, 0] - x[:, 0, None, 0]
        data = dict(
            n=int(mask.sum()),
            families=len(np.unique(family[mask])),
            support={k: int(v[mask].sum()) for k, v in support.items()},
            writer=w.sum(0).tolist(),
            integrated=x.sum(0).tolist(),
            losses=losses[mask].sum(0).tolist(),
            added=np.maximum(0, d).sum(0).tolist(),
            removed=np.maximum(0, -d).sum(0).tolist(),
            first=((x[:, :, 1] == 1) & (x[:, 0, None, 1] < 1)).sum(0).tolist(),
            spoiled=((x[:, :, 1] < 1) & (x[:, 0, None, 1] == 1)).sum(0).tolist(),
        )
        if name in ("np", "np_outside", "enveda", "unindexed", "tims", "unindexed_clear"):
            data["writer_ci"] = wide.narrow.interval(family[mask], w[:, :, 0] - w[:, RAW - 1, None, 0])
            data["integrated_ci"] = wide.narrow.interval(family[mask], d)
        if name in ("all", "outside", "train_and_v13_clear"):
            scores = {a: dict(rr=z) for a, z in zip(ARMS, x[:, :, 0].T, strict=True)}
            pairs = [(a, "db") for a in ARMS[1:]]
            data["points"], data["ci"] = base.control.compare(
                role, family[mask], {k: m[mask] for k, m in cells.items()}, scores, pairs
            )
        out[name] = data
    return out


def evaluate(role, h, ref, old, other, known):
    slots = h["slots"]
    owners = old[role + "_owner"]
    family = ref["family"]
    correct = np.isin(slots, old["fresh"])
    distinct = correct & (h["alias"] >= 0)
    c = distinct.any(1)
    indexed = ref["target"][:, None] == np.arange(slots.shape[1])
    group = np.column_stack([h["db_groups"], h["groups"]])
    answer = np.column_stack([indexed, correct])
    require(
        np.array_equal(family, old[role + "_family"])
        and np.array_equal(other["owners"], h["owners"])
        and not (c & ~old["support_fresh"][owners]).any()
        and np.array_equal(h["groups"] >= 0, slots >= 0)
        and np.array_equal(h["alias"] >= 0, (h["alias"] >= 0) & (slots >= 0)),
        "different graded positions",
    )
    db, loss = base.decompose(h["db"], indexed, h["db_groups"], ref["known"])
    require(np.array_equal(db, ref["results"][:, 0]), "different catalogue")
    results, losses, writers = [db], [loss], []
    for name, z in zip(order.ARMS, h["logits"], strict=True):
        left = h["prior"] if name == "raw" else h["db"]
        values, parts = base.decompose(np.column_stack([left, z]), answer, group, ref["known"])
        writer, _ = base.decompose(z, correct, h["groups"], ref["known"])
        results.append(values)
        losses.append(parts)
        writers.append(writer)
    result, writer, losses = (np.stack(v, 1) for v in (results, writers, losses))
    require(
        np.array_equal(
            (np.isfinite(h["logits"]) & correct).any(2), np.broadcast_to(c, (len(writers), len(c)))
        ),
        "lost eligible key",
    )
    cells = split(ref, "cell_")
    if role == "history":
        cells.update(np_outside=cells["np"] & cells["outside"], np_contact=cells["np"] & ~cells["outside"])
    else:
        cells.update(
            unindexed_clear=cells["unindexed"] & cells["train_and_v13_clear"],
            no_formula=cells["unindexed"] & (ref["known"] < 0),
        )
    direct = other["completion"].any(1)
    shift = other["distinct"].any(1)
    support = dict(
        full=old["support_fresh"][owners],
        projected=correct.any(1),
        distinct=c,
        novel=c & ~direct & ~shift,
        extra_formula=(distinct & (h["groups"] >= known)).any(1),
        missing_formula=c & (ref["known"] < 0),
        combined=c | direct | shift,
    )
    report = summarize(role, cells, family, result, writer, losses, support)
    key = "np" if role == "history" else "unindexed"
    print(role, report["all"]["points"], report[key]["support"], report[key]["writer"][PAIR - 1], flush=True)
    return report, dict(
        distinct=distinct,
        correct=correct,
        owners=h["owners"],
        family=family,
        integrated=result,
        writer=writer,
        losses=losses,
        **{"support_" + k: v for k, v in support.items()},
    )


def run(pin):
    _, rows = order.load(pin)
    earlier, _ = fixed.openings()
    _, old = wide.load(PIN)
    receipt = read_receipt(wide.shift.ROOT / "grade.json", wide.H)
    with np.load(checked(wide.shift.ROOT / "grade.npz", receipt["sha"]), allow_pickle=False) as f:
        other = dict(f)
    correction = read_receipt(ROOT / "effects.json", order.PIN)
    known = read_receipt(ROOT / "inputs.json", correction["binding"]["projection"])["known"]
    data, reports = {}, {}
    for role in order.ROLES:
        h, ref, source = (split(arr, role + "_") for arr in (rows, earlier, other))
        reports[role], values = evaluate(role, h, ref, old, source, known)
        data.update({role + "_" + k: v for k, v in values.items()})
    path = ROOT / "grade.npz"
    with path.open("xb") as f:
        np.savez(f, **data)
    return dict(binding=binding(pin), summary=reports, sha=io.digest(path))


def load(pin):
    doc = read_receipt(ROOT / "grade.json", pin)
    require(doc["binding"] == binding(doc["binding"]["order"]), "changed comparison")
    with np.load(checked(ROOT / "grade.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order")
    with usage.Scope() as scope:
        result = run(parser.parse_args().order)
    result.update(scope=scope.report(), process=usage.process())
    print(result["scope"], result["process"])
    io.stamp(ROOT / "grade.json", result)
