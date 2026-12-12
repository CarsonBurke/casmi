"""Post-issue attribution of catalogue ranking errors to close and distant isomers."""

from __future__ import annotations

import json

import numpy as np

from casmi import metric, usage
from casmi.inverse import refit
from scripts.discovery import panel_targets, refit_catalogue
from scripts.discovery import refit_model_catalogue as issuer
from scripts.discovery import refit_model_catalogue_grade as grader
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen

GRADE = "e95af1691c567670add7111c323e18442baad93a1dc02ac6c3381eec220bdf3e"
THRESHOLDS = (0.65, 0.80)


def neighborhoods(bank, layout, answers):
    """Stream complete formula groups, yielding one exact similarity vector per hit."""
    n = min(len(bank.bits), 120_000)
    data.require(np.diff(bank.off).max() <= n, "unexpected formula width")
    buf = np.empty((n, bank.bits.shape[1]), np.uint8)
    first = 0
    with issuer.PackedReader(bank.bits) as reader:
        while first < len(bank.off) - 1:
            base = bank.off[first]
            last = np.searchsorted(bank.off, base + n, side="right") - 1
            reader.read(base, buf[: bank.off[last] - base])
            for g in range(first, last):
                a, b = bank.off[g : g + 2]
                rows = layout.order[layout.query_off[g] : layout.query_off[g + 1]]
                fp = np.ascontiguousarray(buf[a - base : b - base, :256]).view(np.uint64)
                weight = np.bitwise_count(fp).sum(1, dtype=np.int32)
                for i in rows[answers[rows] >= 0]:
                    slot = answers[i] - a
                    data.require(weight[slot] > 0, "empty answer")
                    hits = np.bitwise_count(fp & fp[slot]).sum(1, dtype=np.int32)
                    similarity = hits / (weight + weight[slot] - hits)
                    similarity[slot] = 0
                    yield i, slot, similarity
            first = last


def compare(scores, target, similarity):
    """Pair success and number above/tied by rival set, excluding the answer."""
    higher, tied = metric.place(scores, scores[:, target, None])
    tied[:, target] = False
    closest = similarity == similarity.max()
    n = closest.sum()
    pair = 1.0 - (higher[:, closest].sum(1) + 0.5 * tied[:, closest].sum(1)) / n
    total = np.stack((higher.sum(1), tied.sum(1)), axis=1)
    near = np.empty((len(THRESHOLDS), *total.shape), dtype=np.int32)
    widths = np.empty(len(THRESHOLDS), dtype=np.int32)
    for j, minimum in enumerate(THRESHOLDS):
        mask = similarity >= minimum
        near[j, :, 0] = higher[:, mask].sum(1)
        near[j, :, 1] = tied[:, mask].sum(1)
        widths[j] = mask.sum()
    return pair, n, total, near, widths


def parts(pair, total, near):
    """Credit against each set separately and split interacting rank losses symmetrically."""
    values = {"nearest_win": pair}
    for name, counts in (("all", total), ("near", near), ("far", total - near)):
        values[name] = metric.expected_rr(counts[..., 0], counts[..., 1])
    values["near_loss"] = (1 - values["near"] + values["far"] - values["all"]) / 2
    values["far_loss"] = (1 - values["far"] + values["near"] - values["all"]) / 2
    data.require(
        np.allclose(values["near_loss"] + values["far_loss"], 1 - values["all"], atol=1e-14, rtol=0)
        and min(values["near_loss"].min(), values["far_loss"].min()) >= -1e-14,
        "nonadditive attribution",
    )
    return values


def measure(bank, layout, scores, answers, family, archive):
    n = len(answers)
    best = np.full(n, -1.0)
    pair = np.zeros((n, len(refit.ARMS)))
    closest = np.zeros(n, np.int32)
    total = np.zeros((*pair.shape, 2), np.int32)
    near = np.zeros((n, len(THRESHOLDS), *total.shape[1:]), np.int32)
    widths = np.zeros((n, len(THRESHOLDS)), np.int32)
    for i, slot, similarity in neighborhoods(bank, layout, answers):
        best[i] = similarity.max()
        if best[i] < min(THRESHOLDS):
            continue
        row = scores[:, layout.scores[i] : layout.scores[i + 1]]
        pair[i], closest[i], total[i], near[i], widths[i] = compare(row, slot, similarity)
    data.require(data.sha(best) == archive["similarity"], "changed neighborhoods")
    cells = {}
    for j, name in enumerate(("close", "very_close")):
        use = widths[:, j] > 0
        reference = archive["cells"][name]
        data.require(
            np.array_equal(use, best >= THRESHOLDS[j]) and use.sum() == reference["owners"],
            "wrong close group",
        )
        values = parts(pair[use], total[use], near[use, j])
        means = {key: dict(zip(refit.ARMS, xs.mean(0).tolist(), strict=True)) for key, xs in values.items()}
        for arm in refit.ARMS:
            original = reference["scores"][arm]["rr25"]
            data.require(means["all"][arm] == original, "different full-list grade")
        cells[name] = dict(
            threshold=THRESHOLDS[j],
            owners=int(use.sum()),
            families=len(np.unique(family[use])),
            rivals_p50_p90_max=np.quantile(widths[use, j], [0.5, 0.9, 1]).tolist(),
            tied_for_closest=int((closest[use] > 1).sum()),
            means=means,
            joint_minus_bits={k: frozen.curve(v[:, 1] - v[:, 0], family[use]) for k, v in values.items()},
        )
    return cells


def main():
    path = issuer.ROOT / "grade.json"
    output = issuer.ROOT / "near.json"
    data.require(not output.exists() and data.digest(path) == GRADE, "unexpected evidence")
    archive = json.loads(path.read_bytes())
    data.require(
        archive["grader"] == data.digest(grader.__file__)
        and archive["answers"] == refit_catalogue.ANSWER_SHA,
        "changed reader",
    )
    with usage.Scope() as scope:
        bank, layout, scores = grader.tape(archive["scores"])
        answers = refit_catalogue.answers(bank)
        labels = panel_targets.load()
        ix = labels.indices(bank.owners)
        data.require(np.array_equal(ix, np.flatnonzero(labels.fold == 0)), "unexpected fold")
        cells = measure(bank, layout, scores, answers, labels.family[ix], archive)
        issuer.open_bank(bank.sha256)
    report = dict(
        primary=GRADE,
        script=data.digest(__file__),
        cells=cells,
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Descriptive", data.digest(output), cells, report["usage"])


if __name__ == "__main__":
    main()
