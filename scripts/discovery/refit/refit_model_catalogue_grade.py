"""Grade a sealed TRAIN catalogue score tape against the independent answer addresses."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from casmi import metric, usage
from casmi.inverse import refit
from scripts.discovery import panel_targets, refit_catalogue, refit_structure
from scripts.discovery import refit_model_catalogue as issuer
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen


def tape(pin):
    raw = (issuer.ROOT / "scores.json").read_bytes()
    data.require(hashlib.sha256(raw).hexdigest() == pin, "wrong score receipt")
    proof = json.loads(raw)
    bank, layout = issuer.open_bank(proof["binding"]["catalogue"])
    data.require(proof["binding"] == issuer.binding(bank, layout), "foreign producer or axis")
    path = issuer.ROOT / "scores.f32"
    data.require(
        not path.is_symlink() and path.is_file() and path.stat().st_size == 8 * issuer.COMPARISONS,
        "malformed score tape",
    )
    scores = np.memmap(path, mode="r", dtype="<f4", shape=(len(refit.ARMS), issuer.COMPARISONS))
    data.require(data.sha(scores) == proof["score_sha256"], "changed scores")
    data.require(all(np.isfinite(arm).all() for arm in scores), "nonfinite score")
    return bank, layout, scores


def top(row):
    """Physical ascending order for ties, including at the truncation boundary."""
    k = metric.MAX_RANK
    if len(row) <= k:
        return np.argsort(-row, kind="stable")
    cutoff = np.partition(row, -k)[-k]
    better = np.flatnonzero(row > cutoff)
    tied = np.flatnonzero(row == cutoff)[: k - len(better)]
    return np.concatenate((better[np.argsort(-row[better], kind="stable")], tied))


def rank(bank, layout, scores, answers, keys):
    """Aligned, forced cyclic and uniformly permuted owner assignments per formula."""
    found = answers >= 0
    displaced = frozen.rotate(keys, bank.group)
    size = np.bincount(bank.group)[bank.group]
    n = len(bank.group)
    data.require(
        answers.shape == keys.shape == (n,)
        and len(np.unique(keys)) == n
        and len(np.unique(answers[found])) == found.sum()
        and ((answers == -1) | ((answers >= layout.starts) & (answers < layout.ends))).all()
        and np.array_equal(np.sort(displaced), np.arange(n))
        and np.array_equal(bank.group[displaced], bank.group)
        and np.array_equal(displaced == np.arange(n), size == 1),
        "invalid answer or shift",
    )
    # A missing key gets zero even with a short list. Keep ranks on the target's row.
    counts = np.zeros((2, len(refit.ARMS), n, 2), np.int32)
    counts[..., 0] = metric.MAX_RANK
    order = np.full((len(refit.ARMS), n, metric.MAX_RANK), -1, "<i4")
    uniform = np.zeros((len(refit.ARMS), n, 3))
    for i, alt in enumerate(displaced):
        g = bank.group[i]
        owners = layout.order[layout.query_off[g] : layout.query_off[g + 1]]
        present = owners[found[owners]]
        block = scores[:, layout.scores[i] : layout.scores[i + 1]]
        cutoff = np.empty(len(refit.ARMS))
        for j, row in enumerate(block):
            chosen = top(row)
            order[j, i, : len(chosen)] = chosen + bank.rep_start[g]
            cutoff[j] = row[chosen[-1]]
        if not len(present):
            continue
        # Only possible nonzero permutation credits need a full rank. Keep
        # aligned and shifted counts even outside the top 25 for diagnostics.
        refs = block[:, answers[present] - layout.starts[i]]
        above, _ = metric.place(cutoff[:, None], refs)
        take = np.flatnonzero(~above.all(0) | (present == i) | (present == alt))
        ranks = np.empty((len(refit.ARMS), len(take), 2), dtype=np.int32)
        for j, idx in enumerate(take):
            higher, level = metric.place(block, refs[:, idx, None])
            ranks[:, j, 0] = higher.sum(1)
            ranks[:, j, 1] = level.sum(1) - 1
            target = present[idx]
            if i == target:
                counts[0, :, target] = ranks[:, j]
            if alt == target:
                counts[1, :, target] = ranks[:, j]
        if len(take):
            values = frozen.credit(*ranks.reshape(-1, 2).T)
            uniform[:, i] = values.reshape(len(refit.ARMS), -1, 3).sum(1) / len(owners)
    return counts, order, uniform


def geometry(bank, layout, answers, reference):
    """One scan for exact nearest Morgan-2 similarity and answer drawing differences."""
    best = np.full(len(answers), -1.0)
    drawing = np.full(len(answers), -1, int)
    n = min(len(bank.bits), 120_000)
    data.require(np.diff(bank.off).max() <= n, "unexpected formula width")
    buffer = np.empty((n, bank.bits.shape[1]), np.uint8)
    end = 0
    with issuer.PackedReader(bank.bits) as reader:
        for g, (a, b) in enumerate(zip(bank.off[:-1], bank.off[1:], strict=True)):
            if b > end:
                start = a
                end = bank.off[np.searchsorted(bank.off, a + n, side="right") - 1]
                reader.read(start, buffer[: end - start])
            owners = layout.order[layout.query_off[g] : layout.query_off[g + 1]]
            present = owners[answers[owners] >= 0]
            if not len(present):
                continue
            bits = buffer[a - start : b - start]
            different = bits[answers[present] - a] != reference[present]
            drawing[present] = different.any(1).astype(int) + different[:, :1024].any(1)
            fp = np.ascontiguousarray(bits[:, :256]).view(np.uint64)
            mass = np.bitwise_count(fp).sum(1, dtype=np.int32)
            for i in present:
                slot = answers[i] - a
                data.require(mass[slot] > 0, "empty answer fingerprint")
                inter = np.bitwise_count(fp & fp[slot]).sum(1, dtype=np.int32)
                inter[slot] = 0
                best[i] = np.max(inter / (mass + mass[slot] - inter))
    return best, drawing


def summarize(counts, family, group, width, similarity, drawing, uniform):
    covered = similarity >= 0
    can_shift = np.bincount(group)[group] > 1
    metrics = {}
    for j, arm in enumerate(refit.ARMS):
        metrics[arm] = frozen.credit(*counts[0, j].T)
        metrics[arm + "_rotated"] = frozen.credit(*counts[1, j].T)
    metrics["chance"] = frozen.credit(np.zeros_like(width), width - 1) * covered[:, None]
    cells = {}
    for name, use in {
        "all": width >= 1,
        "covered": covered,
        "trial_population": can_shift,
        "trial_covered": can_shift & covered,
        "close": similarity >= 0.65,
        "very_close": similarity >= 0.80,
        "same_bits": drawing == 0,
        "changed": drawing > 0,
        "torsion_only": drawing == 1,
        "other_change": drawing == 2,
        "under128": width < 128,
        "128_2047": (width >= 128) & (width < 2048),
        "2048_9999": (width >= 2048) & (width < 10000),
        "10000plus": width >= 10000,
    }.items():
        if not use.any():
            continue
        cols = ("rr25", "first", "recall25")
        show_shift = name in ("trial_population", "trial_covered")
        values = {
            key: value[use] for key, value in metrics.items() if show_shift or not key.endswith("_rotated")
        }
        delta = values["joint"] - values["bits"]
        f = family[use]
        cells[name] = dict(
            owners=int(use.sum()),
            families=len(np.unique(f)),
            bank_size=np.quantile(width[use], [0.5, 0.9, 1]).tolist(),
            matches=int(covered[use].sum()),
            scores={k: dict(zip(cols, v.mean(0).tolist(), strict=True)) for k, v in values.items()},
            joint_minus_bits={col: frozen.curve(d, f) for col, d in zip(cols, delta.T, strict=True)},
            improvements=int((delta[:, 0] > 0).sum()),
            harms=int((delta[:, 0] < 0).sum()),
            ties={arm: int((counts[0, j, use, 1] > 0).sum()) for j, arm in enumerate(refit.ARMS)},
        )
        if show_shift:
            cells[name]["aligned_minus_rotated"] = {
                arm: float((values[arm] - values[arm + "_rotated"])[:, 0].mean()) for arm in refit.ARMS
            }
        # The uniform null includes every member and miss of the permutation.
        if name == "trial_population":
            null = uniform[:, use].mean(1)
            cells[name]["uniform"] = {
                arm: dict(zip(cols, v.tolist(), strict=True)) for arm, v in zip(refit.ARMS, null, strict=True)
            }
            cells[name]["extra_aligned_delta"] = float(delta[:, 0].mean() - np.diff(null[:, 0])[0])
    return cells


def grade(pin):
    bank, layout, scores = tape(pin)
    labels = panel_targets.load()
    ix = labels.indices(bank.owners)
    family = labels.family[ix]
    data.require(
        np.array_equal(ix, np.flatnonzero(labels.fold == 0))
        and not np.isin(family, labels.family[labels.fold != 0]).any(),
        "wrong TRAIN role",
    )
    answers = refit_catalogue.answers(bank)
    counts, order, uniform = rank(bank, layout, scores, answers, labels.keys[ix])
    issuer.release_pages(scores)
    source = refit_structure.load()
    data.require(
        np.array_equal(source.owners[ix], bank.owners)
        and np.array_equal(source.formula[ix], bank.formula[bank.group]),
        "wrong TRAIN drawing",
    )
    similarity, drawing = geometry(bank, layout, answers, source.bits[ix])
    issuer.open_bank(bank.sha256)
    width = np.diff(layout.scores)
    return order, dict(
        scores=pin,
        answers=refit_catalogue.ANSWER_SHA,
        owners=data.sha(bank.owners),
        grader=data.digest(__file__),
        order=data.sha(order),
        counts=data.sha(counts),
        uniform=data.sha(uniform),
        drawing=data.sha(drawing),
        singletons=int((width == 1).sum()),
        similarity=data.sha(similarity),
        similarity_quantiles=np.quantile(similarity[answers >= 0], [0.1, 0.5, 0.9]).tolist(),
        morgan_identical=int((similarity == 1).sum()),
        cells=summarize(counts, family, bank.group, width, similarity, drawing, uniform),
        allow_promotion=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    report = issuer.ROOT / "grade.json"
    order_path = issuer.ROOT / "order.i32"
    data.require(not report.exists() and not order_path.exists(), "already graded")
    with usage.Scope() as scope:
        order, result = grade(args.pin)
        with order_path.open("xb") as f:
            f.write(order)
    result.update(scope=scope.report(), usage=usage.process())
    with report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Family fold 0", data.digest(report), result["cells"]["all"], result["usage"])


if __name__ == "__main__":
    main()
