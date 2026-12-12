"""Reproduce the published TRAIN controls. No access to new models or predictions.

This module belongs only to the independent judge. It reduces the authenticated
catalogue to a sparse nearest-rival ledger so paired studies share one geometry.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import metric, usage
from scripts.discovery import panel_targets, refit_catalogue
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_catalogue_grade as grade
from scripts.discovery import refit_model_catalogue_near as near
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_isomer_grade_20261211")
SCORE = "2d499ee448aec86b5764f79460997f333eedd10acf9d33106bce34a9f74e4aaa"
GRADE = "e95af1691c567670add7111c323e18442baad93a1dc02ac6c3381eec220bdf3e"
NEAREST = "b909b1c51400c3f12f614224a0adbe58e6b899f7ced57289b1fc3a7143a971d8"
CODE = {
    stream: "930f34bbbbb9f9eff4dac55659096a9e4e7833838e434b1172481abe51b89b4f",
    grade: "06130e01c27ef05488dc6247dde4317cadc722ac28d1fefad48c0fa40dc99578",
    near: "334cc114c0beb8ec8af1a477231ed6163685b3e77a08f63ff7718a3cd69e9493",
    data: "bfd424e4c5b1343b0ed92547ed9a9268807c011ad9838f50c91507f6bab4469a",
    frozen: "04d1376e7c645b9f7d98d5106525cb3182394f8db1bdf6245c1679759ffeb1a8",
    metric: "eb8c71c9160d6e97da33868d00711d660221c3a7764367aaf2ffbce6f0030b2e",
}
THRESHOLDS = (0.65, 0.80)


@dataclass(frozen=True)
class Edges:
    best: np.ndarray
    owner: np.ndarray
    slot: np.ndarray
    value: np.ndarray


@dataclass(frozen=True)
class Control:
    bank: refit_catalogue.Catalogue
    layout: stream.Layout
    answers: np.ndarray
    keys: np.ndarray
    family: np.ndarray
    counts: np.ndarray
    uniform: np.ndarray
    edges: Edges
    pair: np.ndarray
    restricted: np.ndarray


def entry(path, sha):
    require(path.is_file() and not path.is_symlink(), "missing or aliased receipt")
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == sha, "unexpected receipt")
    return json.loads(payload)


def markers():
    for module, pin in CODE.items():
        require(data.digest(module.__file__) == pin, "reader drift")
    return dict(
        scores=SCORE,
        grade=GRADE,
        near=NEAREST,
        answers=refit_catalogue.ANSWER_SHA,
        catalogue=refit_catalogue.RECEIPT_SHA,
        targets=panel_targets.RECEIPT_SHA,
        code=data.digest(__file__),
        allow_promotion=False,
    )


def receiver(bank):
    labels = panel_targets.load()
    index = labels.indices(bank.owners)
    family = labels.family[index]
    require(
        np.array_equal(index, np.flatnonzero(labels.fold == 0))
        and len(np.unique(family)) == 10668
        and not np.isin(family, labels.family[labels.fold != 0]).any(),
        "unexpected family membership",
    )
    return refit_catalogue.answers(bank), labels.keys[index], family


def sparse(bank, layout, answers):
    best = np.full(len(answers), -1.0)
    members, slots, values = [], [], []
    for i, target, v in near.neighborhoods(bank, layout, answers):
        require(answers[i] == layout.starts[i] + target and v[target] == 0, "invalid rival exclusion")
        best[i] = v.max()
        if best[i] >= THRESHOLDS[0]:
            take = np.flatnonzero(v >= THRESHOLDS[0])
            members.append(np.full(len(take), i, dtype=np.int32))
            slots.append((take + layout.scores[i]).astype(np.int64))
            values.append(v[take])
    require(np.array_equal(best >= 0, answers >= 0), "changed answer set")
    # Grade order is by owner, while the packed bank is streamed by formula.
    positions = np.concatenate(slots)
    order = np.argsort(positions)
    return Edges(best, np.concatenate(members)[order], positions[order], np.concatenate(values)[order])


def rivals(layout, answers, scores, edges):
    """One vectorized reduction, excluding the answer and averaging nearest ties."""
    n = len(answers)
    owner = edges.owner
    target = layout.scores[owner] + answers[owner] - layout.starts[owner]
    require(
        len(owner) > 0
        and (owner >= 0).all()
        and (owner < n).all()
        and (answers[owner] >= 0).all()
        and (edges.slot != target).all()
        and np.all((layout.scores[owner] <= edges.slot) & (edges.slot < layout.scores[owner + 1]))
        and np.all(edges.slot[1:] > edges.slot[:-1])
        and (edges.value >= THRESHOLDS[0]).all()
        and (edges.value <= edges.best[owner]).all(),
        "invalid closest-rival coordinates",
    )
    tied_max = edges.value == edges.best[owner]
    ntop = np.bincount(owner[tied_max], minlength=n)
    require(np.array_equal(ntop > 0, edges.best >= THRESHOLDS[0]), "missing closest rivals")
    pair = np.zeros((n, len(scores)))
    restricted = np.zeros((n, len(THRESHOLDS), len(scores), 2), np.int32)
    for j, row in enumerate(scores):
        higher, tied = metric.place(row[edges.slot], row[target])
        credit = 1.0 - higher - 0.5 * tied
        victories = np.bincount(owner[tied_max], weights=credit[tied_max], minlength=n)
        pair[:, j] = victories / np.maximum(ntop, 1)
        for k, t in enumerate(THRESHOLDS):
            keep = edges.value >= t
            restricted[:, k, j, 0] = np.bincount(owner[keep & higher], minlength=n)
            restricted[:, k, j, 1] = np.bincount(owner[keep & tied], minlength=n)
    return pair, restricted


def reproduce():
    proof = markers()
    ref = entry(stream.ROOT / "grade.json", GRADE)
    local = entry(stream.ROOT / "near.json", NEAREST)
    bank, layout, scores = grade.tape(SCORE)
    require(
        ref["scores"] == SCORE
        and ref["answers"] == proof["answers"]
        and local["primary"] == GRADE
        and data.sha(bank.owners) == ref["owners"],
        "mismatched audit",
    )
    answers, keys, family = receiver(bank)
    counts, order, uniform = grade.rank(bank, layout, scores, answers, keys)
    require(
        ref["counts"] == data.sha(counts)
        and ref["order"] == data.sha(order)
        and ref["uniform"] == data.sha(uniform),
        "mismatched controls or order",
    )
    stream.release_pages(scores)
    edges = sparse(bank, layout, answers)
    require(data.sha(edges.best) == ref["similarity"], "changed neighborhoods")
    pair, restricted = rivals(layout, answers, scores, edges)
    for j, name in enumerate(("close", "very_close")):
        mask = edges.best >= THRESHOLDS[j]
        total = counts[0].transpose(1, 0, 2)
        metrics = near.parts(pair[mask], total[mask], restricted[mask, j])
        expected = local["cells"][name]
        require(mask.sum() == expected["owners"], "different comparison size")
        for key, arr in metrics.items():
            old = [expected["means"][key][k] for k in ("bits", "joint")]
            require(np.allclose(arr.mean(0), old, rtol=0, atol=1.0e-14), "mismatched nearest aggregate")
    stream.open_bank(bank.sha256)
    return proof, dict(counts=counts, uniform=uniform, pair=pair, restricted=restricted, **vars(edges))


def prepare(pin):
    """Independent grade data only. Never pass to the trained encoders."""
    root = ROOT / "control"
    proof = entry(root / "receipt.json", pin)
    path = root / "prior.npz"
    require(
        proof["binding"] == markers() and not path.is_symlink() and data.digest(path) == proof["sha"],
        "control does not match release",
    )
    bank, layout = stream.open_bank(proof["binding"]["catalogue"])
    answers, keys, family = receiver(bank)
    with np.load(path, allow_pickle=False) as f:
        edges = Edges(f["best"], f["owner"], f["slot"], f["value"])
        return Control(
            bank, layout, answers, keys, family, f["counts"], f["uniform"], edges, f["pair"], f["restricted"]
        )


def main():
    root = ROOT / "control"
    require(not root.exists() and not root.is_symlink(), "already released")
    with usage.Scope() as cost:
        binding, arrays = reproduce()
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT, prefix=".prior-") as tmp:
        stage = Path(tmp)
        np.savez(stage / "prior.npz", **arrays)
        payload = dict(
            binding=binding,
            sha=data.digest(stage / "prior.npz"),
            scope=cost.report(),
            usage=usage.process(),
            n_edges=len(arrays["owner"]),
            n_owners=len(arrays["best"]),
        )
        (stage / "receipt.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
    print("Prior", data.digest(root / "receipt.json"), payload)


if __name__ == "__main__":
    main()
