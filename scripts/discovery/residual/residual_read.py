"""Assemble signed out-of-family conditional logits for the second physical reader."""

import sys

import numpy as np
from scipy.special import logsumexp

from casmi import metric, usage
from scripts.discovery import residual_teacher as teacher
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

mixed = teacher.mixed
archive = teacher.archive
ROOT = teacher.ROOT


def read(pins, axis, owners, family, held, valid):
    require(len(pins) == 2, "need two family halves")
    total = np.zeros((2, *valid.shape), np.float32)
    used = np.zeros(len(owners), bool)
    for fold, pin in enumerate(pins):
        root = ROOT / str(fold)
        d = read_receipt(root / "issue.json", pin)
        learned, test = teacher.split(family, owners, held, fold)
        require(
            d["binding"] == teacher.binding()
            and d["fold"] == fold
            and len(d["epochs"]) == teacher.EPOCHS
            and not d["allow_evaluation"]
            and not d["allow_promotion"]
            and d["axis"]["family"] == sha(family)
            and d["axis"]["test"] == sha(test)
            and d["axis"]["learned"] == sha(learned)
            and all(d["axis"]["axis"][key] == value for key, value in axis.items()),
            "teacher drift",
        )
        data = archive.load(root / "prices.npz", d["sha256"])
        require(
            np.array_equal(data.rows, np.flatnonzero(test))
            and not used[test].any()
            and data.scores.shape == (2, len(data.rows), valid.shape[-1])
            and data.scores.dtype == np.float32
            and np.isfinite(data.scores).all()
            and not data.scores[:, ~valid[test]].any(),
            "wrong rows",
        )
        used[test] = True
        total[:, test] = data.scores
    require(used.all(), "incomplete coverage")
    return np.where(valid, total - np.where(valid, total, -np.inf).max(-1, keepdims=True), 0.0)


def grade(pins):
    bank = mixed.bank.load(mixed.PIN)
    role, owners, y, pos, price = mixed.examples(bank)
    prior = teacher.priced.offset.load(teacher.priced.PIN, role, owners, y, pos, price)
    axis = dict(teacher.priced.offset.AXIS, conditional=sha(prior))
    held = bank.held[owners]
    valid = pos >= 0
    scores = read(pins, axis, owners, bank.family, held, valid)
    z = np.where(valid, np.concatenate((prior[None], scores), axis=0), -np.inf).astype(float)
    target = z[:, np.arange(len(y)), y, None]
    better, tie = metric.place(z, target)
    rr = metric.expected_rr(better.sum(-1), tie.sum(-1) - 1)
    nll = logsumexp(z, axis=-1) - target[..., 0]
    out = {}
    for group, mode in [("held", held), ("train", ~held)]:
        for name, sel in [
            ("all", role >= 0),
            ("intact", role == 0),
            ("recovered", role == 1),
            ("control", role == 2),
        ]:
            mask = mode & sel
            d = dict(n=int(mask.sum()), rr=rr[:, mask].mean(1).tolist(), nll=nll[:, mask].mean(1).tolist())
            out[group + "_" + name] = d
            print(group, name, d, flush=True)
    return out


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = grade(sys.argv[1:])
    archive.publish(
        ROOT / "grade.json",
        scope,
        pins=sys.argv[1:],
        code=digest(__file__),
        result=result,
        allow_promotion=False,
        allow_evaluation=False,
    )
