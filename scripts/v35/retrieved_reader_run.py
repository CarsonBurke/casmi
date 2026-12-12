"""Bind the registered family comparison to the released legacy TRAIN support."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.eval.replay import require
from scripts.v35 import retrieved_grade as judge
from scripts.v35 import retrieved_reader as reader
from scripts.v35 import retrieved_split as split
from scripts.v35 import retrieved_support as support

OUTPUT = Path("data/tmp/v35_retrieved_reader_20261211/report.json")
RECEIPT = "8d54836bb6ee8ed8e1a46ae83ca2d35ae42d00d48f1c6b84eefaca769a18e6df"


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def _code():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            Path(__file__),
            Path(reader.__file__),
            Path(split.__file__),
            Path(support.__file__),
            Path(judge.__file__),
            Path(__file__).with_name("retrieved_fit.py"),
        )
    }


def diagnostics(start, target, x, names, full_present):
    """Post-issuance summaries only. Match each answer to rivals of its own source."""
    width = np.diff(start)
    owner = np.repeat(np.arange(len(width)), width)
    present = target >= 0
    hit = np.zeros(len(x), bool)
    hit[start[:-1][present] + target[present]] = True
    generated = x[:, names.index("is_c3")] == 1
    gen = np.bincount(owner[generated], minlength=len(width))
    db = width - gen
    masks = dict(
        mixed=(gen > 0) & (db > 0),
        catalogue_only=(gen == 0) & (db > 0),
        generated_only=(gen > 0) & (db == 0),
        literal_absent=~full_present,
        projection_loss=full_present & ~present,
    )
    rows = {}
    for name, source, count in (("generated", generated, gen), ("catalogue", ~generated, db)):
        found = np.bincount(owner[hit & source], minlength=len(width)).astype(bool)
        competing = found & (count >= 2)
        masks[f"{name}_answer"] = found
        masks[f"{name}_competition"] = competing
        default_rates = {}
        if competing.any():
            for col in reader.SCORES:
                zero = x[:, names.index(col)] == 0
                rivals = np.bincount(owner[zero & ~hit & source], minlength=len(width))
                default_rates[col] = dict(
                    truth=float(zero[hit & source & competing[owner]].mean()),
                    rivals=float((rivals[competing] / (count[competing] - 1)).mean()),
                )
        rows[name] = dict(
            slots=int(count.sum()),
            hits=int(found.sum()),
            singleton_hits=int((found & (count == 1)).sum()),
            competing_hits=int(competing.sum()),
            matched_zero_rates=default_rates,
        )
    return masks, rows


def measure(bundle, components, folds, train_masks):
    start, target, x, names = (bundle[k] for k in ("start", "target", "x", "names"))
    require(len(target) == len(components), "questions not aligned to certified support")
    require(
        np.unique(np.column_stack([components, folds]), axis=0).shape[0] == len(np.unique(components)),
        "component split across folds",
    )
    arms, detail = reader.crossfit(start, target, x, names, folds, train_masks)
    # Commit all prediction digests before using historical status or source slices.
    hashes = {k: dict(logits=_sha(score), outside=_sha(z)) for k, (score, z) in arms.items()}
    masks, source = diagnostics(start, target, x, names, bundle["full_present"])
    result = judge.grade(
        start,
        target,
        components,
        arms,
        full_width=bundle["full_width"],
        full_present=bundle["full_present"],
        masks=masks,
    )
    return dict(
        split=dict(components=_sha(components), folds=_sha(folds), embargo=_sha(train_masks)),
        recipe=dict(key=list(reader.KEY), outside=list(reader.OUTSIDE), ridge=reader.RIDGE),
        fits=detail,
        predictions=hashes,
        source=source,
        grade=result,
        support_bounds=support.bounds(
            start, target, arms, full_width=bundle["full_width"], full_present=bundle["full_present"]
        ),
    )


def run():
    require(isinstance(RECEIPT, str) and len(RECEIPT) == 64, "no certified TRAIN release")
    require(not OUTPUT.exists(), "reader report already exists")
    code = _code()
    from scripts.v35 import retrieved_fit

    with usage.Scope(interval=0.1) as scope:
        bundle = retrieved_fit.load(RECEIPT)
        questions = bundle["questions"]
        components, folds = split.family_split(questions, n_folds=5)
        masks = split.train_masks(questions, folds)
        report = measure(bundle, components, folds, masks)
    require(code == _code(), "implementation changed during fit")
    report.update(
        schema="casmi.v35.retrieved-reader.v1",
        training_only=True,
        allow_promotion=False,
        receipt=RECEIPT,
        code=code,
        usage=dict(scope=scope.report(), process=usage.process()),
    )
    raw = json.dumps(report, sort_keys=True, allow_nan=False, indent=2).encode() + b"\n"
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("xb") as fp:
        fp.write(raw)
    print(
        json.dumps(
            dict(
                sha256=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw),
                support=report["grade"]["support"],
                prefilter=report["grade"]["prefilter"],
                scores={k: {m: r[m] for m in judge.METRICS} for k, r in report["grade"]["scores"].items()},
                contrasts=report["grade"]["contrasts"],
                source=report["source"],
                usage=report["usage"],
            )
        )
    )


if __name__ == "__main__":
    run()
