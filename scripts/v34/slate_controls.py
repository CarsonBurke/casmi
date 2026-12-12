"""Judge-only controls for recognizing the mask from Direct support.

No per-owner outputs, no ranking or selection. Run with cpujob from the project root.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier

from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.discovery import arbitrate as arb
from scripts.discovery import arbitrate_sensitivity as purge
from scripts.discovery import choice, choice_observations
from scripts.posterior import domains
from scripts.v34 import slate_controls_auc as auc

OUTPUT = Path("data/tmp/v34_slate_controls_20261211/report.json")
RESULT = "edb14fa85d241ce87a0bd1ad8d109d3dd54ecf2a8956f9c1d3209c36605c1120"
DRAWS = 4096
MODEL = dict(
    max_iter=40,
    max_leaf_nodes=5,
    learning_rate=0.1,
    min_samples_leaf=20,
    l2_regularization=2.0,
    early_stopping=False,
)
SOURCES = {"np": "enveda-np-examples", "e180": "enveda-180"}


def verify(report, expected):
    """Bind every input and measurement independently of run and source metadata."""
    data = {k: v for k, v in report.items() if k not in ("process", "scope", "purpose", "code")}
    raw = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    require(hashlib.sha256(raw).hexdigest() == expected, "mask probe evidence changed")


def record(output, report, expected):
    verify(report, expected)
    if output.exists():
        verify(json.loads(output.read_bytes()), expected)
        return
    output.parent.mkdir(exist_ok=True)
    with output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)


def summarize(start, channel, generated, intersection, union):
    """Unordered proposer counts and symmetric Morgan pair statistics per slate."""
    width = np.diff(np.r_[start, len(channel)])
    require(
        start.ndim == channel.ndim == 1
        and start[0] == 0
        and (width > 0).all()
        and generated.shape == channel.shape
        and generated.dtype == bool
        and np.isin(channel, [0, 1, 2]).all()
        and generated[channel == 2].all(),
        "invalid proposal channels",
    )
    proposer = np.add.reduceat(channel[:, None] == np.arange(3), start, axis=0)
    route = np.add.reduceat((2 * channel + generated)[:, None] == np.arange(6), start, axis=0)
    pairs = width * (width - 1) // 2
    require(
        intersection.shape == union.shape == (pairs.sum(),)
        and (union > 0).all()
        and ((intersection >= 0) & (intersection <= union)).all(),
        "unbound candidate pairs",
    )
    geometry = np.zeros((len(width), 6))
    keep = pairs > 0
    if keep.any():
        offset = (pairs.cumsum() - pairs)[keep]
        sim = intersection / union

        def moments(x):
            mean = np.add.reduceat(x, offset) / pairs[keep]
            variance = np.add.reduceat(x * x, offset) / pairs[keep] - mean**2
            return mean, np.sqrt(variance.clip(min=0))

        geometry[keep] = np.column_stack(
            (
                *moments(sim),
                np.maximum.reduceat(sim, offset),
                np.add.reduceat(sim >= 0.65, offset) / pairs[keep],
                *moments(union.astype(float)),
            )
        )
    return dict(width=width[:, None], proposer=proposer, route=route, geometry=geometry.round(12))


def support():
    """Reconstruct Direct once and seal it to the original ordered canonical keys."""
    receipt = json.loads(checked(arb.WRITER / "receipt.json", arb.RELEASE).read_bytes())
    counts = checked(arb.WRITER / "counts.parquet", receipt["outputs"]["counts.parquet"]["sha256"])
    admitted = set(pl.read_parquet(counts, columns=["molecule_id"])["molecule_id"])
    path = arb.DATA / "tmp/reach_vs_order_20261211/v32_rows.parquet"
    first = (
        pl.scan_parquet(checked(path, PINS["issued_keys"]))
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .select("uid", "mk", "metric_key", "score", "is_c3")
        .collect()
    )
    ids = pl.Series("uid", sorted(u for u in first["uid"].unique() if arb.opaque(u) in admitted))
    search = first.filter(pl.col("uid").is_in(ids.implode()))
    keys, d = arb.design(ids, search.select("uid", "mk", "score"), arb.read_writer(ids))
    owner = d.owner[d.retain]
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    require(len(ids) == len(start) == 845 and len(owner) == 34615, "changed Direct roster")
    uids = ids.gather(owner)
    slots = choice_observations.slot_hash(uids, keys[d.retain])
    # Match the drawing used by ion_transfer_policy.direct, including its tie breaker.
    require(set(search["is_c3"].unique()) <= {0, 1}, "unknown primary provenance")
    rows = pl.DataFrame({"uid": uids, "mk": keys[d.retain]})
    witness = (
        search.join(rows, on=["uid", "mk"], how="semi")
        .sort(["uid", "mk", "score", "metric_key"], descending=[False, False, True, False])
        .group_by("uid", "mk")
        .agg(top=pl.col("is_c3").first(), any_catalog=pl.col("is_c3").min() == 0)
    )
    matches = rows.join(witness, on=["uid", "mk"], how="left", validate="1:1", maintain_order="left")
    generated = matches["top"].fill_null(1).cast(pl.Boolean).to_numpy()
    channel = np.where(~np.isfinite(d.base[d.retain]), 2, np.isfinite(d.writer[d.retain])).astype(np.uint8)
    require(np.array_equal(matches["top"].is_null().to_numpy(), channel == 2), "missing search provenance")
    with np.load(checked(choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as geometry:
        require(slots == geometry["slots"].item(), "different Direct keys or slot order")
        x = summarize(start, channel, generated, geometry["intersection"], geometry["union"])
    pins = dict(
        slots=slots,
        issued_keys=PINS["issued_keys"],
        writer=arb.RELEASE,
        geometry=choice.OBSERVED,
        channel=hashlib.sha256(channel.tobytes()).hexdigest(),
        generated=hashlib.sha256(generated.tobytes()).hexdigest(),
        other_catalog_alias=int((generated & matches["any_catalog"].fill_null(False).to_numpy()).sum()),
    )
    return ids, x, pins


def partitions(family, axis):
    for label in np.unique(axis):
        test = axis == label
        train = ~np.isin(family, family[test])
        require(train.any() and not (train & test).any(), "invalid held families")
        yield label, train, test


def rotated(strata):
    """Shuffle within each source/fold block, separately inside train and test."""
    rng = np.random.default_rng(20261211)
    mapping = np.arange(len(strata))
    for label in np.unique(strata):
        members = rng.permutation(np.flatnonzero(strata == label))
        mapping[members] = np.roll(members, 1)
    return mapping


def crossfit(x, target, family, axis, blocks):
    scores = {name: np.full(len(family), np.nan) for name in (*x, "placebo")}
    checks = {}
    for label, train, test in partitions(family, axis):
        require(np.unique(target[train]).size == 2, "one-class mask training split")
        rotation = np.arange(len(axis))
        for take in (train, test):
            rotation[take] = np.flatnonzero(take)[rotated(blocks[take])]
        checks[str(label)] = dict(
            train=int(train.sum()),
            held=int(test.sum()),
            purged=int((~train & ~test).sum()),
            placebo_singletons=int((rotation[test] == np.flatnonzero(test)).sum()),
        )
        for name, values in {**x, "placebo": x["joint"][rotation]}.items():
            model = HistGradientBoostingClassifier(**MODEL).fit(values[train], target[train])
            scores[name][test] = model.predict_proba(values[test])[:, 1]
    return scores, checks


def evaluate(features, target, family, fold, library):
    lib, source = np.unique(library, return_inverse=True)
    blocks = np.unique(np.column_stack((source, fold)), axis=0, return_inverse=True)[1]
    x = dict(features)
    x["joint"] = np.column_stack(list(features.values()))
    x["library"] = np.eye(len(lib))[source]
    x["all"] = np.column_stack((x["joint"], x["library"]))
    weights = auc.family_draws(family, DRAWS)
    cells = {}
    for name in lib:
        row = library == name
        cells[name] = dict(members=int((row & ~target).sum()), masked=int((row & target).sum()))
    result = dict(
        owners=len(target),
        families=len(np.unique(family)),
        libraries=cells,
        keys=int(features["width"].sum()),
        width_41=int((features["width"] == 41).sum()),
        totals={k: features[k].sum(0).tolist() for k in ("proposer", "route")},
    )
    for name, axis in (("panel", fold), ("held_library", source)):
        scores, checks = crossfit(x, target, family, axis, blocks)
        item = dict(splits=checks)
        if name == "panel":
            item["pooled"] = auc.compare(target, axis, scores, weights)
        matched = blocks if name == "panel" else source
        item["matched"] = auc.compare(target, matched, scores, weights)
        for label, identity in SOURCES.items():
            mask = library == identity
            sub = {k: v[mask] for k, v in scores.items()}
            item[label] = auc.compare(target[mask], axis[mask], sub, weights[mask])
        result[name] = item
    return result


def run():
    ids, x, pins = support()
    panel, masks = roster(arb.DATA)
    frame, indices = domains._design(arb.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    require(ids.equals(panel["uid"].filter(pl.Series(exact))), "owner order mismatch")
    target = masks["c3"][exact]
    family = frame[indices]["family"].to_numpy()
    library = frame[indices]["library"].to_numpy()
    path = arb.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    fold = np.array([meta["uid_to_fold"][u] for u in ids])
    refit = ~purge.exclusion(ids, family)
    require(target.sum() == 238 and refit.sum() == 839, "unexpected mask or purge")
    result = {}
    for name, keep in (("full", np.ones(len(ids), bool)), ("refit", refit)):
        result[name] = evaluate(
            {k: v[keep] for k, v in x.items()}, target[keep], family[keep], fold[keep], library[keep]
        )
    return dict(
        **result,
        inputs=dict(**pins, panel_meta=PINS["panel_meta"], purged=purge.MASK),
        probe=MODEL,
        code=[file_digest(Path(p)) for p in (__file__, auc.__file__)],
        purpose="Judge-only Direct support mask recognition. No ranking, no nomination.",
        allow_promotion=False,
    )


if __name__ == "__main__":
    with Scope() as scope:
        report = run()
    report.update(scope=scope.report(), process=process())
    record(OUTPUT, report, RESULT)
    print(report["inputs"], report["refit"]["held_library"]["matched"], report["process"])
