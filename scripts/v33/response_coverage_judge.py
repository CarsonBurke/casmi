"""Locked paired read of the physical coverage experiment within upstream training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_fit as fit
from scripts.v33 import physical_correction_judge as judge
from scripts.v33 import physical_correction_response as response
from scripts.v33 import response_coverage_fit as cf

TAPE_SHA = "8b9906f233e5042687dc991b839cdc3c252f48fc6baeeda63cc87cc274693bfa"
REPORT = cf.coverage.ROOT / "held.json"
MARGINS = cf.coverage.ROOT / "margins.npz"
METRICS = ("single", "both", "exchange", "nll")


def score(artifact, base, arms):
    """All predictions are per acquisition. Pair rows are joined only for grading."""
    ref = pc.predict(base, *arms["base"])
    margins = dict(
        base=ref["conditional"], raw=ref["raw"], uncapped=pc.predict(base, *arms["eligible"])["conditional"]
    )
    for k in cf.REFITS:
        margins[k] = pc.predict(artifact["models"][k], *arms[k])["conditional"]
    return {k: v.reshape(-1, 2) for k, v in margins.items()}


def verify(scores, tally):
    with np.load(checked(response.TAPE, TAPE_SHA), allow_pickle=False) as original:
        max_diff = {}
        for k, key in (("raw", "raw"), ("base", "conditional")):
            ref, got = original[key], scores[k]
            require(
                got.shape == ref.shape
                and np.allclose(got, ref, atol=1e-12, rtol=1e-12)
                and np.array_equal(np.sign(got), np.sign(ref)),
                "36771 reference drift",
            )
            max_diff[k] = float(np.max(np.abs(got - ref)))
    unaffected = tally["tail"]["selected"][:, 0].reshape(-1, 2) == 0
    require(
        np.array_equal(scores["base"][unaffected], scores["uncapped"][unaffected]),
        "inference-only change on identical input",
    )
    return dict(max_diff=max_diff, unaffected=int(unaffected.sum()))


def grade(scores, components, mask):
    """Contrast all arms against the frozen 48 on matched samples of whole components."""
    s = {k: v[mask] for k, v in scores.items()}
    measurements = {k: judge.measures(v) for k, v in s.items()}
    ref = measurements["base"]
    contrasts = {}
    changes = []
    for name, row in measurements.items():
        if name == "base":
            continue
        credit = np.column_stack([row[k] - ref[k] for k in ("s", "t")])
        contrasts[name] = dict(
            rescue=float(credit.clip(min=0).sum()),
            damage=float(-credit.clip(max=0).sum()),
            transitions=response.decompose(s["base"], s[name]),
        )
        changes.extend(row[k] - ref[k] for k in METRICS)
    delta = np.column_stack(changes)
    labels = components[mask]
    values = iter(np.column_stack([delta.mean(0), judge.intervals(delta, labels)]).tolist())
    for item in contrasts.values():
        item.update({k: next(values) for k in METRICS})
    summary = {k: {name: float(v.mean()) for name, v in row.items()} for k, row in measurements.items()}
    return dict(pairs=int(mask.sum()), components=len(np.unique(labels)), scores=summary, minus_48=contrasts)


def evaluate(model_sha):
    from casmi.cache import release_random
    from casmi.molstore import MolStore, mol_cache
    from scripts.v33 import ion_direction_read

    require(not REPORT.exists() and not MARGINS.exists(), "already graded")
    artifact = json.loads(checked(cf.MODEL, model_sha).read_bytes())
    extension = artifact["bindings"]["extension"]
    require(artifact["bindings"] == cf.bindings(extension) and artifact["pairs"] == 13646, "source drift")
    base = cf.baseline_model()
    pairs, data = cf.read(extension)
    p, ids = fit.split(pairs, True)
    require(
        len(p) == 3204 and p["component"].n_unique() == 1190 and (np.diff(data.off)[ids] > 0).all(),
        "wrong internal split",
    )
    arms, tally, swaps = cf.extract(data, ids)
    scores = score(artifact, base, arms)
    checks = verify(scores, tally)
    # No labels or comparison-specific subgroups until every margin has been issued and checked.
    groups = ion_direction_read.strata(p, MolStore(mol_cache()))
    release_random()
    width = tally["tail"]["selected"][:, 0].reshape(-1, 2)
    groups.update(
        near_affected=groups["near"] & (width > 0).any(1),
        near_both_affected=groups["near"] & (width > 0).all(1),
    )
    cells = {}
    for key, mask in groups.items():
        if not mask.any():
            continue
        row = grade(scores, p["component"].to_numpy(), mask)
        row["affected_scans"] = int((width[mask] > 0).sum())
        row["ion_counts"] = {name: fit.incidence(counts, mask) for name, counts in tally.items()}
        cells[key] = row
    with MARGINS.open("xb") as out:
        np.savez(out, **scores)
    sources = {
        p.name: fit.digest(p)
        for p in map(Path, (__file__, response.__file__, judge.__file__, ion_direction_read.__file__))
    }
    return dict(
        model=model_sha,
        source=sources,
        reference=TAPE_SHA,
        checks=checks,
        swaps=swaps,
        tape=fit.digest(MARGINS),
        order="pairs.parquet local fold 0, X-minus-Y on s then t",
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_sha")
    args = parser.parse_args()
    with Scope() as scope:
        report = evaluate(args.model_sha)
    run = dict(usage=process(), scope=scope.report())
    with REPORT.open("x") as out:
        json.dump(dict(report, **run), out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(dict(report=fit.digest(REPORT), checks=report["checks"], **run), allow_nan=False))
