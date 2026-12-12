"""Fit-only conditional attachment discriminator. Read only signed training-site inputs."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery import attachment_rank_build as build
from scripts.discovery import attachment_rank_fit as fit
from scripts.discovery import sibling
from scripts.discovery.attachment_rank_evidence import ONE
from scripts.discovery.far_proposer_grammar import require, sha

TAPE = "7d860492e4b54142877440d98a5063837ac55fcd12aa83202ff445d35d7cc961"
ROOT = build.REPORT.parent
REPORT = ROOT / "result.json"
WEIGHTS = ROOT / "odds.npz"


def design(x, z, arm):
    if arm == "chem":
        return x
    idx = {"one": 0, "full": 0, "shuffled": 1, "offset": 2}[arm]
    stop = ONE if arm == "one" else 2 * ONE
    return np.column_stack([x, z[:, idx, :stop]])


def fit_arm(tape, train, test, arm):
    qs, counts = tape["owner"], tape["counts"]
    X = design(tape["x"], tape["z"], arm)
    train_rows = np.repeat(train, counts)
    beta, steps = fit.train(X[train_rows], counts[train], qs[train], tape["target"][train])
    margin = fit.score(X[np.repeat(test, counts)], counts[test], beta)
    return arm, beta, steps, margin


def study(tape, gnps_only):
    family, fold, gnps = tape["family"], tape["fold"], tape["gnps"]
    train = (fold != 0) & (~gnps if gnps_only else True)
    held = (fold == 0) & (gnps if gnps_only else True)
    require(not np.intersect1d(family[train], family[held]).size, "family crossed split")
    require(not gnps_only or not gnps[train].any(), "donor contamination")
    train = train[tape["owner"]]
    held = held[tape["owner"]]
    question_owner = tape["owner"][held]
    counts = tape["counts"][held]
    arms = ["chem", "full"] if gnps_only else ["chem", "one", "full", "shuffled", "offset"]
    parameters, iterations = {}, {}
    scores = {"tied": np.zeros(counts.sum())}
    with ThreadPoolExecutor(max_workers=min(2, grant())) as pool:
        for name, beta, steps, raw in pool.map(lambda arm: fit_arm(tape, train, held, arm), arms):
            parameters[name], iterations[name], scores[name] = beta, steps, raw
    # All fits and grade inputs for this contrast are fixed before reading targets.
    grades = {n: fit.labels(values, counts, tape["target"][held]) for n, values in scores.items()}
    same = tape["equal"][held]
    novel = ~np.isin(tape["cap"][held], np.unique(tape["cap"][train]))
    groups = {
        "all": np.ones(len(counts), bool),
        "equal_one_cut": same,
        "different_one_cut": ~same,
        "novel_core": novel,
        "recurrent_core": ~novel,
        "chem_confident": grades["chem"]["confidence"] >= 0.8,
    }
    if not gnps_only:
        groups["gnps"] = gnps[question_owner]
    report = {
        "iterations": iterations,
        "train_questions": int(train.sum()),
        "train_owners": len(np.unique(tape["owner"][train])),
        "held": {k: fit.summary(grades, counts, question_owner, family, m) for k, m in groups.items()},
    }
    return parameters, report


def measure():
    frozen = json.loads(checked(build.REPORT, TAPE).read_bytes())
    for name, digest in frozen["sources"].items():
        checked(sibling(name), digest)
    with np.load(checked(build.OUT, frozen["tape"]), allow_pickle=False) as f:
        tape = dict(f)
    weights, result = {}, {}
    with threadpool_limits(limits=1):
        for key in ("primary", "gnps_excluded"):
            fitted, result[key] = study(tape, key != "primary")
            weights.update({key + "_" + k: v for k, v in fitted.items()})
            print(key, result[key]["iterations"], process(), flush=True)
    np.savez(WEIGHTS, **weights)
    return {
        "fit": result,
        "tape": TAPE,
        "weights": sha(WEIGHTS),
        "sources": {p.name: sha(p) for p in map(Path, [__file__, fit.__file__])},
        "allow_promotion": False,
    }


if __name__ == "__main__":
    require(not REPORT.exists() and not WEIGHTS.exists(), "existing model")
    with Scope() as usage:
        res = measure()
    res.update(process=process(), scope=usage.report())
    with REPORT.open("x") as f:
        f.write(json.dumps(res, allow_nan=False, indent=2) + "\n")
    print(sha(REPORT), res["process"], res["scope"])
    for label, item in res["fit"].items():
        print(label, item["held"]["all"])
