"""Resolve the exact Writer V5 K16 prefix by advancing a per-query score frontier.

Run on CPU with the same pinned tree as issue_blind.py. Only generated token
strings reach the shared metric-key cache. No model has access to cache hits.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELECTRON, formula_mass, parse_formula
from casmi.compile_cache import grant

if __package__:
    from ..issue.issue_blind import BUNDLE, OUTPUT, REVISION, ROOT, bound, check, runtime
else:  # run as a file: issue_blind is in another group, beside this one's (`casmi.lab.layout`)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "issue"))
    from issue_blind import BUNDLE, OUTPUT, REVISION, ROOT, bound, check, runtime

TARGET = ROOT / "raw-v5-offers"
MANIFEST = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
DECODER = "fc480f39d36dd9aa88b1ccf998a1a9970b68ce3b994463fed7f09d8c2abcd978"
DRAWS = (320, 128, 64)
LIMIT = 16
COLUMNS = {
    "molecule_id": pl.String,
    "rank": pl.UInt16,
    "metric_key": pl.String,
    "smiles": pl.String,
    "formula": pl.String,
    "exact_mass": pl.Float64,
}


@lru_cache(maxsize=8192)
def composition(formula):
    try:
        return parse_formula(formula)
    except ValueError:
        return None


@lru_cache(maxsize=8192)
def exact_mass(formula):
    match = re.search(r"([+-])(\d*)$", formula)
    charge = 0 if match is None else (1 if match[1] == "+" else -1) * int(match[2] or 1)
    return formula_mass(composition(formula)) - charge * ELECTRON


def rank(tokens, done, scores, routes, formulas, resolve, cap=LIMIT):
    """Match the legacy score order exactly, stopping once the prefix is certified."""
    valid = done & np.isfinite(scores)
    check(
        tokens.shape[:2] == done.shape == scores.shape
        and tokens.shape[1] == len(routes)
        and len(formulas) == len(tokens),
        "incompatible draws",
    )
    orders = []
    for good, score in zip(valid, scores, strict=True):
        indices = np.flatnonzero(good)
        orders.append(indices[np.argsort(-score[indices], kind="stable")])
    candidates = [{} for _ in orders]
    cursor = np.zeros(len(orders), np.int64)
    active = list(range(len(orders)))
    while active:
        work = []
        for q in active:
            # A small overfetch at the tail amortizes a batched cache lookup.
            stop = cursor[q] + max(cap - len(candidates[q]), 8)
            part = orders[q][cursor[q] : stop]
            work.extend((q, j) for j in part)
            cursor[q] += len(part)
        if not work:
            break
        qidx, didx = zip(*work, strict=True)
        records = resolve(tokens[list(qidx), list(didx)])
        for (q, j), record in zip(work, records, strict=True):
            key, smiles, formula = record
            if not key or key in candidates[q] or len(candidates[q]) == cap:
                continue
            expected = formulas[q][routes[j]]
            atoms = composition(formula)
            if atoms and atoms == composition(expected):
                candidates[q][key] = (smiles, formula)
        active = [q for q in active if len(candidates[q]) < cap and cursor[q] < len(orders[q])]
    return candidates, {"eligible": int(valid.sum()), "checked": int(cursor.sum())}


def publish(roster, qids, candidates):
    check(
        len(np.unique(qids)) == len(qids) == len(candidates) and np.all((qids >= 0) & (qids < len(roster))),
        "bad generation roster",
    )
    names = roster["molecule_id"].to_list()
    counts = np.zeros(len(names), np.uint16)
    rows = []
    for i, entries in zip(qids, candidates, strict=True):
        check(len(entries) <= LIMIT, "too many answers")
        counts[i] = len(entries)
        for n, (key, (smiles, formula)) in enumerate(entries.items(), 1):
            mass = exact_mass(formula)
            check(re.fullmatch("[A-Z]{14}", key) and smiles and 0 < mass < np.inf, "invalid chemistry")
            rows.append((names[i], n, key, smiles, formula, mass))
    offers = pl.DataFrame(rows, schema=COLUMNS, orient="row")
    all_queries = roster.select("molecule_id").with_columns(count=pl.Series(counts))
    check(
        all_queries["molecule_id"].n_unique() == len(names)
        and offers["molecule_id"].is_sorted()
        and sum(counts.tolist()) == len(offers),
        "changed order",
    )
    return all_queries, offers


def tape(report):
    routes = pl.read_parquet(OUTPUT / "routes.parquet")
    live = routes.filter(route=0)["qid"].to_numpy()
    check(
        len(live) > 0 and np.array_equal(live, np.unique(live)) and len(routes) == len(live) * 3, "bad routes"
    )
    expected, formulas = {"routes.parquet"}, []
    scores = np.empty((len(live), sum(DRAWS)), np.float32)
    done = np.empty_like(scores, dtype=bool)
    tokens = None
    start = 0
    for i, width in enumerate(DRAWS):
        stage = routes.filter(route=i)
        check(
            np.array_equal(stage["qid"].to_numpy(), live) and (stage["planned_draws"] == width).all(),
            "changed route draws",
        )
        formulas.append(stage["formula"].to_list())
        for j, pos in enumerate(range(0, len(live), 24)):
            name = f"formula-{i + 1}-{j:03d}_w0p00.npz"
            expected.add(name)
            with np.load(OUTPUT / name, allow_pickle=False) as batch:
                group = live[pos : pos + 24]
                check(np.array_equal(batch["qids"], group), "changed query order")
                ids = batch["ids"]
                if tokens is None:
                    tokens = np.empty((*scores.shape, ids.shape[2]), np.uint8)
                check(
                    ids.shape == (len(group), width, tokens.shape[2])
                    and ids.dtype == tokens.dtype
                    and batch["done"].shape == batch["score_cond"].shape == ids.shape[:2],
                    "wrong chunk",
                )
                take = np.s_[pos : pos + 24, start : start + width]
                tokens[take], scores[take], done[take] = ids, batch["score_cond"], batch["done"]
        start += width
    check(expected == set(report["files"]), "extra decoder payload")
    return live, tokens, done, scores, np.repeat(np.arange(3), DRAWS), list(zip(*formulas, strict=True))


def build(digest):
    runtime()
    from scripts.specworld.evaluate_clean_writer import DrawResolver

    from casmi.denovo.tokens import Vocab

    manifest = bound(BUNDLE / "manifest.json", MANIFEST)
    for name in ("queries.parquet", "context/vocab.json"):
        check(receipt.file_digest(BUNDLE / name) == manifest["files"][name], "changed issue input")
    vocab = Vocab(tuple(json.loads((BUNDLE / "context/vocab.json").read_bytes())["tokens"]))
    roster = pl.read_parquet(BUNDLE / "queries.parquet", columns=["molecule_id"])
    report = bound(OUTPUT / "receipt.json", digest)
    check(
        report["revision"] == REVISION
        and report["inputs"]["sha256"] == DECODER
        and report["manifest"] == MANIFEST
        and report["measurements"]["dtype"] == "bf16"
        and len(roster) == 845,
        "unregistered decoder",
    )
    for name, entry in report["files"].items():
        check(Path(name).name == name and receipt.file_digest(OUTPUT / name) == entry, "corrupt draw tape")
    live, *args = tape(report)
    with ProcessPoolExecutor(min(4, grant()), mp_context=mp.get_context("forkserver")) as pool:
        resolve = DrawResolver(vocab, pool)
        candidates, diagnostics = rank(*args, resolve)
    resolve.publish_cache()
    counts, offers = publish(roster, live, candidates)
    return (
        counts,
        offers,
        dict(
            **diagnostics,
            distinct=len(resolve.records),
            new_keys=len(resolve.new_keys),
            active=len(live),
            populated=int((counts["count"] > 0).sum()),
            full=int((counts["count"] == LIMIT).sum()),
            offers=len(offers),
        ),
        report,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode-sha256", required=True)
    args = parser.parse_args()
    check(not TARGET.exists(), "release already present")
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=ROOT) as dirname:
        stage = Path(dirname)
        counts, offers, stats, report = build(args.decode_sha256)
        for name, df in (("counts.parquet", counts), ("offers.parquet", offers)):
            df.write_parquet(stage / name)
        outputs = {f.name: receipt.file_digest(f) for f in stage.iterdir()}
        result = dict(
            version=1,
            decoder=args.decode_sha256,
            decode=report,
            outputs=outputs,
            program=receipt.file_digest(Path(__file__)),
            counts=stats,
            usage=scope.report(),
            process=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(
            "issued", stats, outputs, result["usage"], receipt.file_digest(stage / "receipt.json"), flush=True
        )
        stage.rename(TARGET)


if __name__ == "__main__":
    main()
