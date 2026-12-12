"""Time exact issuance of generated candidates in the masked training input distribution."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numba
import polars as pl

from casmi.chem import MetricKeys
from casmi.usage import process
from casmi.v32.c3 import generate_guided_candidates_for_bag
from casmi.v32.input import cached_metric_key_fn
from casmi.v33.serve_pipeline import _assemble_v33_stage1
from scripts.v33.profile_references import _digest, _masked_stores, _read


def _prepare(root):
    lib, _, excluded, bags = _read(root)
    store, curated = _masked_stores(root)
    kwargs = dict(
        curated=curated,
        retriever=store,
        reflib=lib,
        use_c3_analog_delta_m=False,
        reflib_exclude_fn=lambda *_: excluded,
        prepare_templates=True,
    )
    lookup = cached_metric_key_fn()
    t = time.perf_counter()
    data = [(bag, _assemble_v33_stage1(bag, mk_fn=lookup, **kwargs)) for bag in bags[3::6]]
    print("stage", time.perf_counter() - t, _digest([asm["cands"] for _, asm in data]), flush=True)
    return store, data, lookup


def _serial(store, data, lookup):
    counts = Counter()
    out = []
    for bag, asm in data:
        t = time.perf_counter()
        rows = generate_guided_candidates_for_bag(
            bag, retriever=store, cands=asm["cands"], seen_mk=asm["seen_mk"], mk_fn=lookup
        )
        counts["guided_s"] += time.perf_counter() - t
        counts["generated"] += len(rows)
        counts["db"] += len(asm["cands"])
        t = time.perf_counter()
        issued_db = [lookup(row["smiles"]) for row in asm["cands"]]
        counts["db_issue_s"] += time.perf_counter() - t
        t = time.perf_counter()
        old = len(lookup._memo)
        issued = [lookup(row["smiles"]) for row in rows]
        counts["guided_issue_s"] += time.perf_counter() - t
        counts["fresh"] += len(lookup._memo) - old
        counts["different"] += sum(
            row["metric_key"][:14] != key for row, key in zip(rows, issued, strict=True)
        )
        out.append((rows, issued_db, issued))
    print("serial", dict(counts), _digest(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tail", action="store_true")
    args = parser.parse_args()
    numba.set_num_threads(1)
    store, data, lookup = _prepare(args.root)
    first = set(lookup._memo)
    _serial(store, data, lookup)
    if args.tail:
        t = time.perf_counter()
        cache = MetricKeys()
        held = cache.held(pl.Series("smiles", list(lookup._memo)))
        found = set(held["smiles"])
        assert all((v.decode() or None) == lookup._memo[s] for s, v in held.iter_rows())
        print(
            "tail",
            len(cache),
            len(lookup._values),
            len(first),
            len(found & first),
            len(lookup._memo) - len(first),
            len(found - first),
            time.perf_counter() - t,
            flush=True,
        )
    print("usage", process(), flush=True)


if __name__ == "__main__":
    main()
