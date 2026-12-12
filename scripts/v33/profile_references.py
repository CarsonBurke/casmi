"""Paired CPU timing on the 96 fixed fold-1 training owners and their global masks."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import textwrap
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numba
import numpy as np

from casmi.retrieval import reflib_v2
from casmi.usage import process
from casmi.v32.c3 import generate_guided_candidates_for_bag
from casmi.v32.input import cached_metric_key_fn, load_test_bags
from casmi.v32.retrieval import CuratedCatalogue, WholeDBRetriever, bag_to_reflib_scans
from casmi.v33 import forward_scoring
from casmi.v33.serve_pipeline import _assemble_v33_stage1
from scripts.kaggle.run_v33_serve import _read_catalogue_exclusions, _read_exclusions, catalogue_input_hashes
from scripts.v33.profile_training_export import PLAN, SAMPLE
from scripts.v33.training_slates import _check_hash


def _read(root):
    data = root / "data/tmp"
    train = data / "v33_training_slates_20261211"
    _check_hash(train / "plan.json", PLAN)
    _check_hash(train / "cost_sample.json", SAMPLE)
    plan = json.loads((train / "plan.json").read_text())
    design = json.loads((train / "cost_sample.json").read_text())
    inputs = train / "inputs"
    _check_hash(inputs / "test.parquet", plan["provenance"]["test_sha256"])
    bags = load_test_bags(inputs / "test.parquet")
    assert len(bags) == 6810 and len(design["positions"]) == 96
    lib = reflib_v2.Reflib(data / "v33_joint_stage_20261211/dataset/reflib_v2")
    exclude = _read_exclusions(
        inputs / "references.json",
        [b.molecule_id for b in bags],
        lib.n_spec,
        expected_sha256=plan["provenance"]["exclusions_sha256"],
        require_global=True,
    )[bags[0].molecule_id]
    assert len(exclude) == 30519
    sample = [bags[i] for i in design["positions"]]
    scans = [bag_to_reflib_scans(b) for b in sample]
    print(
        "queries", len(scans), Counter(map(len, scans)), "refs", lib.n_spec, "mask", len(exclude), flush=True
    )
    return lib, scans, exclude, sample


def _digest(outputs):
    return hashlib.sha256(
        json.dumps(outputs, sort_keys=True, default=lambda x: x.item()).encode()
    ).hexdigest()


def _profile(lib, scans, exclude, refs, templates, *, fused):
    wall = Counter()
    counts = Counter()

    def timed(name, fn):
        def wrapper(*a, **kw):
            t = time.perf_counter()
            out = fn(*a, **kw)
            wall[name] += time.perf_counter() - t
            counts[name] += 1
            return out

        return wrapper

    def combined(s, **kw):
        rows, pool = reflib_v2.search_references(lib, s, **kw)
        return rows, pool.select(8)

    funcs = [("combined", combined)] if fused else [("refs", refs), ("tpl", templates)]
    for name, fn in funcs:
        timed("warm", fn)(scans[0], exclude=exclude)
        with (
            patch.object(lib, "_sims", timed("sims", lib._sims)),
            patch.object(reflib_v2, "_loss_sims", timed("loss", reflib_v2._loss_sims)),
            patch.object(reflib_v2, "_index_scores", timed("index", reflib_v2._index_scores)),
            patch.object(np, "argpartition", timed("top", np.argpartition)),
        ):
            items = [timed("total", fn)(s, exclude=exclude) for s in scans]
        print(name, dict(wall), dict(counts), _digest(items), flush=True)
        wall.clear()
        counts.clear()


def _baseline(module, name):
    """Read the two original selectors from the exact commit, sharing loaded kernels, storage and process."""
    root = Path(__file__).resolve().parents[2]
    path = Path(module.__file__).resolve().relative_to(root)
    source = subprocess.check_output(["git", "show", f"08163b4a8:{path}"], cwd=root, text=True)
    (node,) = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == name]
    body = textwrap.dedent("".join(source.splitlines(True)[node.lineno - 1 : node.end_lineno]))
    namespace = dict(vars(module))
    exec(compile(body, str(path), "exec"), namespace)
    return namespace[name]


def _compare(lib, scans, exclude, refs, templates):
    def before(s):
        return refs(s, exclude=exclude), templates(s, exclude=exclude)

    def after(s):
        rows, pool = reflib_v2.search_references(lib, s, exclude=exclude)
        return rows, pool.select(8)

    for func in (before, after):
        t = time.perf_counter()
        func(scans[0])
        print("warmup", func.__name__, time.perf_counter() - t, flush=True)

    all_results = []
    for start in range(0, len(scans), 32):
        digest = None
        batch = scans[start : start + 32]
        for func in (before, after, after, before):
            t, cpu = time.perf_counter(), time.process_time()
            rows = [func(s) for s in batch]
            wall, cpu_s = time.perf_counter() - t, time.process_time() - cpu
            current = _digest(rows)
            print(start, func.__name__, wall, cpu_s, current, flush=True)
            if digest is None:
                all_results.extend(rows)
                digest = current
            assert digest == current
    for hits in zip(*all_results, strict=True):
        ids = [row["spec"] for item in hits for row in item]
        assert not np.intersect1d(ids, exclude).size
        print(len(ids), _digest(hits), Counter(row["route"] for item in hits for row in item), flush=True)


def _masked_stores(root):
    data = root / "data"
    inputs = data / "tmp/v33_training_slates_20261211/inputs"
    dataset = data / "tmp/v33_joint_stage_20261211/dataset"
    db = data / "e2s/isomers"
    _check_hash(
        inputs / "catalogue.json",
        json.loads((inputs.parent / "plan.json").read_text())["provenance"]["catalogue_exclusions_sha256"],
    )
    prior, missing = dataset / "curated_prior_v2.parquet", dataset / "curated_missing_structures_v2.parquet"
    masks, _ = _read_catalogue_exclusions(
        inputs / "catalogue.json",
        catalogue_input_hashes(
            inputs / "test.parquet", inputs / "references.json", db, prior, missing, dataset / "reflib_v2"
        ),
    )
    store = WholeDBRetriever.load(db, a1_priors_path=dataset / "a1_priors_u8.npy").without_rows(
        masks["isomer_rows"]
    )
    curated = CuratedCatalogue.load(
        prior,
        missing,
        exclude_prior_rows=masks["curated_prior_rows"],
        exclude_missing_rows=masks["curated_missing_rows"],
    )
    return store, curated


def _guided(root, lib, bags, exclude, refs):
    store, curated = _masked_stores(root)
    digest = None
    for fused in (False, True):
        mk_fn = cached_metric_key_fn()
        outputs = []
        wall = Counter()
        with patch.object(lib, "refs", refs):
            for bag in bags:
                t = time.perf_counter()
                asm = _assemble_v33_stage1(
                    bag,
                    curated=curated,
                    retriever=store,
                    reflib=lib,
                    mk_fn=mk_fn,
                    use_c3_analog_delta_m=False,
                    reflib_exclude_fn=lambda *_: exclude,
                    prepare_templates=fused,
                )
                assert (asm["template_matches"] is not None) == fused
                wall["stage"] += time.perf_counter() - t
                t = time.perf_counter()
                guided = generate_guided_candidates_for_bag(
                    bag,
                    retriever=store,
                    cands=asm["cands"],
                    seen_mk=asm["seen_mk"],
                    mk_fn=mk_fn,
                )
                wall["guided"] += time.perf_counter() - t
                outputs.append((asm["cands"], guided, sorted(asm["seen_mk"]), asm["reflib_refs"]))
        counts = [(len(item[0]), len(item[1])) for item in outputs]
        current = _digest(outputs)
        print("guided", fused, counts, dict(wall), current, flush=True)
        assert sum(x[1] for x in counts) > 0
        if digest is not None:
            assert digest == current
        digest = current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--profile", choices=["original", "combined"])
    args = parser.parse_args()
    numba.set_num_threads(1)
    lib, scans, exclude, bags = _read(args.root)
    refs = _baseline(reflib_v2, "refs").__get__(lib)
    templates = _baseline(forward_scoring, "retrieve_top_templates_pure_sim").__get__(lib)
    if args.profile:
        _profile(lib, scans, exclude, refs, templates, fused=args.profile == "combined")
    else:
        _compare(lib, scans, exclude, refs, templates)
        _guided(args.root, lib, bags[6::12], exclude, refs)
    print("usage", process(), flush=True)


if __name__ == "__main__":
    main()
