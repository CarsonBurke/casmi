"""CPU-only ABBA timing of masked DB windows on signed fold-1 training inputs."""

from __future__ import annotations

import argparse
import copy
import cProfile
import hashlib
import json
import pstats
import subprocess
import sys
import time
import types
from pathlib import Path

import torch

from casmi.physics.precursor_iso_ppm import measure_bag_precursor_isotopes
from casmi.retrieval.precursor_hypotheses import CuratedPriors
from casmi.retrieval.spec2fp_window import Spec2FPv4WindowScorer
from casmi.usage import process
from casmi.v32.input import bag_iso_scans
from scripts.v33.profile_stage_keys import _read, _retrieve
from scripts.v33.profile_training_export import ROOT, SPEC
from scripts.v33.training_slates import _check_hash

BASE = "6ea2fd4b5"


def _baseline(store, curated):
    # Run both revisions on the very same mapped columns and mask.
    for path, name in [
        ("retrieval/precursor_hypotheses.py", "_db_base_hyp"),
        ("v32/retrieval.py", "_db_base"),
    ]:
        src = subprocess.check_output(["git", "show", f"{BASE}:src/casmi/{path}"], text=True)
        src = src.replace("from casmi.retrieval.precursor_hypotheses import (", "from _db_base_hyp import (")
        module = types.ModuleType(name)
        sys.modules[name] = module
        module.__file__ = str(Path("src/casmi", path).resolve())
        exec(compile(src, module.__file__, "exec"), vars(module))
    db, priors = copy.copy(store), copy.copy(curated)
    db.__class__ = module.WholeDBRetriever
    priors.prior_by_ik14_bytes = curated.prior_by_ik14_bytes._lookup
    return db, priors


def _compare(bags, variants, scorer=None):
    encs = scorer.encode_clean_bags(bags) if scorer else [None] * len(bags)
    expected = []
    for variant in "ABBA":
        store, curated = variants[variant]
        wall, cpu, n = 0.0, 0.0, 0
        digests = []
        for i, (bag, enc) in enumerate(zip(bags, encs, strict=True)):
            top = []
            t, c = time.perf_counter(), time.process_time()
            iso = bag_iso_scans(bag)
            obs = measure_bag_precursor_isotopes(iso) if iso else None
            rows = store.retrieve(
                bag,
                curated=curated,
                iso_obs=obs,
                top_formulas_out=top,
                spec2fp_scorer=scorer,
                spec2fp_enc=enc,
            )
            wall += time.perf_counter() - t
            cpu += time.process_time() - c
            n += len(rows)
            raw = json.dumps([top, rows], sort_keys=True, default=lambda x: x.item())
            digests.append(hashlib.sha256(raw.encode()).digest())
            if expected and digests[-1] != expected[i]:
                raise AssertionError(f"Changed rows or formulas for bag {i}, variant {variant}")
        expected = digests
        print(
            dict(
                arm=variant,
                n=len(bags),
                scored=scorer is not None,
                rows=n,
                wall_s=wall,
                cpu_s=cpu,
                sha256=hashlib.sha256(b"".join(digests)).hexdigest(),
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(1)
    bags, store, curated, _ = _read(root)
    baseline = _baseline(store, curated)
    _retrieve(*baseline, bags[0])
    print("warm", process(), flush=True)
    if args.profile:
        with cProfile.Profile() as profile:
            for bag in bags[1::3]:
                _retrieve(*baseline, bag)
        pstats.Stats(profile).strip_dirs().sort_stats("tottime").print_stats(42)
    else:
        t = time.perf_counter()
        index = CuratedPriors(curated.prior_by_ik14)
        print("build_including_dict_s", time.perf_counter() - t, len(index), index._bits.nbytes, flush=True)
        del index
        variants = dict(A=baseline, B=(store, curated))
        _compare(bags, variants)
        _check_hash(root / SPEC, json.loads((root / ROOT / "plan.json").read_text())["spec2fp_sha256"])
        scorer = Spec2FPv4WindowScorer.from_checkpoint(root / SPEC, device="cpu")
        scorer.warmup_numba()
        _compare(bags[6::12], variants, scorer)
    print("end", process())


if __name__ == "__main__":
    main()
