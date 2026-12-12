"""Read-only CPU benchmark of stage-one exact key resolution on fold-1 training drawings."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.cache import KeyIndex
from casmi.chem import MetricKeys, metric_key
from casmi.physics.precursor_iso_ppm import measure_bag_precursor_isotopes
from casmi.usage import process
from casmi.v32.input import bag_iso_scans, cached_metric_key_fn, load_test_bags
from casmi.v32.retrieval import CuratedCatalogue, WholeDBRetriever
from casmi.v33.serve_pipeline import _assemble_v33_stage1
from scripts.kaggle.run_v33_serve import _read_catalogue_exclusions, catalogue_input_hashes
from scripts.v33.profile_training_export import PLAN, SAMPLE
from scripts.v33.training_slates import _check_hash


def _read(root: Path):
    data = root / "data"
    inputs = data / "tmp/v33_training_slates_20261211/inputs"
    dataset = data / "tmp/v33_joint_stage_20261211/dataset"
    db = data / "e2s/isomers"
    _check_hash(inputs.parent / "plan.json", PLAN)
    _check_hash(inputs.parent / "cost_sample.json", SAMPLE)
    design = json.loads((inputs.parent / "cost_sample.json").read_text())
    _check_hash(
        inputs / "catalogue.json",
        json.loads((inputs.parent / "plan.json").read_text())["provenance"]["catalogue_exclusions_sha256"],
    )
    test = inputs / "test.parquet"
    prior, missing = dataset / "curated_prior_v2.parquet", dataset / "curated_missing_structures_v2.parquet"
    masks, _ = _read_catalogue_exclusions(
        inputs / "catalogue.json",
        catalogue_input_hashes(test, inputs / "references.json", db, prior, missing, dataset / "reflib_v2"),
    )
    store = WholeDBRetriever.load(db, a1_priors_path=dataset / "a1_priors_u8.npy")
    store = store.without_rows(masks["isomer_rows"])
    curated = CuratedCatalogue.load(
        prior,
        missing,
        exclude_prior_rows=masks["curated_prior_rows"],
        exclude_missing_rows=masks["curated_missing_rows"],
    )
    all_bags = load_test_bags(test)
    inputs = [all_bags[i] for i in design["positions"]]
    assert len(all_bags) == 6810 and len(inputs) == 96
    shard = data / "tmp/v33_joint_bags_20261211/pretrain_25k_fold1_only/train/bags_shard_0000.pt"
    previous = torch.load(shard, map_location="cpu", weights_only=False)["bag_meta"]
    recorded = [
        [s.strip() for s, gen in zip(m["smiles"], m["is_c3"], strict=True) if not gen] for m in previous
    ]
    assert len(recorded) == 512
    return inputs, store, curated, recorded


def _retrieve(store, curated, bag):
    iso = bag_iso_scans(bag)
    obs = measure_bag_precursor_isotopes(iso) if iso else None
    return store.retrieve(bag, curated=curated, iso_obs=obs)


def _coverage(shards):
    cache = MetricKeys()
    index = KeyIndex(cache.root)
    n, arrays = index.open(cache.generation())
    assert n > 0
    values = np.memmap(cache.root / "key.bin", cache.DTYPE, "r", shape=(n,))
    print("prefix", n, flush=True)
    for name, lists in shards.items():
        slots = [s for seq in lists for s in seq]
        smiles = list(dict.fromkeys(slots))
        t = time.perf_counter()
        positions, rows = index.lookup(arrays, smiles)
        nonempty = np.count_nonzero(values[rows])
        print(
            name,
            json.dumps(
                dict(
                    queries=len(lists),
                    slots=len(slots),
                    unique=len(smiles),
                    hit=len(positions),
                    valid=int(nonempty),
                    index_s=time.perf_counter() - t,
                    digest=hashlib.sha256("\0".join(slots).encode()).hexdigest(),
                )
            ),
            flush=True,
        )


def _baseline():
    """Original cached_metric_key_fn from 5b160c113, exposing the memo for call counts."""
    cache: dict[str, str | None] = {}

    def _lookup(smi: str) -> str | None:
        s = (smi or "").strip()
        if not s:
            return None
        if s not in cache:
            cache[s] = metric_key(s)
        return cache[s]

    return _lookup, cache


def _timings(name, batch, store, curated):
    digest = None
    for which in "ABBA":
        start, cpu = time.perf_counter(), time.process_time()
        if which == "A":
            lookup, memo = _baseline()
        else:
            lookup = cached_metric_key_fn()
            memo = lookup._memo
        opened = time.perf_counter() - start
        outputs, per_query = [], []
        for item in batch:
            t = time.perf_counter()
            if name == "masked":
                result = _assemble_v33_stage1(
                    item,
                    curated=curated,
                    retriever=store,
                    mk_fn=lookup,
                    use_c3_analog_delta_m=False,
                )
                outputs.append(result["cands"])
            else:
                if which == "B":
                    lookup.prefetch(item)
                outputs.append([lookup(s) for s in item])
            per_query.append(time.perf_counter() - t)
        wall, process_s = time.perf_counter() - start, time.process_time() - cpu
        encoded = json.dumps(outputs, sort_keys=True, default=lambda x: x.item()).encode()
        current = hashlib.sha256(encoded).hexdigest()
        print(
            name,
            which,
            json.dumps(
                dict(
                    queries=len(batch),
                    slots=sum(map(len, outputs)),
                    exact=len(memo),
                    digest=current,
                    open_s=opened,
                    wall_s=wall,
                    cpu_s=process_s,
                    query_s=per_query,
                )
            ),
            flush=True,
        )
        if digest is not None and current != digest:
            raise ValueError("Ordered stage-one outputs differ")
        digest = current
        del lookup, memo, outputs


def _io_probes(live):
    # No eviction or process-global hint changes. Each arm owns its own mappings.
    indexed = set()
    for block, first in enumerate(("random", "normal", "normal", "random")):
        ref = None
        for hint in (first, "normal" if first == "random" else "random"):
            lookup = cached_metric_key_fn()
            advice = mmap.MADV_RANDOM if hint == "random" else mmap.MADV_NORMAL
            for array in (*lookup._arrays.values(), lookup._values):
                array._mmap.madvise(advice)
            t, cpu = time.perf_counter(), time.process_time()
            for batch in live[24 * block : 24 * (block + 1)]:
                lookup.prefetch(batch)
            wall, used = time.perf_counter() - t, time.process_time() - cpu
            digest = hashlib.sha256(json.dumps(lookup._hits, sort_keys=True).encode()).hexdigest()
            if ref is not None and digest != ref:
                raise ValueError("Hint changed key hits")
            ref = digest
            indexed.update(lookup._hits)
            print("probe", block, hint, wall, used, len(lookup._hits), digest[:16], process(), flush=True)
            del lookup, array
    cache = MetricKeys()
    n, _ = KeyIndex(cache.root).open(cache.generation())
    tail = [p for p in cache.index_parts() if int(p.stem) >= n]
    misses = {s for batch in live for s in batch} - indexed
    if tail:
        start = time.perf_counter()
        wanted = pl.DataFrame({"smiles": list(misses)}).lazy()
        hit = pl.scan_parquet(tail).join(wanted, on="smiles", how="semi").collect(engine="streaming")
        print(
            "tail", len(tail), n, len(misses), hit.height, time.perf_counter() - start, process(), flush=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Repository with the registered training inputs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timings", action="store_true")
    mode.add_argument("--expanded", action="store_true")
    mode.add_argument("--io", action="store_true")
    args = parser.parse_args()
    inputs, store, curated, recorded = _read(args.root)
    print("loaded", process(), flush=True)
    if args.timings or args.expanded:
        _timings("masked", inputs[3::6] if args.expanded else inputs[6::12], store, curated)
        _timings("prior", recorded[16::32] if args.expanded else recorded[32::64], store, curated)
        print("complete", process(), flush=True)
        return
    elapsed, live = [], []
    for bag in inputs:
        t = time.perf_counter()
        rows = _retrieve(store, curated, bag)
        elapsed.append(time.perf_counter() - t)
        live.append([r["smiles"].strip() for r in rows])
    print(
        "retrieve",
        dict(
            cold_s=elapsed[0],
            warm_s=sum(elapsed[1:]),
            p50_s=np.median(elapsed[1:]),
            p90_s=np.quantile(elapsed[1:], 0.90),
        ),
        process(),
        flush=True,
    )
    if args.io:
        _io_probes(live)
    else:
        _coverage(dict(masked=live, prior=recorded))
    print("complete", process(), flush=True)


if __name__ == "__main__":
    main()
