"""Direct acquisition input for the v31 compiled three-domain scoring path."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.compile_cache import grant
from casmi.cuda_graph import use_expandable_segments
from casmi.forward import serve_scorer as engine
from casmi.molstore import Heavy3CutMolStore, mol_cache
from scripts.v34 import slate_inputs
from scripts.v35 import common_forward as tape
from scripts.v35.common_forward import checked, require

PAIR_BUDGET = 1_536_000
MAX_INSTANCES = 4096
THREADS = min(4, grant())


class ProfiledStore(Heavy3CutMolStore):
    """The packer prefetches one batch ahead. Record timings without device barriers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefetch = []

    def read_ahead(self, *args, **kwargs):
        self.prefetch.append(perf_counter())
        i = len(self.prefetch)
        if i in (1, 3, 11) or i % 20 == 0:
            print(dict(prefetch=i, since_first_s=self.prefetch[-1] - self.prefetch[0]), flush=True)
        return super().read_ahead(*args, **kwargs)


def scans(table, scan_owner, n):
    """Apply the v31 acquisition rules before native filtering. Keep source scan ids."""
    groups = [[] for _ in range(n)]
    mapped = [[] for _ in range(n)]
    for i, (q, row) in enumerate(zip(scan_owner, table.iter_rows(named=True), strict=True)):
        energy = np.asarray(row["collision_energy_ev"] or (), np.float32)
        record = engine.ServeScanRecord(
            mz=np.asarray(row["ms2_mzs"], np.float64),
            intensity=np.asarray(row["ms2_normalized_intensities"], np.float32),
            precursor_mz=float(row["precursor_mz"]),
            adduct=row["adduct"],
            ce=tuple(float(x) for x in energy if np.isfinite(x) and x > 0),
            domain=row["instrument_type"],
        )
        require(engine.try_normalize_adduct_alias(record.adduct) is not None, "unparsed native adduct")
        groups[q].append(record)
        mapped[q].append(i)
    return groups, np.concatenate(mapped).astype(np.int64)


def prepare():
    checked(Path(engine.__file__), tape.SCORER_SHA)
    checked(tape.CHECKPOINT, tape.CKPT_SHA)
    config = json.loads(checked(tape.CHECKPOINT.with_name("config.json"), tape.CONFIG_SHA).read_bytes())
    d, data = slate_inputs.load(tape.PROJECTION)
    receipt = json.loads((slate_inputs.ROOT / "receipt.json").read_bytes())
    require(receipt["slots"] == tape.SLOTS, "changed Direct axis")
    raw = pl.read_parquet(
        checked(tape.RAW, tape.RAW_SHA),
        columns=[
            "precursor_mz",
            "collision_energy_ev",
            "instrument_type",
            "adduct",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    require(np.array_equal(data.precursor_mz, raw["precursor_mz"].to_numpy()), "changed scan axis")
    groups, mapped = scans(raw, d["scan_owner"], len(d["start"]))
    require(len(mapped) == 2053 and len(groups) == 845 and all(groups), "incomplete native inputs")
    require(len(d["rows"]) == len(d["slot_instance"]) == 84107, "repeated or missing keys")
    cache = mol_cache()
    require(cache.root.name == receipt["store"] and (d["rows"] >= 0).all(), "graph store drift")
    store = ProfiledStore(cache, max_cache_bytes=384 << 20, persistent=True)
    require((store.status[d["rows"]] != 2).all(), "unsupported graph")
    return d, store, groups, mapped, tuple(config["adducts"])


def host_profile():
    t0 = perf_counter()
    d, store, groups, mapped, vocab = prepare()
    sp, kept = engine._pack_scan_records([s for g in groups for s in g], vocab, max_peaks=tape.PEAKS)
    t1 = perf_counter()
    print(
        dict(prepare=t1 - t0, kept=int(kept.sum()), ions=len(sp.w), domains=np.bincount(sp.domain_id)),
        flush=True,
    )
    require(kept.all(), "empty native scans")
    order = np.argsort(d["mol_rows"], kind="stable")
    key = np.repeat(order, np.diff(d["slot_off"])[order])
    output = np.argsort(np.repeat(np.argsort(order), np.diff(d["slot_off"])), kind="stable")
    indices = d["slot_instance"][output]
    require(np.array_equal(d["mol_rows"][key], d["rows"][indices]), "native order drift")
    mol = d["rows"][indices]
    spec = np.argsort(mapped)[d["scan_ids"][indices]]
    n_heavy = store.precompute_rows(mol, threads=THREADS)
    t2 = perf_counter()
    counts = store.group_sizes("frag_off", mol)
    plans = []
    start = pairs = 0
    for end, cost in enumerate(counts):
        if end > start and (pairs + cost > PAIR_BUDGET or end - start >= MAX_INSTANCES):
            plans.append((start, end))
            start = end
            pairs = 0
        pairs += cost
    plans.append((start, len(mol)))
    planned = [
        engine._plan_ragged_chunk(
            store.atom_off,
            store.bond_off,
            store.formula_off,
            store.frag_off,
            sp.off,
            mol,
            spec,
            a,
            b,
            row_len=256,
            chunk_len=128,
            ms=store,
        )
        for a, b in plans
    ]
    shape = engine._static_shape_for_plans(planned, use_isotope_envelope=False, snap=True)
    layout, size = shape.layout()
    buf = np.empty(size, np.uint8)
    t3 = perf_counter()
    for p in planned:
        engine._fill_ragged_batch_into(buf, layout, store, sp, p, gather_threads=THREADS)
    t4 = perf_counter()
    print(
        json.dumps(
            dict(
                heavy=n_heavy,
                prepare=t1 - t0,
                warm=t2 - t1,
                plan=t3 - t2,
                fill=t4 - t3,
                batches=len(plans),
                shape=asdict(shape),
                bytes=size,
                totals={
                    k: sum(getattr(p, k) for p in planned)
                    for k in ("atoms", "formulas", "frags", "item_rows", "pairs", "peaks")
                },
                process=usage.process(),
            )
        ),
        flush=True,
    )


def issue():
    require(not tape.ROOT.exists(), "a v8 export already exists")
    use_expandable_segments()
    t0 = perf_counter()
    d, store, groups, mapped, vocab = prepare()
    device = torch.device("cuda")
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires CUDA BF16")
    model, _, adducts = engine.load_native_forward_v5(tape.CHECKPOINT, device=device)
    require(vocab == adducts and not model.training, "mismatched v8 model")
    t1 = perf_counter()
    print(dict(start_scoring=t1 - t0, instances=len(d["rows"])), flush=True)
    total, stats = engine.score_bags_forward_v5(
        model,
        adducts,
        store,
        d["mol_rows"],
        d["owner"],
        groups,
        device=device,
        amp_dtype=torch.bfloat16,
        pair_budget=PAIR_BUDGET,
        max_inst_per_batch=MAX_INSTANCES,
        max_peaks=tape.PEAKS,
        workers=THREADS,
        return_per_peak=True,
        use_domain_em=True,
        use_compile=True,
    )
    torch.cuda.synchronize(device)
    t2 = perf_counter()
    runtime = {
        k: stats[k]
        for k in (
            "wall_s",
            "n_cands",
            "n_scored",
            "n_inst",
            "n_batches",
            "fp32_fallbacks",
            "n_bisections",
            "edge_overflow",
            "hit_overflow",
            "pair_budget",
            "max_inst_per_batch",
        )
    }
    runtime.update(
        start=t1 - t0,
        forward=t2 - t1,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        prefetch_intervals=np.diff(store.prefetch).tolist(),
    )
    print(json.dumps(runtime), flush=True)
    require(stats["n_inst"] == 84107 and stats["n_scored"] == 34615, "incomplete v8 output")
    require(len(stats["domain_posteriors"]) == 845, "incomplete v8 posterior")
    is_mh = np.empty(len(mapped), bool)
    is_mh[mapped] = [
        engine.normalize_adduct_alias(s.adduct) in ("[M+H]+", "[M-H]-") for group in groups for s in group
    ]
    arrays, sp = tape.align(d, mapped, total, stats, is_mh)
    require(len(arrays["obs"]) == 11316076 and len(sp.mz) == 276412, "p256 geometry drift")
    out = tape.ROOT
    with TemporaryDirectory(dir=out.parent, prefix=out.name + ".") as temp:
        root = Path(temp)
        for k, values in arrays.items():
            np.save(root / f"{k}.npy", values, allow_pickle=False)
        sp.save(root / "spectra")
        hashes = {str(f.relative_to(root)): slate_inputs.sha(f) for f in sorted(root.rglob("*.npy"))}
        runtime.update(export=perf_counter() - t2)
        meta = dict(
            **tape.CONTRACT,
            store=store.root.name,
            sources={
                Path(f).name: slate_inputs.sha(Path(f))
                for f in (__file__, tape.__file__, slate_inputs.__file__)
            },
            shape=asdict(stats["ragged_shape"]),
            files=hashes,
            runtime=runtime,
            process=usage.process(),
        )
        receipt = root / "receipt.json"
        receipt.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n")
        pin = slate_inputs.sha(receipt)
        root.rename(out)
    print(dict(receipt=pin, published=perf_counter() - t0, process=usage.process()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["host", "issue"])
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.stage == "issue":
            issue()
        else:
            host_profile()
    print(scope.report())
