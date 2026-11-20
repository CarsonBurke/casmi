"""Score every actual acquisition of each candidate drawing in the frozen W1 eval lists.

prepare uses the registered graph and shared fragment stores. gpu runs the same f0 bf16 CUDA
graphs and per-shape batches as the original fread. It reads registered fragments and reuses
acquisition and peak-noise encodings across candidates. finish publishes one full-bag sum per
(qid,drawing_id), null if any acquisition is absent. Score units match fread.finish.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

WORK = Path(__file__).resolve().parents[2]
MAIN = (WORK / "data").resolve().parent
BASIN = MAIN / "data/tmp/basin_20261119"
SNAP = BASIN / "snap/src"
BASE = MAIN / "data/tmp/toys_20261119/astra/challenge_f0_placement"
OUT = BASE / "scoring"
RUN = MAIN / "runs/one/forward/f0/step4737"
CHECKPOINT = "ade3f2e6a8b3c2e3d7491496bea0b04353027cc58c554c66e313a7c55a7dfb35"
STEP = 4737
DYNAMO_ATOMS = (24, 40)  # Full paired parity passed with shifted lookup extents.
COLS = ["qid", "drawing_id"]
# Inherited when a forkserver child imports __mp_main__.
GPU = "gpu" in sys.argv
if GPU:
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(MAIN / "data/cache/torchinductor_f0_step4737"))
sys.path.insert(0, str(SNAP if GPU else MAIN / "src"))
import casmi  # noqa: E402

if not GPU:
    casmi.__path__.append(str(SNAP / "casmi"))

from casmi.one import fdata, fread  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.e2s.kpack import PackedSpectra  # noqa: E402


def write_json(path, values):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, indent=1) + "\n")
    temp.replace(path)
    print(json.dumps(values, indent=1), flush=True)


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def pair_keys(rows, specs):
    return (np.asarray(rows, np.int64) << 32) | np.asarray(specs, np.int64)


def acquisition_matches(new, old, ids):
    """Both packs must carry exactly the inputs the original read saw for reusable instances."""
    for field in (
        "adduct_id",
        "lib_id",
        "domain_id",
        "ce",
        "precursor_mz",
        "charge",
        "carrier_mass",
        "carrier_h",
    ):
        if not np.array_equal(getattr(new, field)[ids], getattr(old, field)[ids], equal_nan=True):
            raise ValueError(f"changed packed {field}")
    for s in ids:
        x, y = slice(*new.off[s : s + 2]), slice(*old.off[s : s + 2])
        for a, b in ((new.mz[x], old.mz[y]), (new.w[x], old.w[y])):
            if not np.array_equal(a, b):
                raise ValueError(f"changed peak or weight in corpus row {s}")


def archive_ll(keys, packed, ids):
    """Only the native, frozen, exact-drawing/read archives. Other lib/weight variants are controls."""
    old_run = RUN.parent
    sources = [
        BASIN / "fread_eval400",
        old_run / "holdout_bucket",
        old_run / "holdout_fill",
        BASIN / "l2/fread",
    ]
    ll = np.full(len(keys), np.nan, np.float32)
    report = {}
    for path in sources:
        old = PackedSpectra.load(path / "spectra")
        overlap = ids[old.kept[ids]]
        record = report[str(path.relative_to(MAIN))] = {"spectra": len(overlap), "instances": 0}
        if not len(overlap):
            continue
        acquisition_matches(packed, old, overlap)
        doc = json.loads((path / "scores/f.json").read_text())
        assert doc["step"] == STEP and doc["weights"] == "EMA of last.pt"
        # The eval400 and fill records bind the explicitly frozen step directory; the original
        # holdout run binds its prior last.pt through step/recipe, and has no W1 acquisition.
        assert Path(doc["run"]).name == "step4737"
        with np.load(path / "instances.npz") as d:
            archive = pair_keys(d["row"], d["spec"])
        assert np.all(archive[1:] > archive[:-1])
        at = np.minimum(np.searchsorted(archive, keys), len(archive) - 1)
        pos = np.flatnonzero((archive[at] == keys) & np.isnan(ll))
        for shard in sorted(path.glob("ll_*.npz")):
            n = int(shard.stem.split("_")[1])
            read = json.loads((path / f"read_{n}.json").read_text())
            assert read["step"] == STEP
            with np.load(shard) as d:
                matched = pos[d["mine"][at[pos]]]
                ll[matched] = d["ll"][at[matched]]
        record["instances"] = int(np.isfinite(ll[pos]).sum())
    return ll, report


def input_paths(manifest):
    official = MAIN / "data/eval_lists/v1"
    for path in (manifest, official):
        if all((path / f).exists() for f in ("structures.parquet", "rows.parquet", "queries.parquet")):
            return {k: path / f"{k}.parquet" for k in ("structures", "rows", "queries")}
    return {k: manifest / f"{k}_stage.tmp.parquet" for k in ("structures", "rows", "queries")} | {
        "sids": manifest / "sids_remainder.tmp.parquet"
    }


def read_tables(manifest):
    files = input_paths(manifest)
    structs = pl.read_parquet(files["structures"], columns=["drawing_id", "smiles", "sid"])
    if "sids" in files:
        sids = pl.read_parquet(files["sids"], columns=["drawing_id", "sid"])
        assert structs["drawing_id"].equals(sids["drawing_id"])
        structs = structs.with_columns(sids["sid"])
    structs = structs.sort("drawing_id")
    rows = pl.read_parquet(files["rows"], columns=COLS).unique().sort(COLS)
    q = pl.read_parquet(files["queries"], columns=["qid", "spectra"]).sort("qid")
    assert structs["drawing_id"].n_unique() == len(structs)
    reference = pl.read_parquet(MAIN / "data/splits/queries.parquet", columns=["spectra"]).with_row_index(
        "qid"
    )
    assert q.cast(reference.schema).equals(reference)
    return structs, rows, q


def binding(structures, rows, q):
    """Exact row membership, mapping, and acquisition bags, independent of postscoring labels."""
    ordered = (
        structures["drawing_id"],
        structures["sid"].fill_null(-1),
        rows["qid"],
        rows["drawing_id"],
        q["qid"],
        q["spectra"].list.len(),
        q["spectra"].explode(),
    )
    h = hashlib.sha256()
    for col in ordered:
        a = np.asarray(col, np.int64)
        h.update(np.asarray([len(a)], np.int64).tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def inventory(manifest):
    from casmi.molstore import mol_cache

    q = pl.read_parquet(manifest / "queries_stage.tmp.parquet", columns=["qid", "spectra"])
    rows = pl.read_parquet(manifest / "rows_stage.tmp.parquet", columns=COLS + ["source", "admitted50"])
    struct = pl.read_parquet(manifest / "structures_stage.tmp.parquet")
    cache = mol_cache()
    hit = cache.found(struct["smiles"]).rename({"row": "mrow"})
    frag = (
        struct.select("drawing_id", "smiles")
        .join(hit, on="smiles", how="left", validate="1:1")
        .drop("smiles")
    )
    frag.write_parquet(OUT / "fragment_existing.parquet")
    pairs = (
        rows.select(COLS)
        .unique()
        .join(q, on="qid", validate="m:1")
        .select("drawing_id", "spectra")
        .explode("spectra", empty_as_null=False)
    )
    graphs = np.unique(pair_keys(pairs["drawing_id"], pairs["spectra"]))
    return {
        "list_rows": len(rows),
        "query_drawings": rows.select(COLS).unique().height,
        "drawing_views": len(graphs),
        "unique_drawings": len(struct),
        "fragment_store_existing": len(hit),
        "fragment_store_absent": len(struct) - len(hit),
        "draw_sids_pending": struct["sid"].null_count(),
        "native_spectra": q["spectra"].explode().n_unique(),
        "cache_bytes_at_inventory": sum(f.stat().st_size for f in cache.root.glob("*.bin")),
        "cache_rows_at_inventory": len(cache),
    }


def prepare(manifest):
    import torch

    from casmi.e2s.kgroups import FWD_V2
    from casmi.forward.score import load_model
    from casmi.molstore import mol_cache
    from casmi.spectra import SpectrumStore
    from casmi.structure.graph import graph_cache

    assert file_sha(RUN / "last.pt") == CHECKPOINT
    structures, rows, q = read_tables(manifest)
    struct = structures.filter(pl.col("sid").is_not_null() & (pl.col("sid") >= 0)).unique("sid")
    g = graph_cache()
    sids = struct["sid"].to_numpy()
    ok = fread.graph_supported(g.columns(), sids)
    eligible = struct.filter(pl.Series(ok))
    ids = q["spectra"].explode().unique().sort().to_numpy()
    _, cfg = load_model(FWD_V2, torch.device("cpu"))
    packed = PackedSpectra.build(SpectrumStore(), ids, max_peaks=cfg.max_peaks, power=cfg.intensity_power)
    packed.check(ids)
    # fdata reconstructs intensity from normalized w**2 before computing its own peak features.
    # Cache those exact float32 features at the same offsets as their m/z, once per acquisition.
    spectra = fdata.Spectra(packed)
    packed.feat = np.concatenate([fdata.spectrum(spectra, int(i)).feat for i in ids])
    packed.save(OUT / "spectra")
    t = rows.join(structures.select("drawing_id", "sid"), on="drawing_id", how="left", validate="m:1")
    t = t.join(eligible.select("sid"), on="sid", how="semi").join(q, on="qid", validate="m:1")
    inst = t.select("sid", "spectra").explode("spectra", empty_as_null=False)
    keys = np.unique(pair_keys(inst["sid"], inst["spectra"]))
    del t, inst
    ll, reuse = archive_ll(keys, packed, ids)
    reused = np.flatnonzero(np.isfinite(ll))
    control = reused[np.linspace(0, len(reused) - 1, min(128, len(reused)), dtype=np.int64)]
    measure = ~np.isfinite(ll)
    measure[control] = True
    pos = np.flatnonzero(measure)
    todo_sid = keys[pos] >> 32
    need = eligible.filter(pl.col("sid").is_in(pl.Series(np.unique(todo_sid)).implode())).sort("sid")
    fragments = mol_cache()
    assert fragments.root.name == "molstore_k3_f8192_b370d7adc364"
    # One lookup of the shared index, it appends only absent drawn-graph records under its lock.
    n_before = len(fragments)
    existing = pl.read_parquet(OUT / "fragment_existing.parquet")
    need = need.join(existing, on="drawing_id", how="left", validate="1:1", maintain_order="left")
    mrow = need["mrow"].fill_null(-1).to_numpy().copy()
    absent = mrow < 0
    if absent.any():
        mrow[absent] = fragments.rows(need["smiles"].filter(pl.Series(absent)), workers=4, chunk=256)
    m_for_inst = mrow[np.searchsorted(need["sid"].to_numpy(), todo_sid)]
    order = np.lexsort((keys[pos] & 0xFFFFFFFF, m_for_inst))
    pos = pos[order]
    np.savez(OUT / "instances.npz", row=m_for_inst[order], spec=keys[pos] & 0xFFFFFFFF)
    np.savez(OUT / "assignment.npz", keys=keys, archive=ll, pos=pos, control=control)
    n_after = len(fragments)
    # All acquisitions of a graph follow the graph into the same slice. Stratify real chunks by
    # atom bucket, existing/new fragment rows and graph prevalence in candidate sources.
    source = (
        pl.read_parquet(input_paths(manifest)["rows"], columns=["drawing_id", "source"])
        .group_by("drawing_id")
        .agg(listed=(pl.col("source") == "listed").any(), written=(pl.col("source") == "written").any())
    )
    flags = (
        need.select("drawing_id")
        .join(source, on="drawing_id", how="left", maintain_order="left")
        .select((pl.col("listed").cast(pl.UInt8) + 2 * pl.col("written").cast(pl.UInt8)).alias("v"))["v"]
        .to_numpy()
    )
    by_mid = np.argsort(mrow)
    np.savez(OUT / "origins.npz", mrow=mrow[by_mid], origin=flags[by_mid], existing=~absent[by_mid])
    goff = np.asarray(g.columns()["atom_off"])
    wanted = need["sid"].to_numpy()
    nat = goff[wanted + 1] - goff[wanted]
    return {
        "checkpoint": CHECKPOINT,
        "step": STEP,
        "manifest": str(manifest.resolve()),
        "binding_sha256": binding(structures, rows, q),
        "queries": len(q),
        "bags_with_rows": rows["qid"].n_unique(),
        "spectra": len(ids),
        "max_views": int(q["spectra"].list.len().max()),
        "drawings": len(structures),
        "valid_distinct_sids": len(struct),
        "supported_sids": len(eligible),
        "query_drawings": len(rows),
        "instances": len(keys),
        "reused": len(reused),
        "archive_sources": reuse,
        "verify_instances": len(control),
        "gpu_instances": len(pos),
        "gpu_graphs": len(need),
        "molstore_rows_before": n_before,
        "molstore_rows_after": n_after,
        "needed_missing_fragment_records": int(absent.sum()),
        "gpu_bucket_molecules": np.bincount(
            np.searchsorted([s.atoms for s in fdata.SHAPES], nat), minlength=len(fdata.SHAPES)
        ).tolist(),
    }


class SortedRecords:
    """Shared fragment columns in the exact stable mass order of the original packed reader."""

    def __init__(self, store):
        self.store = store
        self.status = store.status
        self.atoms = store.atoms
        self.bond_arrays = store.bond_arrays
        self.cached_row = -1

    def sort_table(self, row):
        if row != self.cached_row:
            formulas, mass = self.store.formula_table(row)
            order = np.argsort(mass, kind="stable")
            rank = np.empty(len(order), np.int32)
            rank[order] = np.arange(len(order))
            self.rank = rank
            self.formulas, self.mass = formulas[order], mass[order]
            self.cached_row = row

    def formula_table(self, row):
        self.sort_table(row)
        return self.formulas, self.mass

    def fragments(self, row):
        self.sort_table(row)
        lo, hi, cuts, bonds, formula = self.store.fragments(row)
        return lo, hi, cuts, bonds, self.rank[formula]


class CachedStream(fread.Stream):
    """Each shared fragment row enters once; a graph with many views can span multiple batches."""

    profile_batches = False
    cursor = None
    read_ahead_fragments = True

    def assigned_jobs(self, worker, workers):
        if self.cursor is None:
            yield from self.jobs[worker::workers]
            return
        while True:
            with self.cursor.get_lock():
                index = self.cursor.value
                if index == len(self.jobs):
                    return
                self.cursor.value += 1
            yield self.jobs[index]

    def _out(self, batch, slots):
        keys = batch.keys
        repeated = int(keys[0] == self.previous_tail) + sum(
            a == b for a, b in zip(keys[:-1], keys[1:], strict=True)
        )
        self.previous_tail = keys[-1]
        sections, self.sections = dict(self.sections), Counter()
        if self.profile:
            v = batch.v
            lens = v["frag_valid"].sum(axis=1)
            atoms = (v["element"] >= 0).sum(axis=1)
            selected = v["spec_row"][: batch.spectra]
            sections.update(
                real_atom_pairs=int((atoms**2).sum()),
                real_fragments=int(lens.sum()),
                real_instance_fragments=int(lens[selected].sum()),
                real_instance_formulas=int(v["u_n"][selected].sum()),
                real_peaks=int(v["peak_valid"].sum()),
            )
        return fread.Stream._out(batch, slots) | {
            "n_graphs": batch.rows,
            "repeated_graphs": repeated,
            "n_instances": len(slots),
            "n_edges": batch.edges,
            "sections": sections,
        }

    def __iter__(self):
        import torch

        from casmi.molstore import MolStore, mol_cache

        self.previous_tail = -1
        self.sections = Counter()
        self.profile = self.profile_batches or (
            "--shard" in sys.argv and sys.argv[sys.argv.index("--shard") + 1] == "0"
        )

        def timed(key, fn, *args):
            if not self.profile:
                return fn(*args)
            t = time.monotonic()
            result = fn(*args)
            self.sections[key] += time.monotonic() - t
            return result

        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        with np.load(self.out / "instances.npz") as d:
            rows, specs = d["row"], d["spec"]
        store = MolStore(mol_cache())
        records = SortedRecords(store)
        spectra = fdata.Spectra(PackedSpectra.load(self.out / "spectra"))
        features = np.asarray(spectra.packed.feat)

        @lru_cache(maxsize=8192)
        def view(s):
            sl = slice(*spectra.off[s : s + 2])
            return fdata.Spectrum(
                spectra.mz[sl],
                spectra.w[sl],
                features[sl],
                int(spectra.lib_id[s]),
                int(spectra.domain_id[s]),
                int(spectra.adduct_id[s]),
                spectra.ce[s],
                float(spectra.precursor_mz[s]),
                int(spectra.charge[s]),
                float(spectra.carrier_mass[s]),
                int(spectra.carrier_h[s]),
            )

        for k, inst in self.assigned_jobs(worker, workers):
            sh = fdata.SHAPES[k]
            urow, first = np.unique(rows[inst], return_index=True)
            # Sparse reads against the 478GB shared store should not pull large unrelated ranges.
            if self.read_ahead_fragments:
                timed("read_ahead_s", store.read_ahead, urow)
            batch, slots = timed("empty_buffer_s", fdata.Batch.empty, sh, self.wire), []
            for row, a, end in zip(urow, first, np.r_[first[1:], len(inst)], strict=True):
                rec = timed("record_s", fdata.record, records, int(row), sh.frags)
                if rec is None:
                    continue
                # W1 graphs can be shared by many queries; split for both the slot and edge budgets.
                while a < end:
                    stop = min(a + sh.spectra, end)
                    while not timed(
                        "match_and_pack_s",
                        batch.add,
                        int(row),
                        rec,
                        [view(int(s)) for s in specs[inst[a:stop]]],
                    ):
                        if batch.rows:
                            yield self._out(batch, slots)
                            batch, slots = timed("empty_buffer_s", fdata.Batch.empty, sh, self.wire), []
                        else:
                            if stop - a <= 1:
                                raise ValueError(
                                    f"fragment row {row}, spectrum {specs[inst[a]]} exceeds one batch"
                                )
                            stop = a + (stop - a) // 2
                    slots.extend(inst[a:stop].tolist())
                    a = stop
            if batch.rows:
                yield self._out(batch, slots)


def batch_loader(out, jobs, *, workers=4, profile=False, optimized=False, pin_memory=True, read_ahead=True):
    import multiprocessing as mp

    import torch

    stream = CachedStream(out, jobs, wire=True)
    stream.profile_batches = profile
    stream.read_ahead_fragments = read_ahead
    context = mp.get_context("forkserver")
    if optimized:
        # These imports do not touch CUDA. Load them once in the forkserver,
        # whose children then share the read-only pages.
        context.set_forkserver_preload(["torch", "numba", "polars", "casmi.molstore", "casmi.one.fdata"])
        stream.cursor = context.Value("q", 0)
    return torch.utils.data.DataLoader(
        stream,
        batch_size=None,
        num_workers=workers,
        pin_memory=pin_memory,
        prefetch_factor=2 if optimized else 4,
        multiprocessing_context=context,
        in_order=not optimized,
    )


def stratify(jobs, mrow):
    """A systematic 1/16 of real graph chunks in each shape / source / view-count / cache stratum."""
    with np.load(OUT / "origins.npz") as d:
        mids, origins, old = d["mrow"], d["origin"], d["existing"]
    groups = {}
    for i, (bucket, inst) in enumerate(jobs):
        unique = np.unique(mrow[inst])
        pos = np.searchsorted(mids, unique)
        org = np.bincount(origins[pos], minlength=4)
        strata = (
            bucket,
            int(np.argmax(org)),
            bool(old[pos].mean() >= 0.5),
            min(int(len(inst) / len(unique)), 4),
        )
        groups.setdefault(strata, []).append(i)
    chunks = np.zeros(len(jobs), bool)
    for group in groups.values():
        ix = min(7, len(group) // 2)
        chunks[np.asarray(group[ix::16])] = True
    return chunks


def cache_acquisition(model, corpus_ids):
    """F's acquisition vector and structure-independent peak noise, computed once at this step."""
    import torch

    path = OUT / "acquisition.pt"
    if path.exists():
        v = torch.load(path, map_location="cuda", weights_only=True)
        assert v["checkpoint"] == CHECKPOINT and np.array_equal(v["ids"].cpu().numpy(), corpus_ids)
        return v["cond"], v["noise"], False
    packed = PackedSpectra.load(OUT / "spectra")
    conds, noises = [], []
    fields = ("lib_id", "domain_id", "adduct_id", "charge", "ce", "precursor_mz")
    arrays = {k: np.asarray(getattr(packed, k)) for k in fields}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(corpus_ids), 256):
            group = corpus_ids[start : start + 256]
            lib, dom, ad, charge, ce, pmz = [torch.as_tensor(arrays[k][group], device="cuda") for k in fields]
            cond = model.f.acquisition(lib, dom, ad, (charge > 0).long(), ce, pmz.float())
            features = np.zeros((len(group), fdata.PEAKS, fdata.N_PEAK_FEATURES), np.float32)
            for j, idx in enumerate(group):
                a, b = packed.off[idx : idx + 2]
                features[j, : b - a] = packed.feat[a:b]
            noise = model.f.noise(torch.as_tensor(features, device="cuda"), cond)
            conds.append(cond)
            noises.append(noise)
    cond, noise = torch.cat(conds), torch.cat(noises)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "checkpoint": CHECKPOINT,
            "ids": torch.as_tensor(corpus_ids),
            "cond": cond.cpu(),
            "noise": noise.cpu(),
        },
        tmp,
    )
    tmp.replace(path)
    return cond, noise, True


def plan():
    from casmi.molstore import MolStore, mol_cache

    with np.load(OUT / "instances.npz") as d:
        mrow = d["row"]
    cache = MolStore(mol_cache())
    alljobs = fread.chunks(mrow, cache.atom_off)
    selected = stratify(alljobs, mrow)
    with np.load(OUT / "assignment.npz") as d:
        verify = np.isin(d["pos"], d["control"])
    selected |= np.asarray([verify[inst].any() for _, inst in alljobs])
    index = np.concatenate([inst for _, inst in alljobs]).astype(np.int32)
    off = np.r_[0, np.cumsum([len(inst) for _, inst in alljobs])]
    buckets = np.array([k for k, _ in alljobs], np.int8)
    n_graphs = np.array([np.unique(mrow[inst]).size for _, inst in alljobs])
    np.savez(OUT / "chunks.npz", index=index, offset=off, bucket=buckets, ng=n_graphs, profile=selected)
    results = {}
    for label, use in (("profile", selected), ("remainder", ~selected)):
        cost = {}
        for k, shape in enumerate(fdata.SHAPES):
            mask = use & (buckets == k)
            n_graphs_here, views = int(n_graphs[mask].sum()), int(np.diff(off)[mask].sum())
            cost[k] = {
                "distinct_graphs": n_graphs_here,
                "views": views,
                "chunks": int(mask.sum()),
                "static_batch_floor": int(np.ceil(max(n_graphs_here / shape.rows, views / shape.spectra))),
            }
        results[label] = cost
    assert int(n_graphs.sum()) == np.unique(mrow).size and index.size == mrow.size
    return results


def gpu(
    shard, shards, *, profile=False, aot=False, optimized_loader=True, dynamo=None, bucket=None, lookup_padding=0
):
    import torch
    from casmi.one.ftrain import cap_compile_pool

    from casmi.cuda_graph import GraphedForward, StaticBatch

    assert shards == 2, "profile then its entire disjoint remainder"
    assert shard in (0, 1)
    if shard == 1:
        assert (OUT / "read_0.json").exists()
    start = time.monotonic()
    p = json.loads((OUT / "prepare.json").read_text())
    assert p["step"] == STEP and p["checkpoint"] == CHECKPOINT and file_sha(RUN / "last.pt") == CHECKPOINT
    with np.load(OUT / "instances.npz") as d:
        mrow, specs = d["row"], d["spec"]
    n = len(mrow)
    mine = np.zeros(n, bool)
    jobs = []
    minimum = np.zeros((len(fdata.SHAPES), 2), np.int64)
    with np.load(OUT / "chunks.npz") as d:
        idx, off, bk, ng = d["index"], d["offset"], d["bucket"], d["ng"]
        for i in np.flatnonzero(d["profile"] == (shard == 0)):
            if bucket is not None and bk[i] != bucket:
                continue
            inst = idx[off[i] : off[i + 1]]
            jobs.append((int(bk[i]), inst))
            mine[inst] = True
            minimum[bk[i]] += [ng[i], len(inst)]
    cap_compile_pool()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    planned = time.monotonic()
    root = MAIN / "data/cache/torchinductor_f0_step4737/aoti"
    used = {k for k, _ in jobs}
    paths = {}
    if aot or dynamo is True or (dynamo is None and next(root.glob("*.ptd"), None) is not None):
        # The model stays pinned to SNAP. Only the executable loader comes from this checkout.
        casmi.__path__.append(str(WORK / "src/casmi"))
        from casmi.one.forward import ForwardConfig

        from casmi import f0_runtime

        cond_dim = ForwardConfig().d_cond
        paths = {
            k: f0_runtime.package_path(root, fdata.SHAPES[k], cond_dim, device=device).with_suffix(
                ".pt2" if aot else ".ptd"
            )
            for k in sorted(used)
            if aot or dynamo is True or fdata.SHAPES[k].atoms in DYNAMO_ATOMS
        }
        missing = [path for path in paths.values() if not path.is_file()]
        if (aot or dynamo is True) and missing:
            raise FileNotFoundError(f"build the missing f0 executables before profiling: {missing}")
        paths = {k: path for k, path in paths.items() if path.is_file()}
    legacy = used - paths.keys()
    resolved_backend = time.monotonic()
    loader = batch_loader(OUT, jobs, profile=profile, optimized=optimized_loader)
    batches = iter(loader) if optimized_loader else loader
    launched = time.monotonic()
    if paths and not legacy:
        model = f0_runtime.load_ema(RUN, device)
    else:
        model, saved = fread.load(RUN, device)
        assert saved["step"] == STEP
        del saved
    if profile:
        torch.cuda.synchronize()
    loaded = time.monotonic()
    # Cache all distinct acquisitions in one profile job; the second job loads precisely these rows.
    native = np.unique(specs)
    cond, noise, computed = cache_acquisition(model, native)
    if profile:
        torch.cuda.synchronize()
    acquired = time.monotonic()
    slot = torch.as_tensor(np.r_[np.searchsorted(native, specs), 0], device=device)

    functions, models = {}, {}
    if paths and not aot:
        package_model = model
        if legacy:
            # Use the same device storage with separate module bindings and gradient flags.
            shared = {id(p): torch.nn.Parameter(p.detach(), requires_grad=False) for p in model.parameters()}
            shared.update({id(b): b for b in model.buffers()})
            package_model = deepcopy(model, shared)
        package_model.f.acquisition = f0_runtime.Precomputed()
        package_model.f.noise = f0_runtime.Precomputed()
        package_slot, package_cond, package_noise = slot, cond, noise
        if lookup_padding:
            package_slot = torch.cat((slot, slot.new_zeros(lookup_padding)))
        tail = max(lookup_padding, 2 - len(cond))
        if tail:
            package_cond = torch.cat((cond, cond.new_zeros((tail, cond.shape[1]))))
            package_noise = torch.cat((noise, noise.new_zeros((tail, noise.shape[1]))))
        # Preserve the serialized guard's metadata on detached, no-grad inputs.
        package_cond = package_cond.detach().requires_grad_()
        package_noise = package_noise.detach().requires_grad_()
        for k, path in paths.items():
            functions[k] = f0_runtime.load_dynamo(path, package_model, package_slot, package_cond, package_noise)
            models[k] = package_model
    elif paths:
        if cond.shape[1] != cond_dim or cond.dtype != torch.float32 or noise.dtype != torch.float32:
            raise ValueError("cached acquisition or noise tensors disagree with the f0 executable signature")

        def acquisition(wire):
            ids = slot[wire["slot"]]
            return cond[ids], noise[ids]

        for k, path in paths.items():
            functions[k] = f0_runtime.load_package(path, model, acquisition, device)
            models[k] = model

    if legacy:
        class Values(torch.nn.Module):
            def __init__(self, v):
                super().__init__()
                self.register_buffer("values", v, persistent=False)

            def forward(self, ids, *unused):
                return self.values[ids]

        model.f.acquisition, model.f.noise = Values(cond), Values(noise)

        # The pinned F code reads lib and peak_feat only in acquisition and noise.
        def forward(b):
            ids = slot[b["slot"]]
            b["lib"], b["peak_feat"] = ids, ids
            return model(b)

        def wire_forward(fn):
            return lambda wire: fn(fdata.on_device(wire))

        for k in legacy:
            functions[k] = wire_forward(torch.compile(forward, dynamic=False))
            models[k] = model
    pool = torch.cuda.graph_pool_handle()
    graphs = {
        k: GraphedForward(
            models[k],
            fn,
            StaticBatch(fdata.wire_of(fdata.SHAPES[k]), device),
            torch.bfloat16,
            pool=lambda: pool,
        )
        for k, fn in functions.items()
    }
    ll = torch.full((n + 1,), torch.nan, device=device)
    counts = [Counter() for _ in fdata.SHAPES]
    events = [[] for _ in fdata.SHAPES]
    ready = time.monotonic()
    first_input = None
    submitted = ready
    loader_wait = 0.0
    for b in batches:
        arrived = time.monotonic()
        loader_wait += arrived - submitted
        if first_input is None:
            first_input = arrived
            if paths and not aot:
                # Match the Torch thread count recorded by the serialized Dynamo guard.
                torch.set_num_threads(2)
        k = int(b["bucket"])
        c = counts[k]
        c.update({key: float(value) for key, value in b["sections"].items()})
        if not c["batches"]:
            print(f"bucket {k} starts at {time.monotonic() - start:.1f}s", flush=True)
        timed = c["batches"] >= 2 and (shard == 0 or c["batches"] % 32 == 0)
        if timed:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        clock = time.monotonic()
        out = graphs[k](b["buf"])
        at = graphs[k].batch.views["slot"]
        ll[torch.where(at >= 0, at, n)] = out["ll"].float()
        if timed:
            end.record()
            events[k].append((begin, end))
        if c["batches"] < 2:
            torch.cuda.synchronize()
            elapsed = time.monotonic() - clock
            c["first_two_s"] += elapsed
            if profile:
                c["first_call_s" if c["batches"] == 0 else "capture_s"] += elapsed
        c.update(
            batches=1,
            trunks=int(b["n_graphs"]),
            repeated_graphs=int(b["repeated_graphs"]),
            views=int(b["n_instances"]),
            edges=int(b["n_edges"]),
        )
        submitted = time.monotonic()
    result = ll[:-1].cpu().numpy()
    end_read = time.monotonic()
    floor_gpu = 0.0
    for k, (stamps, c) in enumerate(zip(events, counts, strict=True)):
        device_ms = np.array([a.elapsed_time(b) for a, b in stamps])
        c.update(
            steady_samples=len(device_ms),
            gpu_ms_median=float(np.median(device_ms)) if len(device_ms) else 0.0,
            gpu_ms_average=float(np.mean(device_ms)) if len(device_ms) else 0.0,
            distinct_graphs=int(minimum[k, 0]),
            requested_views=int(minimum[k, 1]),
        )
        shape = fdata.SHAPES[k]
        batch_floor = int(
            np.ceil(max(minimum[k, 0] / shape.rows, minimum[k, 1] / shape.spectra, c["edges"] / shape.edges))
        )
        c.update(
            optimally_packed_batches=batch_floor,
            trunk_slots=c["batches"] * shape.rows,
            view_slots=c["batches"] * shape.spectra,
            atom_pair_slots=c["batches"] * shape.rows * shape.atoms**2,
            fragment_slots=c["batches"] * shape.rows * shape.frags,
            instance_fragment_slots=c["batches"] * shape.spectra * shape.frags,
            instance_formula_slots=c["batches"] * shape.spectra * shape.formulas,
            peak_slots=c["batches"] * shape.spectra * shape.peaks,
            edge_slots=c["batches"] * shape.edges,
        )
        floor_gpu += batch_floor * c["gpu_ms_median"] / 1000
    np.savez(OUT / f"ll_{shard}.npz", ll=result, mine=mine)
    with np.load(OUT / "assignment.npz") as d:
        ctrl = np.isin(d["pos"], d["control"]) & mine
        diffs = np.abs(result[ctrl] - d["archive"][d["pos"][ctrl]])
    report = {
        "step": STEP,
        "backend": "aot" if aot else "dynamo-mixed" if paths and legacy else "dynamo-package" if paths else "compile",
        "packaged_atom_buckets": [fdata.SHAPES[k].atoms for k in paths],
        "shard": shard,
        "shards": shards,
        "instances": int(mine.sum()),
        "unread": int((mine & ~np.isfinite(result)).sum()),
        "buckets": counts,
        "controls": int(ctrl.sum()),
        "control_abs_median": float(np.median(diffs)) if len(diffs) else None,
        "control_abs_max": float(np.max(diffs)) if len(diffs) else None,
        "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
        "acq_encoded": len(native) if computed else 0,
        "all_acq_cache_rows": len(native),
        "to_ready_s": ready - start,
        "to_first_input_s": (first_input or ready) - start,
        "static_bucket_service_floor_s": floor_gpu,
        "loader_forward_s": end_read - ready,
        "seconds": time.monotonic() - start,
        "main": usage.process(),
    }
    if profile:
        from torch._dynamo.utils import counters

        report["phases"] = {
            "plan_s": planned - start,
            "backend_selection_s": resolved_backend - planned,
            "loader_launch_s": launched - resolved_backend,
            "model_s": loaded - launched,
            "acquisitions_s": acquired - loaded,
            "graph_setup_s": ready - acquired,
            "loader_wait_s": loader_wait,
            "last_input_to_host_result_s": end_read - submitted,
            "report_s": time.monotonic() - end_read,
            "inductor_counters": dict(counters["inductor"]),
        }
    return report


def write_view_cache(keys, ll, cached, q, bag_scores, prep):
    """Publish validated view-level values and exact observed acquisition identities for later reuse."""
    from casmi.structure.graph import graph_cache

    target = MAIN / "data/eval_lists/v1/f0_step4737"
    target.mkdir(parents=True, exist_ok=True)
    graph_ids = keys >> 32
    assert graph_ids.max() < 2**32
    view = pl.DataFrame(
        {
            "sid": graph_ids.astype(np.uint32),
            "spectrum_row": (keys & 0xFFFFFFFF).astype(np.uint32),
            "f0_ll": pl.Series(ll, dtype=pl.Float32, nan_to_null=True),
            "from_archive": cached,
        }
    )
    pack = PackedSpectra.load(OUT / "spectra")
    ids = q["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()
    hashes = []
    for idx in ids:
        h = hashlib.sha256()
        a, b = pack.off[idx : idx + 2]
        # Fixed field order and byte representation. Peak count delimits ragged m/z, w, features.
        h.update(
            np.asarray(
                [
                    b - a,
                    pack.lib_id[idx],
                    pack.domain_id[idx],
                    pack.adduct_id[idx],
                    pack.charge[idx],
                    pack.carrier_h[idx],
                ],
                dtype="<i8",
            ).tobytes()
        )
        h.update(np.asarray([pack.precursor_mz[idx], pack.carrier_mass[idx]], dtype="<f8").tobytes())
        h.update(np.asarray(pack.ce[idx], dtype="<f4").tobytes())
        for values, dt in ((pack.mz[a:b], "<f8"), (pack.w[a:b], "<f4"), (pack.feat[a:b], "<f4")):
            h.update(np.asarray(values, dtype=dt).tobytes())
        hashes.append(h.digest())
    sig = pl.DataFrame({"spectrum_row": ids.astype(np.uint32), "read_input_sha256": hashes})
    for name, frame in (("view_ll", view), ("acquisition_signatures", sig)):
        tmp = target / f".{name}.parquet.tmp"
        frame.write_parquet(tmp)
        tmp.replace(target / f"{name}.parquet")
    for name, file in (("scores.parquet", bag_scores), ("acquisition.pt", OUT / "acquisition.pt")):
        tmp = target / ("." + name + ".tmp")
        tmp.unlink(missing_ok=True)
        os.link(file, tmp)
        tmp.replace(target / name)
    cache = graph_cache()
    outputs = ["scores.parquet", "view_ll.parquet", "acquisition_signatures.parquet", "acquisition.pt"]
    receipt = {
        "checkpoint_sha256": CHECKPOINT,
        "step": STEP,
        "weights": "EMA",
        "input_sha256": prep["binding_sha256"],
        "graph_store": cache.root.name,
        "graph_store_generation": cache.generation(),
        "view_rows": len(view),
        "view_score": "log p(spectrum | exact drawn graph, native acquisition)",
        "spectrum_row": "zero-based column-array row in data/corpus/spectra_store",
        "acquisition_rows": len(sig),
        "acquisition_vector_rows": max(
            r["all_acq_cache_rows"] for r in (json.loads(p.read_text()) for p in OUT.glob("read_*.json"))
        ),
        "files": {f: {"bytes": (target / f).stat().st_size, "sha256": file_sha(target / f)} for f in outputs},
    }
    write_json(target / "binding.json", receipt)
    return str(target)


def finish():
    prep = json.loads((OUT / "prepare.json").read_text())
    manifest = Path(prep["manifest"])
    with np.load(OUT / "assignment.npz") as d:
        keys, ll, pos, control = (d[k] for k in ("keys", "archive", "pos", "control"))
    with np.load(OUT / "instances.npz") as d:
        n = len(d["row"])
    reads = [json.loads(p.read_text()) for p in sorted(OUT.glob("read_*.json"))]
    assert reads and {r["step"] for r in reads} == {STEP}
    shards = reads[0]["shards"]
    assert len(reads) == shards and {r["shard"] for r in reads} == set(range(shards))
    counted = np.zeros(n, bool)
    measured = np.full(n, np.nan, np.float32)
    for r in reads:
        assert r["shards"] == shards
        with np.load(OUT / f"ll_{r['shard']}.npz") as d:
            mask = d["mine"]
            assert not counted[mask].any()
            counted[mask] = True
            measured[mask] = d["ll"][mask]
    assert counted.all()
    control_at = np.flatnonzero(np.isin(pos, control))
    delta = np.abs(ll[pos[control_at]] - measured[control_at])
    if len(delta) and not (np.isfinite(delta).all() and delta.max() < 0.01 and np.median(delta) < 0.001):
        raise ValueError(f"frozen-control mismatch at the gates: {np.nanquantile(delta, [0, 0.5, 1])}")
    # Use the pre-existing values for controls, including the ones independently verified now.
    cached = np.isfinite(ll)
    fill = np.isnan(ll[pos])
    ll[pos[fill]] = measured[fill]
    structs, rows, q = read_tables(manifest)
    assert binding(structs, rows, q) == prep["binding_sha256"]
    full = (
        rows.join(structs.select("drawing_id", "sid"), on="drawing_id", how="left", validate="m:1")
        .join(q, on="qid", validate="m:1")
        .explode("spectra", empty_as_null=False)
    )
    probe = pair_keys(full["sid"].fill_null(-1), full["spectra"])
    at = np.minimum(np.searchsorted(keys, probe), len(keys) - 1)
    values = np.where(keys[at] == probe, ll[at], np.nan)
    out = (
        full.select(COLS)
        .with_columns(ll=pl.Series(values, dtype=pl.Float64, nan_to_null=True))
        .group_by(COLS)
        .agg(n_views=pl.len(), n_scored=pl.col("ll").count(), f0_sum=pl.col("ll").sum())
        .with_columns(f0_sum=pl.when(pl.col("n_views") == pl.col("n_scored")).then(pl.col("f0_sum")))
        .sort(COLS)
    )
    assert out.height == prep["query_drawings"]
    temp = OUT / "scores.tmp.parquet"
    out.write_parquet(temp)
    release = write_view_cache(keys, ll, cached, q, temp, prep)
    temp.replace(OUT / "scores.parquet")
    return {
        "persistent": release,
        "rows": out.height,
        "complete": out["f0_sum"].len() - out["f0_sum"].null_count(),
        "partial": out.filter((pl.col("n_scored") > 0) & (pl.col("n_scored") < pl.col("n_views"))).height,
        "graph_view_instances_inferred": int(np.isfinite(measured).sum()),
        "verification": len(delta),
        "control_abs_median": float(np.median(delta)) if len(delta) else None,
        "control_abs_max": float(delta.max()) if len(delta) else None,
        "reads": reads,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("inventory", "prepare", "plan", "gpu", "finish"))
    ap.add_argument("--manifest", type=Path, default=BASE / "manifest")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with usage.Scope(whole=True) as scope:
        if args.command == "gpu":
            import torch

            with torch.no_grad():
                result = gpu(args.shard, args.shards)
        else:
            result = {
                "inventory": lambda: inventory(args.manifest),
                "prepare": lambda: prepare(args.manifest),
                "finish": finish,
                "plan": plan,
            }[args.command]()
    result.update(wall_s=time.monotonic() - start, scope=scope.report(), main=usage.process())
    write_json(OUT / (f"read_{args.shard}.json" if args.command == "gpu" else f"{args.command}.json"), result)


if __name__ == "__main__":
    main()
