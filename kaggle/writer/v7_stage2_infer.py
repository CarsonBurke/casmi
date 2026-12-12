"""Live full-stack 7-engine Stage-2 + `Stage2V5Ranker` inference under BF16 / T4-SM75 FP16 (`active-v7`).

Exercises ALL Stage-2 neural engines strictly from a verified staged `package-v7/` bundle:
  1. `e2e` (`IsoFormer-E2E v10`/`v10.1` + `e2e_backbone` Omni-v5 cascade):
     `allow_tuned_backbone=True`, `p_max_eval=256`, `fp_sidecar`, T4 SM75 `_packed_run_sdpa` fallback,
     both `e2e_norag` (+ `e2e_p_absent`) and live `e2e_rag` (with live `LibrarySidecar` + `iso-rag-topology-v2`).
  2. `forward` (`Forward-v4-cascade` / `v4.5-hybrid-dag`):
     native 14-dim per-peak noise features + T4 SM75 `_packed_run_sdpa` / `_packed_dag_sdpa` FP16 fallback -> `fwd_ll`, `fwd_explained`.
  3. `treecross` (`TreeCross-v7b-rag`):
     shared `packed/` + `fp_sidecar` + live `LibrarySidecar` full-bag RAG under FP16 autocast -> `tc_norag`, `tc_rag`, `tc_bi`.
  4. `writer_v5` & `writer_v4` (`analog_v5_24k` w/ `float64` `adduct_line` + `analog_v4_24k`):
     `ListReader` DB scoring -> `writer_v5`, `writer_v5_pmi`, `writer`, `writer_pmi`.
  5. `Stage2V5Ranker` (zero `pc_sids`, bound `SpreadFloors` + `FeatureSpec` + LightGBM `.txt`) -> `stage2_v5_score`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.core import receipt, usage


def _materialize_nominees_safe(source: Path, output: Path, nominees: pl.DataFrame, workers: int, drawings: pl.DataFrame) -> None:
    """Use production `materialize_nominees` when `CASMI_CACHE_ROOT` owns `source`, else read-only witness pack."""
    import hashlib

    from casmi.core import compile_cache
    from casmi.core.cache import generation_of
    from casmi.models.e2s.kpack import pack_store
    from casmi.models.e2s.ktrain import keys_of
    from casmi.models.isoformer.kaggle_serve import KEYS, materialize_nominees
    from casmi.core.molstore import MolStore, mol_cache
    from casmi.models.omni.evaluate import count_basis

    build = json.loads((source / "build.json").read_text())
    witness = build["graph_cache"]
    if mol_cache().root.resolve() == Path(witness["root"]):
        output.mkdir(parents=True, exist_ok=True)
        materialize_nominees(source, output, nominees, workers, drawings=drawings)
        return
    # Read-only materialization from witness MolStore (keeps isolated scratch CASMI_CACHE_ROOT clean!)
    wroot = Path(witness["root"])
    if generation_of(wroot) != witness["generation"] or receipt.file_digest(source / "row_refs.npy") != witness["rows"]:
        raise ValueError("witness graph cache generation or row_refs mismatch")
    mols = MolStore(mol_cache(wroot.parents[1]))
    refs = np.load(source / "row_refs.npy", mmap_mode="r")
    table = pl.read_parquet(source / "table.parquet", columns=[*KEYS, "formula", "row", "ok"])
    selected = nominees.select(KEYS).cast(table.select(KEYS).schema).join(
        table, on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    old_rows, new_rows = np.unique(selected["row"].to_numpy(), return_inverse=True)
    cache_rows = refs[old_rows]
    count = json.loads((source / "count.json").read_text())
    adducts = tuple(count["basis"]["adducts"])
    queries = pl.read_parquet(source / "queries.parquet")
    terms = selected.select("qid", "row").join(queries, on="qid", how="left", validate="m:1").explode(
        "spectra", empty_as_null=False
    )
    needed = np.unique(keys_of(terms["row"], terms["spectra"]))
    output.mkdir(parents=True, exist_ok=True)
    with np.load(source / "edges.npz") as counted:
        original = counted["keys"]
        pos = np.searchsorted(original, needed)
        local = keys_of(np.searchsorted(old_rows, needed >> 32), needed & 0xFFFFFFFF)
        np.savez(output / "edges.npz", keys=local, edges=counted["edges"][pos], widest=counted["widest"], hits=counted["hits"])
    pack_store([(mols, int(i)) for i in cache_rows], output / "packed", threads=compile_cache.pool_size(workers))
    packed_header = output / "packed/packed.json"
    packed_meta = json.loads(packed_header.read_text())
    origin = {"cache": witness["root"], "generation": witness["generation"], "layout": packed_meta}
    identity = hashlib.sha256(json.dumps(origin, sort_keys=True).encode())
    identity.update(cache_rows.astype("<i8", copy=False).tobytes())
    row_id = identity.hexdigest()
    receipt.write(packed_header, packed_meta | {"rows_id": row_id})
    selected.with_columns(row=pl.Series(new_rows)).write_parquet(output / "table.parquet")
    for name in ("queries.parquet", "raw_peaks.npy", "spectra"):
        (output / name).symlink_to((source / name).resolve(strict=True))
    provenance = {
        "source_build": receipt.file_digest(source / "build.json"),
        "nominees": selected.height,
        "records": len(old_rows),
        "instances": len(needed),
        "rows_id": row_id,
    }
    if build.get("store"):
        provenance["store"] = build["store"]
    (output / "build.json").write_text(json.dumps(provenance) + "\n")
    (output / "count.json").write_text(
        json.dumps({"widest": count["widest"], "instances": len(needed), "basis": count_basis(output, adducts)}) + "\n"
    )


def _upgrade_live_library_to_v3(sidecar_dir: Path, inputs_dir: Path, workers: int) -> tuple[str, str]:
    """Upgrade a live v2 `LibrarySidecar` into signed `iso-rag-sidecar-v3` (`flash_entropy` + `same_metric_key`)
    and write its bound `iso-rag-topology-v2` companion, returning `(v3_manifest_sha, topology_manifest_sha)`."""
    from casmi.core.chem import keys_sharing

    manifest_path = sidecar_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    bag_ids = np.load(sidecar_dir / "bag_ids.npy", mmap_mode="r")
    cand_keys = np.load(sidecar_dir / "candidate_keys.npy", mmap_mode="r")
    presence = np.load(sidecar_dir / "donor_present.npy", mmap_mode="r")
    width = int(manifest["width"])
    shape = (len(bag_ids), width)

    donors = pl.read_parquet(inputs_dir / "donors.parquet").sort("bag_id", "rank")
    lists = pl.read_parquet(inputs_dir / "lists_s3.parquet").unique(["bag_id", "row"], keep="first").sort("bag_id", "row")
    drawings = pl.read_parquet(inputs_dir / "drawings.parquet")
    refs = pl.read_parquet(inputs_dir / "reference_structures.parquet", columns=["mol_id", "smiles", "metric_key"])

    donor_bags = np.searchsorted(bag_ids, donors["bag_id"].to_numpy())
    ranks = donors["rank"].to_numpy().astype(np.int64)
    donor_keys = np.full(shape, b"", dtype="S14")
    donor_keys[donor_bags, ranks] = donors["key"].to_numpy().astype("S14")

    flash = np.zeros(shape, dtype=np.float32)
    sim = np.clip(donors["sim"].cast(pl.Float32).to_numpy(), 0.0, 1.0)
    flash[donor_bags, ranks] = sim
    flash[~presence] = 0.0

    # Exact literal same_metric_key across all (candidate, donor) pairs via keys_sharing
    c_draw = lists.select("bag_id", "row").join(drawings, on="row", how="left", validate="m:1")
    d_draw = donors.select("bag_id", "key").join(
        refs.select(pl.col("metric_key").alias("key"), "smiles").unique("key"), on="key", how="inner"
    )
    if d_draw.height and c_draw.height:
        ck = keys_sharing(
            c_draw["smiles"].to_list(),
            d_draw["smiles"].to_list(),
            workers,
            groups=c_draw["bag_id"].to_numpy(),
            target_groups=d_draw["bag_id"].to_numpy(),
        )
    else:
        ck = np.full(len(c_draw), b"", dtype="S14")
    cand_bags = np.searchsorted(bag_ids, cand_keys[:, 0])
    same_mk = (donor_keys[cand_bags] == ck[:, None]) & (ck[:, None] != b"")

    for name, arr in (("flash_entropy.npy", flash), ("same_metric_key.npy", same_mk)):
        p = sidecar_dir / name
        np.save(p, arr, allow_pickle=False)
        manifest["outputs"][name] = receipt.file_digest(p)
    manifest["format"] = "iso-rag-sidecar-v3"
    manifest["peak_width"] = manifest.get("peak_width", width)
    receipt.write(manifest_path, manifest)
    v3_sha = receipt.file_digest(manifest_path)["sha256"]
    topo_sha = _write_live_topology_companion(sidecar_dir)
    return v3_sha, topo_sha


def _write_live_topology_companion(sidecar_dir: Path) -> str:
    """Create a valid signed `iso-rag-topology-v2` companion binding the live v3 `LibrarySidecar`."""
    base_manifest = sidecar_dir / "manifest.json"
    base_sha = receipt.file_digest(base_manifest)["sha256"]
    cand_keys = np.load(sidecar_dir / "candidate_keys.npy", mmap_mode="r")
    count = int(len(cand_keys))
    topo_dir = sidecar_dir / "topology"
    topo_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "site_keys": np.zeros((0, 2), dtype=np.int64),
        "mcs_core": np.zeros((0, 2), dtype=np.int64),
        "mcs_modified": np.zeros((0, 2), dtype=np.int64),
        "ion_keys": np.zeros((0, 4), dtype=np.int64),
        "ion": np.zeros((0, 3), dtype=np.float32),
        "exact_scan_score": np.zeros((count,), dtype=np.float32),
        "exact_scan_valid": np.zeros((count,), dtype=bool),
    }
    outputs = {}
    for name, arr in arrays.items():
        p = topo_dir / f"{name}.npy"
        np.save(p, arr, allow_pickle=False)
        outputs[p.name] = receipt.file_digest(p)
    manifest = {
        "format": "iso-rag-topology-v2",
        "purpose": "evaluation",
        "base_sha256": base_sha,
        "outputs": outputs,
        "config": {"live_minimal": True, "candidates": count},
    }
    mpath = topo_dir / "manifest.json"
    receipt.write(mpath, manifest)
    return receipt.file_digest(mpath)["sha256"]


def _score_forward_live(
    fwd_ckpt: Path,
    cands_df: pl.DataFrame,
    q_to_spectra: dict[int, list[int]],
    spectra_store,
    device,
    amp_dtype,
    workers: int,
    *,
    profile: bool = False,
    compile_forward: bool = False,
    resident_forward: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run live Forward scoring with a shared scan cache and one packed transfer per batch."""
    import torch

    import casmi.models.forward.cascade as fwd_cascade
    from casmi.nn.batchbuf import views
    from casmi.core.config import apply_overrides
    from casmi.nn.cuda_graph import compile_static
    from casmi.core.device import cuda_autocast
    from casmi.models.forward.data import item_costs
    from casmi.models.forward.model import ForwardConfig
    from casmi.models.forward.score import PackedItems, candidate_store
    from casmi.models.forward.train import TrainConfig, build_model, fit_batch_shape, make_collator

    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    state = torch.load(fwd_ckpt, map_location="cpu", weights_only=False)
    config = state["config"]
    train_cfg = TrainConfig()
    apply_overrides(train_cfg, config, ignore_unknown=True)
    train_cfg.model = ForwardConfig(**config["model"])
    model = build_model(train_cfg, pair_lse_backend="scatter")
    weights = state.get("weights") if "weights" in state else state["model"]
    model.load_state_dict(weights, strict=True)
    del state, weights
    model = model.to(device).eval()
    load_s = time.monotonic() - t0
    with torch.inference_mode(), cuda_autocast(device, amp_dtype):
        ragged_attention = (
            train_cfg.model.frag_cascade and train_cfg.model.frag_layers > 0
            and not train_cfg.model.frag_cascade_dag
            and fwd_cascade._can_ragged_fp16(device, train_cfg.model.d_pair // train_cfg.model.frag_heads)
        )
    if compile_forward and train_cfg.model.frag_cascade and (
        train_cfg.model.frag_cascade_dag or (not ragged_attention and not fwd_cascade._can_flex_cascade(device))
    ):
        raise ValueError("compiled Forward requires static cascade attention")
    forward = compile_static(model, variants=1, fullgraph=True) if compile_forward else model

    t_cs = time.monotonic()
    store, mol_idx = candidate_store(cands_df["smiles"].to_list(), workers)
    cand_store_cpu_s = time.monotonic() - t_cs
    t_gpu = time.monotonic()
    scan_counts = {q: len(scans) for q, scans in q_to_spectra.items()}
    qids = cands_df["qid"].to_list()
    ok = (store.status[mol_idx] != 2) & np.fromiter((scan_counts.get(q, 0) > 0 for q in qids), bool, len(qids))
    items = [
        (int(m), q_to_spectra[q])
        for m, q, k in zip(mol_idx, qids, ok, strict=True)
        if k
    ]
    ll_full = np.full(len(cands_df), np.nan, dtype=np.float64)
    ex_full = np.full(len(cands_df), np.nan, dtype=np.float64)
    details = {}
    if items:
        n_peaks = np.diff(spectra_store.peak_off)
        R = train_cfg.spectra_per_mol
        units = [
            (i, m, specs[j : j + R])
            for i, (m, specs) in enumerate(items)
            for j in range(0, len(specs), R)
        ]
        costs = item_costs(store, n_peaks, [(m, specs) for _, m, specs in units], train_cfg.max_peaks)
        shape = fit_batch_shape(costs, train_cfg, min(train_cfg.pair_budget, 250_000))
        if resident_forward:
            from casmi.models.forward.resident_serve import resident_batches

            if train_cfg.architecture != "graph":
                raise ValueError("resident Forward serving requires the graph checkpoint architecture")
            resident_profile = {} if profile else None
            ds = resident_batches(
                store, spectra_store, shape, units, costs, device, max_peaks=train_cfg.max_peaks,
                intensity_power=train_cfg.intensity_power, workers=workers, profile=resident_profile,
            )
        else:
            collator = make_collator(spectra_store, shape, train_cfg)
            collator.cache_scans(s for q in set(qids) for s in q_to_spectra.get(q, ()))
            ds = PackedItems(store, collator, units, costs)
        layout, packed_bytes = shape.layout()
        ll_acc = torch.zeros(len(items), device=device, dtype=torch.float64)
        ex_acc = torch.zeros(len(items), device=device, dtype=torch.float64)
        events = []
        pack_s = 0.0
        pack_started = time.monotonic()
        with torch.inference_mode():
            for batch in ds:
                if profile:
                    pack_s += time.monotonic() - pack_started
                    timing = tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
                    timing[0].record()
                    events.append(timing)
                inputs = batch["views"] if resident_forward else views(batch["buf"].to(device), layout)
                owner = batch["owner"].to(device)
                if profile:
                    timing[1].record()
                n = int(batch["n_spectra"])
                with cuda_autocast(device, amp_dtype):
                    out = forward(inputs)
                ll_acc.index_add_(0, owner, out["spec_ll"][:n].double())
                ex_acc.index_add_(0, owner, out["explained"][:n].double())
                if profile:
                    timing[2].record()
                    pack_started = time.monotonic()
        n_spec = torch.tensor([len(s) for _, s in items], device=device, dtype=torch.float64)
        ll_full[ok] = ll_acc.cpu().numpy()
        ex_full[ok] = (ex_acc / n_spec).cpu().numpy()
        if profile:
            details = {
                "packed_batches": len(events),
                "bytes_per_batch": packed_bytes,
                "pack_wall_s": round(pack_s, 2),
                "transfer_stream_s": round(sum(start.elapsed_time(copied) for start, copied, _ in events) / 1000, 2),
                "model_stream_s": round(sum(copied.elapsed_time(done) for _, copied, done in events) / 1000, 2),
            }
            if resident_forward:
                details["resident"] = resident_profile

    gpu_infer_s = time.monotonic() - t_gpu
    peak_gib = torch.cuda.max_memory_reserved(device) / 2**30
    used_packed_fallback = not ragged_attention and not fwd_cascade._can_flex_cascade(device)
    del model, forward
    gc.collect()
    torch.cuda.empty_cache()
    return ll_full, ex_full, {
        "wall_s": round(time.monotonic() - t0, 2),
        "load_s": round(load_s, 2),
        "cand_store_cpu_s": round(cand_store_cpu_s, 2),
        "gpu_infer_s": round(gpu_infer_s, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "rows_scored": int(np.isfinite(ll_full).sum()),
        "rows_total": len(cands_df),
        "used_packed_run_sdpa_fallback": bool(used_packed_fallback),
        "used_ragged_fp16": bool(ragged_attention),
        "compiled_forward": compile_forward,
        "resident_forward": resident_forward,
        "frag_cascade": bool(train_cfg.model.frag_cascade),
        "noise_gate": str(train_cfg.model.noise_gate),
        **details,
    }


def _score_treecross_live(
    tc_ckpt: Path,
    packed_dir: Path,
    spectra_dir: Path,
    fp_dir: Path,
    adducts_path: Path,
    cands_df: pl.DataFrame,
    queries_df: pl.DataFrame,
    library_sidecar,
    device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run live `TreeCross-v7b-rag` scoring (backbone + full-bag RAG) under T4-FP16 or BF16."""
    import torch

    from casmi.models.treecross.eval import score_panel
    from casmi.models.treecross.model import TreeCrossConfig, TreeCrossFormer

    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    ck = torch.load(tc_ckpt, map_location="cpu", weights_only=False)
    cfg = TreeCrossConfig.from_checkpoint(ck["model_config"])
    model = TreeCrossFormer(cfg)
    model.load_state_dict(ck["model"], strict=True)
    del ck
    model = model.to(device).eval()
    load_s = time.monotonic() - t0
    t_inf = time.monotonic()

    tc_cands = cands_df.select(pl.col("qid").cast(pl.Int64), pl.col("row").cast(pl.Int64), "formula")
    tc_queries = queries_df.select(pl.col("qid").cast(pl.Int64), "spectra")
    scored = score_panel(
        model,
        tc_queries,
        tc_cands,
        spectra_dir,
        packed_dir,
        fp_dir,
        device,
        batch_queries=4,
        chunk_cands=64,
        library_sidecar=library_sidecar,
        adducts_path=adducts_path,
    )
    infer_s = time.monotonic() - t_inf
    tc_norag = scored["tc_score"].cast(pl.Float64).to_numpy()
    tc_bi = scored["tc_bi"].cast(pl.Float64).to_numpy()
    rag_col = "tc_rag_score" if "tc_rag_score" in scored.columns else ("tc_rag" if "tc_rag" in scored.columns else None)
    tc_rag = scored[rag_col].cast(pl.Float64).to_numpy() if rag_col is not None else tc_norag.copy()
    peak_gib = torch.cuda.max_memory_reserved(device) / 2**30
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return tc_norag, tc_rag, tc_bi, {
        "wall_s": round(time.monotonic() - t0, 2),
        "load_s": round(load_s, 2),
        "infer_s": round(infer_s, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "rows_scored": int(np.isfinite(tc_norag).sum()),
        "rag_rows_scored": int(np.isfinite(tc_rag).sum()),
        "rag_enabled": rag_col is not None,
    }


def _score_writers_db_live(
    v5_ckpt: Path,
    v4_ckpt: Path,
    bank_dir: Path,
    spectra_store,
    cands_df: pl.DataFrame,
    queries_df: pl.DataFrame,
    device,
    workers: int,
    scratch: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run live `writer_v5` (prior=True, float64 adduct_line) & `writer_v4` (prior=False) DB scoring."""
    import torch

    from casmi.models.aligned.score import Candidates, ListReader, plan, write_candidates
    from casmi.models.aligned.writer import Writer, config_of
    from casmi.models.denovo.tokens import Vocab

    if __package__:
        from .c3_analog import META, AnalogBank, acquired_bags
    else:
        from c3_analog import META, AnalogBank, acquired_bags

    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    analog = AnalogBank(bank_dir, json.loads((bank_dir / META).read_text())["config"]["cohort"])
    vocab = analog.vocab
    q_sorted = queries_df.sort("qid")
    qids = q_sorted["qid"].to_list()
    q_to_pos = {int(q): i for i, q in enumerate(qids)}
    acquired, own = acquired_bags(spectra_store, q_sorted["spectra"].to_list(), vocab)
    ids_an, sims_an = analog.retrieve(acquired, own, spectra_store.adducts.names, threads=workers)
    an_list = list(zip(ids_an, sims_an, strict=True))
    an_store = analog.context(spectra_store)
    ctx_pack = SimpleNamespace(
        vocab=vocab,
        **{k: getattr(acquired, k) for k in ("peak_off", "p_mz", "p_w", "s_adduct", "s_ce", "s_pmz", "adduct_deltas")},
        **vars(analog.pack),
    )
    analog_cpu_s = time.monotonic() - t0

    t_wc = time.monotonic()
    rs_dir = scratch / "writer_db_cands"
    indexed = cands_df.with_row_index("__orig__").sort("qid", maintain_order=True)
    orig = indexed["__orig__"].to_numpy()
    write_candidates(rs_dir, indexed.select("qid", "ik14", "smiles", "formula"), vocab.tokens, 0, workers, formulas=True)
    rs_store = Candidates(rs_dir)
    cand_idx = rs_store.rows(indexed["ik14"])
    q_arr = indexed["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, q_arr[1:] != q_arr[:-1], True])
    q_ord = q_arr[bounds[:-1]]
    sp_ord = [own[q_to_pos[int(q)]] for q in q_ord.tolist()]
    an_ord = [an_list[q_to_pos[int(q)]] for q in q_ord.tolist()]
    write_cands_cpu_s = time.monotonic() - t_wc

    out_cols: dict[str, np.ndarray] = {}
    tag_wall: dict[str, float] = {}
    for tag, ckpt_p in (("v5", v5_ckpt), ("v4", v4_ckpt)):
        t_tag = time.monotonic()
        st = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        mdl = Writer(config_of(st["config"]), Vocab(tuple(st["vocab"])))
        mdl.load_state_dict(st["model"], strict=True)
        del st
        mdl = mdl.to(device).eval()
        gpool = torch.cuda.graph_pool_handle()
        reader = ListReader(mdl, device, lambda g=gpool: g, prior=(tag == "v5"))
        sc = reader.read(
            plan(ctx_pack, mdl.config, rs_store, cand_idx, bounds, sp_ord, rs_store.formula[cand_idx],
                 random=False, analogs=(an_store, an_ord, ctx_pack))
        )
        for src_k, dst_k in (
            ("writer_canon", f"{tag}_canon"),
            ("writer_pmi", f"{tag}_pmi"),
        ):
            if src_k in sc:
                arr = np.empty(len(indexed), dtype=np.float64)
                arr[orig] = np.asarray(sc[src_k], dtype=np.float64)
                out_cols[dst_k] = arr
        del mdl, reader
        gc.collect()
        torch.cuda.empty_cache()
        tag_wall[f"{tag}_s"] = round(time.monotonic() - t_tag, 2)

    w_v5 = out_cols["v5_canon"]
    w_v5_pmi = out_cols["v5_pmi"]
    w_v4 = out_cols["v4_canon"]
    w_v4_pmi = w_v4 - (w_v5 - w_v5_pmi)  # v5 formula prior subtracted for v4 PMI fallback if prior=False
    peak_gib = torch.cuda.max_memory_reserved(device) / 2**30
    return w_v4, w_v4_pmi, w_v5, w_v5_pmi, {
        "wall_s": round(time.monotonic() - t0, 2),
        "analog_cpu_s": round(analog_cpu_s, 2),
        "write_cands_cpu_s": round(write_cands_cpu_s, 2),
        **tag_wall,
        "peak_vram_gib": round(peak_gib, 3),
        "v5_finite": int(np.isfinite(w_v5).sum()),
        "v4_finite": int(np.isfinite(w_v4).sum()),
    }


def _build_acquisition_queries(
    queries_df: pl.DataFrame,
    spectra_store,
    cands_df: pl.DataFrame,
) -> pl.DataFrame:
    """Compute live Stage2-v5.2 acquisition-physics query context strictly from spectra & forward outputs."""
    adduct_names = spectra_store.adducts.names
    rows = []
    fwd_max_by_q = (
        cands_df.group_by("qid")
        .agg(pl.col("fwd_explained").filter(pl.col("fwd_explained").is_finite()).max().alias("mfe"))
        .to_dict(as_series=False)
    )
    mfe_map = dict(zip(fwd_max_by_q["qid"], fwd_max_by_q["mfe"], strict=True))
    mass_map = dict(
        cands_df.group_by("qid").agg(pl.col("query_mass").first()).iter_rows()
    ) if "query_mass" in cands_df.columns else {}

    for qid, specs in queries_df.select("qid", "spectra").iter_rows():
        s_ids = [int(s) for s in specs]
        n_scans = float(len(s_ids))
        ces = spectra_store.ce[s_ids] if s_ids else np.empty((0, 1))
        ce_present = float(np.isfinite(ces).any())
        adds = [adduct_names[int(spectra_store.adduct_id[s])] for s in s_ids if 0 <= int(spectra_store.adduct_id[s]) < len(adduct_names)]
        has_neg = float(any(a.endswith("-") for a in adds))
        has_na = float(any("Na" in a for a in adds))
        has_cl = float(any("Cl" in a for a in adds))
        n_peaks = [int(spectra_store.peak_off[s + 1] - spectra_store.peak_off[s]) for s in s_ids]
        med_peaks = float(np.median(n_peaks)) if n_peaks else 0.0
        pmz = float(np.nanmedian(spectra_store.precursor_mz[s_ids])) if s_ids else 300.0
        mfe = mfe_map.get(qid)
        rows.append({
            "qid": int(qid),
            "physical_neutral_mass": float(mass_map.get(qid) or pmz),
            "ce_present": ce_present,
            "has_negative": has_neg,
            "has_na": has_na,
            "has_cl": has_cl,
            "max_two_cut_hit": float(1.0 if (mfe is not None and np.isfinite(mfe) and mfe > 0.0) else 0.0),
            "max_forward_explained": float(mfe) if (mfe is not None and np.isfinite(mfe)) else 0.0,
            "n_scans": n_scans,
            "median_peaks": med_peaks,
        })
    return pl.DataFrame(rows).sort("qid")


_S1_PROPOSAL_MAP = (
    ("inv_max", "s1_inv_max"),
    ("lib_sim_max", "s1_lib_sim_max"),
    ("lib_frag_max", "s1_lib_frag_max"),
    ("ana_max", "s1_ana_max"),
    ("ana_wmean", "s1_ana_wmean"),
    ("fwd_ll", "s1_fwd_ll"),
    ("fwd_explained", "s1_fwd_explained"),
)


def _attach_stage1_aliases(df: pl.DataFrame) -> pl.DataFrame:
    """Preserve live Kaggle Stage-1 proposal columns under the `s1_*` names expected by `Stage2-v5.3` `shelf_s1`
    rankers BEFORE `Forward-v4.5-hybrid-dag` overwrites `fwd_ll`/`fwd_explained`."""
    exprs = [
        pl.col(src).cast(pl.Float64).alias(dst)
        for src, dst in _S1_PROPOSAL_MAP
        if src in df.columns and dst not in df.columns
    ]
    if "in_k128" not in df.columns:
        exprs.append(pl.lit(1.0, dtype=pl.Float64).alias("in_k128"))
    return df.with_columns(exprs) if exprs else df


def _ensure_stage2_meta_defaults(df: pl.DataFrame) -> pl.DataFrame:
    """Fill missing optional DB provenance/popularity metadata columns with neutral defaults for prebuilt eval packs."""
    defaults = {
        "in_pubchem": 1.0,
        "in_coconut": 0.0,
        "in_lotus": 0.0,
        "in_hmdb": 0.0,
        "in_chebi": 0.0,
        "in_lipidmaps": 0.0,
        "in_npatlas": 0.0,
        "in_library": 0.0,
        "generated": 0.0,
        "np_likeness": 0.0,
        "pc_literature": 0.0,
        "pc_synonyms": 0.0,
        "pc_patents": 0.0,
        "pc_n_cids": 1.0,
        "coconut_organisms": 0.0,
        "lotus_organisms": 0.0,
    }
    missing = [pl.lit(v, dtype=pl.Float64).alias(k) for k, v in defaults.items() if k not in df.columns]
    return df.with_columns(missing) if missing else df


def run_stage2_v7(
    *,
    bundle: Path,
    iso_pack: Path,
    proposals_path: Path | None,
    query_store_dir: Path,
    out_dir: Path,
    stage2_bundle: Path | None = None,
    reference_root: Path | None = None,
    hybrid_hits: Path | None = None,
    hybrid_queries: Path | None = None,
    prebuilt_pack: bool = False,
    drawings_path: Path | None = None,
    library_sidecar: Path | None = None,
    library_inputs: Path | None = None,
    library_topology: Path | None = None,
    stratified: bool = False,
    n_queries: int = 4,
    k_limit: int = 64,
    max_formulas: int | None = None,
    workers: int = 4,
    force_fp16: bool = True,
    resident_forward: bool = False,
    profile_forward: bool = False,
) -> dict:
    """Run all 4 Stage-2 neural engines + `Stage2V5Ranker` strictly from `bundle` under T4-FP16 or BF16."""
    import torch

    import casmi.core.device as precision

    if not torch.cuda.is_available():
        raise RuntimeError("active-v7 full Stage-2 inference requires CUDA")
    if force_fp16:
        precision.amp_dtype = lambda _device=None: torch.float16
        precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)

    import casmi.models.forward.cascade as fwd_cascade

    if force_fp16:
        fwd_cascade._can_flex_cascade = lambda _dev: False
        if hasattr(fwd_cascade, "_can_flex_dag"):
            fwd_cascade._can_flex_dag = lambda _dev: False

    from casmi.models.isoformer.fp_sidecar import FpSidecar, build_fp_sidecar
    from casmi.models.isoformer.kaggle_serve import configure_fp16
    from casmi.models.isoformer.library_data import LibrarySidecar
    from casmi.models.isoformer.library_live import build_live_library, hybrid_binding
    from casmi.models.isoformer.serve import MAX_CANDIDATES, score_packed
    from casmi.core.spectra import SpectrumStore
    from casmi.pipeline.stage2_v5.serve import Stage2V5Ranker, verify_engine_registry

    if not 1 <= k_limit <= MAX_CANDIDATES:
        raise ValueError(f"k_limit must be between 1 and {MAX_CANDIDATES}")
    if max_formulas is not None and max_formulas < 1:
        raise ValueError("max_formulas must be positive")
    t_all = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = verify_engine_registry(bundle)
    eng = reg["engines"]
    device = torch.device("cuda")
    if force_fp16:
        configure_fp16()

    # 1) Select K candidates per query from incumbent proposals (or directly from prebuilt pack)
    t_prep = time.monotonic()
    table_all = pl.read_parquet(iso_pack / "table.parquet", columns=["qid", "ik14", "formula", "row", "ok"])
    queries_full = pl.read_parquet(iso_pack / "queries.parquet", columns=["qid", "spectra"]).sort("qid")
    if n_queries <= 0:
        queries_all = queries_full
    elif stratified:
        ok_qids = set(table_all.filter(pl.col("ok"))["qid"].unique().to_list())
        avail = queries_full.filter(pl.col("qid").is_in(list(ok_qids))).sort("qid")
        if avail.height > n_queries:
            idx = np.linspace(0, avail.height - 1, n_queries, dtype=int).tolist()
            queries_all = avail[idx]
        else:
            queries_all = avail
    else:
        queries_all = queries_full.head(n_queries)
    sel_qids = queries_all["qid"].to_list()
    readable_tbl = table_all.filter(pl.col("ok") & pl.col("qid").is_in(sel_qids))

    if prebuilt_pack:
        if drawings_path is None:
            raise ValueError("--prebuilt-pack requires --drawings parquet with (row, smiles)")
        drawings = pl.read_parquet(drawings_path, columns=["row", "smiles"]).unique("row")
        raw_tbl = (
            pl.read_parquet(iso_pack / "table.parquet")
            .with_row_index("__tbl_ord__")
            .filter(pl.col("ok") & pl.col("qid").is_in(sel_qids))
        )
        if "score" not in raw_tbl.columns:
            raw_tbl = raw_tbl.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("score"))
        if "pc_sids" in raw_tbl.columns:
            raw_tbl = raw_tbl.drop("pc_sids")
        if library_inputs is not None and (library_inputs / "lists_s3.parquet").is_file():
            # Preserve exact signed native candidate order inside each query (required by LibrarySidecar!)
            signed_ord = (
                pl.scan_parquet(library_inputs / "lists_s3.parquet")
                .with_row_index("__signed_ord__")
                .filter(pl.col("ok") & pl.col("qid").cast(raw_tbl.schema["qid"]).is_in(sel_qids))
                .select(
                    pl.col("qid").cast(raw_tbl.schema["qid"]),
                    "ik14",
                    pl.col("rank").alias("__rank__") if "rank" in pl.scan_parquet(library_inputs / "lists_s3.parquet").collect_schema() else pl.col("__signed_ord__").alias("__rank__"),
                )
                .collect()
            )
            nominees_full = (
                raw_tbl.join(signed_ord, on=["qid", "ik14"], how="inner")
                .sort(["qid", "__rank__"])
                .unique(["qid", "ik14"], keep="first", maintain_order=True)
                .group_by("qid", maintain_order=True)
                .head(k_limit)
                .drop("__tbl_ord__", "__rank__")
                .join(drawings, on="row", how="left", validate="m:1", maintain_order="left")
            )
        else:
            nominees_full = (
                raw_tbl.sort(["qid", "__tbl_ord__"])
                .unique(["qid", "ik14"], keep="first", maintain_order=True)
                .group_by("qid", maintain_order=True)
                .head(k_limit)
                .drop("__tbl_ord__")
                .join(drawings, on="row", how="left", validate="m:1", maintain_order="left")
            )
        nominees_full = _ensure_stage2_meta_defaults(nominees_full)
        nominees_key = nominees_full.select(pl.col("qid").cast(table_all.schema["qid"]), "ik14")
        proposals_all = nominees_full
    else:
        if proposals_path is None:
            raise ValueError("--proposals is required when --prebuilt-pack is not set")
        proposals_all = (
            pl.read_parquet(proposals_path)
            .filter(pl.col("qid").is_in(sel_qids))
            .sort(["qid", "score", "ik14"], descending=[False, True, False])
            .unique(["qid", "ik14"], keep="first", maintain_order=True)
        )
        # Drop disallowed pc_sids immediately so Stage-2 never sees it
        if "pc_sids" in proposals_all.columns:
            proposals_all = proposals_all.drop("pc_sids")
        proposals_all = _ensure_stage2_meta_defaults(proposals_all)
        nominees_full = (
            proposals_all.join(
                readable_tbl.select(pl.col("qid").cast(proposals_all.schema["qid"]), "ik14"),
                on=["qid", "ik14"],
                how="semi",
            )
            .group_by("qid", maintain_order=True)
            .head(k_limit)
        )
        nominees_key = nominees_full.select(pl.col("qid").cast(table_all.schema["qid"]), "ik14")

    widths = nominees_full.group_by("qid").agg(pl.len().alias("rows"), pl.col("formula").n_unique())
    formula_width = widths["formula"].max()
    if max_formulas is not None and formula_width is not None and formula_width > max_formulas:
        raise ValueError(f"the nominated slate has {formula_width} formulas in one query, cap is {max_formulas}")

    with usage.Scope() as scope, TemporaryDirectory(prefix="v7-s2-", dir=out_dir) as tmp:
        tmp_p = Path(tmp)
        slate_path = tmp_p / "slate.parquet"
        nominees_key.write_parquet(slate_path)
        if prebuilt_pack:
            mat_dir = iso_pack
            mat_queries = queries_all.sort("qid")
            cands_df = nominees_full.sort(["qid", "ik14"])
            n_packed = int(json.loads((mat_dir / "packed/packed.json").read_text())["molecules"])
        else:
            mat_dir = tmp_p / "materialized"
            _materialize_nominees_safe(iso_pack, mat_dir, nominees_key, workers, drawings=proposals_all)
            mat_table = pl.read_parquet(mat_dir / "table.parquet")
            mat_queries = pl.read_parquet(mat_dir / "queries.parquet").filter(pl.col("qid").is_in(sel_qids)).sort("qid")
            drop_overlap = [c for c in ("formula", "row", "ok") if c in nominees_full.columns]
            cands_df = (
                mat_table.join(
                    nominees_full.with_columns(pl.col("qid").cast(mat_table.schema["qid"])).drop(drop_overlap),
                    on=["qid", "ik14"],
                    how="inner",
                    validate="1:1",
                )
                .sort(["qid", "ik14"])
            )
            n_packed = int(mat_table["row"].max()) + 1
        prep_pack_cpu_s = round(time.monotonic() - t_prep, 2)

        # Build shared CSR CountFP sidecar for BOTH E2E v10/v10.1 AND TreeCross-v7b!
        t_fp = time.monotonic()
        uniq_mol = cands_df.select("row", "smiles").unique("row").sort("row")
        fp_dir = tmp_p / "fp_sidecar"
        fp_meta = build_fp_sidecar(
            fp_dir,
            n_packed,
            uniq_mol["row"].to_numpy(),
            uniq_mol["smiles"].to_list(),
            compute_missing=True,
            workers=workers,
            packed_header=mat_dir / "packed/packed.json",
        )
        fp_sha = receipt.file_digest(fp_dir / "manifest.json")["sha256"]
        fp_sidecar_cpu_s = round(time.monotonic() - t_fp, 2)

        # Optional LibrarySidecar + iso-rag-topology-v2 companion (prebuilt v3 OR live-built, shared by E2E + TreeCross!)
        t_lib = time.monotonic()
        lib_opts: dict = {}
        tc_lib_sidecar = None
        if library_sidecar is not None and library_inputs is not None:
            lib_view = tmp_p / "lib_view"
            lib_view.mkdir(parents=True, exist_ok=True)
            for item in library_sidecar.iterdir():
                if item.name != "topology":
                    (lib_view / item.name).symlink_to(item.resolve())
            topo_src = library_topology if library_topology is not None else (library_sidecar / "topology")
            if topo_src.exists():
                (lib_view / "topology").symlink_to(topo_src.resolve())
            v3_sha = receipt.file_digest(lib_view / "manifest.json")["sha256"]
            lib_opts = {
                "library_sidecar": lib_view,
                "library_inputs": library_inputs,
                "library_sha": v3_sha,
            }
            if (lib_view / "topology/manifest.json").is_file():
                lib_opts["library_topology_sha"] = receipt.file_digest(lib_view / "topology/manifest.json")["sha256"]
            tc_lib_sidecar = LibrarySidecar.open(
                lib_view,
                library_inputs,
                mat_dir / "spectra",
                mat_dir / "packed",
                donor_readout=True,
                flash_analog=True,
                topology=False,
            )
        elif reference_root is not None and hybrid_hits is not None and hybrid_queries is not None:
            lib_dir = tmp_p / "live_library"
            h_manifest = tmp_p / "hybrid_manifest.json"
            receipt.write(h_manifest, hybrid_binding(query_store_dir, reference_root / "spectra_store", hybrid_hits, hybrid_queries))
            lib_opts, _ = build_live_library(
                mat_dir,
                slate_path,
                proposals_all,
                query_store_dir,
                reference_root,
                hybrid_hits,
                hybrid_queries,
                lib_dir,
                workers,
                hybrid_manifest=h_manifest,
                donor_width=25,
            )
            v3_sha, topo_sha = _upgrade_live_library_to_v3(lib_opts["library_sidecar"], lib_opts["library_inputs"], workers)
            lib_opts["library_sha"] = v3_sha
            lib_opts["library_topology_sha"] = topo_sha
            tc_lib_sidecar = LibrarySidecar.open(
                lib_opts["library_sidecar"],
                lib_opts["library_inputs"],
                mat_dir / "spectra",
                mat_dir / "packed",
                donor_readout=True,
                flash_analog=True,
                topology=False,
            )
        library_prep_cpu_s = round(time.monotonic() - t_lib, 2)

        # Engine 1: IsoFormer-E2E v10 / v10.1 (single Omni-v5-Cascade backbone pass for BOTH e2e_rag & e2e_norag!)
        e2e_ckpt = bundle / eng["e2e"]["bundle_relpath"]
        e2e_bb = bundle / eng["e2e_backbone"]["bundle_relpath"]
        e2e_bb_sha = eng["e2e_backbone"]["sha256"]
        if lib_opts:
            e2e_joint_out = tmp_p / "e2e_joint.parquet"
            e2e_rag_rep = score_packed(
                e2e_ckpt,
                mat_dir,
                e2e_joint_out,
                slate=slate_path,
                backbone=e2e_bb,
                backbone_sha=e2e_bb_sha,
                allow_tuned_backbone=True,
                p_max_eval=256,
                max_candidates=k_limit,
                max_units=1,
                workers=workers,
                compile_iso=not force_fp16,
                fp_sidecar=fp_dir,
                fp_sidecar_sha=fp_sha,
                also_norag=True,
                **lib_opts,
            )
            e2e_norag_rep = e2e_rag_rep
            e2e_raw = pl.read_parquet(e2e_joint_out)
            pabs_col = "p_absent_norag" if "p_absent_norag" in e2e_raw.columns else "p_absent"
            e2e_norag_df = e2e_raw.select(
                pl.col("qid").cast(cands_df.schema["qid"]),
                "ik14",
                pl.col("score_norag").cast(pl.Float64).alias("e2e_norag"),
                pl.col(pabs_col).cast(pl.Float64).alias("e2e_p_absent"),
            )
            e2e_rag_df = e2e_raw.select(
                pl.col("qid").cast(cands_df.schema["qid"]),
                "ik14",
                pl.col("score").cast(pl.Float64).alias("e2e_rag"),
            )
        else:
            e2e_norag_out = tmp_p / "e2e_norag.parquet"
            e2e_norag_rep = score_packed(
                e2e_ckpt,
                mat_dir,
                e2e_norag_out,
                slate=slate_path,
                backbone=e2e_bb,
                backbone_sha=e2e_bb_sha,
                allow_tuned_backbone=True,
                p_max_eval=256,
                max_candidates=k_limit,
                max_units=1,
                workers=workers,
                compile_iso=not force_fp16,
                fp_sidecar=fp_dir,
                fp_sidecar_sha=fp_sha,
            )
            e2e_rag_rep = None
            e2e_norag_df = pl.read_parquet(e2e_norag_out).select(
                pl.col("qid").cast(cands_df.schema["qid"]),
                "ik14",
                pl.col("score").cast(pl.Float64).alias("e2e_norag"),
                pl.col("p_absent").cast(pl.Float64).alias("e2e_p_absent"),
            )
            e2e_rag_df = e2e_norag_df.select("qid", "ik14", pl.col("e2e_norag").alias("e2e_rag"))
        if profile_forward:
            print(f"Stage 2 E2E complete in {e2e_norag_rep['wall_s']:.2f} s", flush=True)

        # Engine 2: Forward-v4-cascade / v4.5-hybrid-dag (T4 SM75 _packed_run_sdpa fallback)
        spectra_store = SpectrumStore(query_store_dir)
        q_to_sp = {int(q): [int(x) for x in sp] for q, sp in mat_queries.select("qid", "spectra").iter_rows()}
        fwd_ll, fwd_ex, fwd_rep = _score_forward_live(
            bundle / eng["forward"]["bundle_relpath"],
            cands_df,
            q_to_sp,
            spectra_store,
            device,
            precision.inference_autocast_dtype(device, fp32=False),
            workers,
            resident_forward=resident_forward,
            profile=profile_forward,
        )
        if profile_forward:
            print(f"Stage 2 Forward complete in {fwd_rep['wall_s']:.2f} s", flush=True)
            print(json.dumps(fwd_rep, sort_keys=True), flush=True)

        # Engine 3: TreeCross-v7b-rag (T4-FP16 + full-bag LibrarySidecar RAG, zero repo corpus path!)
        tc_norag, tc_rag, tc_bi, tc_rep = _score_treecross_live(
            bundle / eng["treecross"]["bundle_relpath"],
            mat_dir / "packed",
            mat_dir / "spectra",
            fp_dir,
            query_store_dir / "adducts.txt",
            cands_df,
            mat_queries,
            tc_lib_sidecar,
            device,
        )
        if profile_forward:
            print(f"Stage 2 TreeCross complete in {tc_rep['wall_s']:.2f} s", flush=True)

        # Engines 4 & 5: writer_v5 & writer_v4 DB scoring
        w_v4, w_v4_pmi, w_v5, w_v5_pmi, writer_rep = _score_writers_db_live(
            bundle / eng["writer_v5"]["bundle_relpath"],
            bundle / eng["writer_v4"]["bundle_relpath"],
            bundle / "writer/bank",
            spectra_store,
            cands_df,
            mat_queries,
            device,
            workers,
            tmp_p,
        )
        if profile_forward:
            print(f"Stage 2 writer DB complete in {writer_rep['wall_s']:.2f} s", flush=True)

        # Assemble Stage2-v5.3 feature panel (preserve live Stage-1 `s1_*` aliases BEFORE overwriting fwd_ll; zero pc_sids!)
        cands_with_s1 = _attach_stage1_aliases(cands_df)
        drop_old = [c for c in ("fwd_ll", "fwd_explained", "e2e_rag", "e2e_norag", "e2e_p_absent",
                                "tc_norag", "tc_rag", "tc_bi", "writer", "writer_pmi", "writer_v5", "writer_v5_pmi")
                    if c in cands_with_s1.columns]
        panel = (
            cands_with_s1.drop(drop_old)
            .with_columns(
                pl.Series("fwd_ll", fwd_ll),
                pl.Series("fwd_explained", fwd_ex),
                pl.Series("tc_norag", tc_norag),
                pl.Series("tc_rag", tc_rag),
                pl.Series("tc_bi", tc_bi),
                pl.Series("writer", w_v4),
                pl.Series("writer_pmi", w_v4_pmi),
                pl.Series("writer_v5", w_v5),
                pl.Series("writer_v5_pmi", w_v5_pmi),
            )
            .join(e2e_norag_df, on=["qid", "ik14"], how="left", validate="1:1")
            .join(e2e_rag_df, on=["qid", "ik14"], how="left", validate="1:1")
        )
        acq_queries = _build_acquisition_queries(mat_queries, spectra_store, panel)

        # Score via Kaggle-safe Stage2V5Ranker (bans pc_sids!)
        t_s2r = time.monotonic()
        s2_dir = stage2_bundle or ((bundle / "stage2_v5") if (bundle / "stage2_v5/stage2_v5.json").is_file() else None)
        s2_rep = {"scored": False}
        if s2_dir is not None:
            ranker = Stage2V5Ranker(s2_dir)
            s2_scores = ranker.score_frame(
                panel, acq_queries, fp_sidecar=FpSidecar(fp_dir) if ranker.uses_graph else None,
            )
            panel = panel.with_columns(pl.Series("stage2_v5_score", s2_scores), pl.Series("score", s2_scores))
            s2_rep = {
                "scored": True,
                "tag": ranker.tag,
                "arm": ranker.spec.arm,
                "n_features": len(ranker.spec.names),
                "all_finite": bool(np.isfinite(s2_scores).all()),
                "wall_s": round(time.monotonic() - t_s2r, 2),
            }

        out_parquet = out_dir / "stage2_ranked.parquet"
        panel.write_parquet(out_parquet)

        eng_cols = ("e2e_norag", "e2e_rag", "e2e_p_absent", "fwd_ll", "fwd_explained",
                    "tc_norag", "tc_rag", "tc_bi", "writer", "writer_pmi", "writer_v5", "writer_v5_pmi")
        strict_cols = ("e2e_norag", "e2e_rag", "e2e_p_absent", "fwd_ll", "fwd_explained", "tc_norag", "tc_rag", "tc_bi")
        writer_cols = ("writer", "writer_pmi", "writer_v5", "writer_v5_pmi")
        finite_counts = {
            c: int(np.isfinite(panel[c].cast(pl.Float64).fill_null(float("nan")).to_numpy()).sum())
            for c in eng_cols
        }
        finite_frac = {c: round(finite_counts[c] / max(1, panel.height), 6) for c in eng_cols}
        finite_report = {c: finite_counts[c] == panel.height for c in eng_cols}
        strict_ok = all(finite_report[c] for c in strict_cols)
        writer_ok = all(finite_frac[c] >= 0.99 for c in writer_cols)
        report = {
            "format": "casmi-v7-stage2-7eng-infer-v1",
            "force_fp16": force_fp16,
            "prebuilt_pack": bool(prebuilt_pack),
            "n_queries": len(sel_qids),
            "n_rows": panel.height,
            "max_candidates_per_query": widths["rows"].max(),
            "max_formulas_per_query": formula_width,
            "gpu": torch.cuda.get_device_name(device),
            "wall_s": round(time.monotonic() - t_all, 2),
            "prep_pack_cpu_s": prep_pack_cpu_s,
            "fp_sidecar_cpu_s": fp_sidecar_cpu_s,
            "library_prep_cpu_s": library_prep_cpu_s,
            "all_engine_scores_finite": all(finite_report.values()),
            "strict_engines_100pct_finite": strict_ok,
            "writer_engines_ge_99pct_finite": writer_ok,
            "finite_by_channel": finite_report,
            "finite_fraction_by_channel": finite_frac,
            "fp_sidecar_rows": fp_meta.get("mapped_rows", len(uniq_mol)),
            "e2e_joint_single_backbone": bool(lib_opts),
            "e2e_norag": {
                "wall_s": 0.0 if lib_opts else round(float(e2e_norag_rep["wall_s"]), 2),
                "prep_s": 0.0 if lib_opts else round(float(e2e_norag_rep.get("prep_s", 0.0)), 2),
                "loader_wait_s": 0.0 if lib_opts else round(float(e2e_norag_rep.get("loader_wait_s", 0.0)), 2),
                "omni_event_s": 0.0 if lib_opts else round(float(e2e_norag_rep.get("omni_event_s", 0.0)), 2),
                "iso_event_s": 0.0 if lib_opts else round(float(e2e_norag_rep.get("iso_event_s", 0.0)), 2),
                "reserved_gib": round(float(e2e_norag_rep["reserved_bytes"]) / 2**30, 3),
                "allow_tuned_backbone": bool(e2e_norag_rep.get("allow_tuned_backbone")),
                "p_max_eval": e2e_norag_rep.get("p_max_eval"),
            },
            "e2e_rag": (
                {
                    "wall_s": round(float(e2e_rag_rep["wall_s"]), 2),
                    "prep_s": round(float(e2e_rag_rep.get("prep_s", 0.0)), 2),
                    "loader_wait_s": round(float(e2e_rag_rep.get("loader_wait_s", 0.0)), 2),
                    "omni_event_s": round(float(e2e_rag_rep.get("omni_event_s", 0.0)), 2),
                    "iso_event_s": round(float(e2e_rag_rep.get("iso_event_s", 0.0)), 2),
                    "reserved_gib": round(float(e2e_rag_rep["reserved_bytes"]) / 2**30, 3),
                    "allow_tuned_backbone": bool(e2e_rag_rep.get("allow_tuned_backbone")),
                    "p_max_eval": e2e_rag_rep.get("p_max_eval"),
                }
                if e2e_rag_rep is not None
                else None
            ),
            "forward": fwd_rep,
            "treecross": tc_rep,
            "writers_db": writer_rep,
            "stage2_v5_ranker": s2_rep,
            "usage": scope.report(),
        }
        proof = receipt.receipt(
            {"engines": bundle / "engines.json", "code": Path(__file__)},
            report,
        )
        proof["outputs"] = {"stage2_ranked.parquet": receipt.file_digest(out_parquet)}
        receipt.write(out_dir / "stage2-inference.json", proof)
        print(json.dumps(report, indent=2), flush=True)
        if not strict_ok or not writer_ok or (s2_rep["scored"] and not s2_rep["all_finite"]):
            raise RuntimeError(
                f"finiteness gate failed in Stage-2 7-engine pass: strict_ok={strict_ok}, "
                f"writer_ok={writer_ok}, finite_frac={finite_frac}"
            )
        return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--iso-pack", type=Path, required=True)
    ap.add_argument("--proposals", type=Path, default=None)
    ap.add_argument("--query-store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage2-bundle", type=Path, default=None)
    ap.add_argument("--reference-root", type=Path, default=None)
    ap.add_argument("--hybrid-hits", type=Path, default=None)
    ap.add_argument("--hybrid-queries", type=Path, default=None)
    ap.add_argument("--prebuilt-pack", action="store_true")
    ap.add_argument("--drawings", type=Path, default=None)
    ap.add_argument("--library-sidecar", type=Path, default=None)
    ap.add_argument("--library-inputs", type=Path, default=None)
    ap.add_argument("--library-topology", type=Path, default=None)
    ap.add_argument("--stratified", action="store_true")
    ap.add_argument("--n-queries", type=int, default=4)
    ap.add_argument("--k-limit", type=int, default=64)
    ap.add_argument("--max-formulas", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--native-bf16", action="store_true")
    ap.add_argument("--resident-forward", action="store_true")
    ap.add_argument("--profile-forward", action="store_true")
    args = ap.parse_args()
    run_stage2_v7(
        bundle=args.bundle,
        iso_pack=args.iso_pack,
        proposals_path=args.proposals,
        query_store_dir=args.query_store,
        out_dir=args.out,
        stage2_bundle=args.stage2_bundle,
        reference_root=args.reference_root,
        hybrid_hits=args.hybrid_hits,
        hybrid_queries=args.hybrid_queries,
        prebuilt_pack=args.prebuilt_pack,
        drawings_path=args.drawings,
        library_sidecar=args.library_sidecar,
        library_inputs=args.library_inputs,
        library_topology=args.library_topology,
        stratified=args.stratified,
        n_queries=args.n_queries,
        k_limit=args.k_limit,
        max_formulas=args.max_formulas,
        workers=args.workers,
        force_fp16=not args.native_bf16,
        resident_forward=args.resident_forward,
        profile_forward=args.profile_forward,
    )


if __name__ == "__main__":
    main()
