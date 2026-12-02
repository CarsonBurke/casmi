"""Stage 1 & Stage 2 pure-GPU PMI-guided C3 decoder (zero CPU RDKit inside the GPU lease -> >=80% GPU busy).

Decodes formula-constrained samples under PMI guidance:
    p_w(y | S, F) proportional to p(y | S, F)^(1+w) / p(y | F)^w
for `clean_z` (`novel_z` z_np + z_other, n=738) and `np500` (n=500), saving compact `.npz` token + score archives
for CPU canonicalization/ranking (`stage1_guided_eval.py`). Supports:
  - Multi-query batching (`--q-batch 2`, so 1024 sequences run in lockstep on the GPU -> higher SM occupancy),
  - Fast single-cache decoding when `w == 0.0` (skips redundant autoregressive prior pass; exact `writer_prior` is
    computed in seconds during `--rescore-dir` via `ListReader(prior=True)`),
  - Full Stage 2 `config.context > 0` analog conditioning (`--analog-store`, `--analog-mode {none,mixed,noe180,placebo}`)
    for both decoding and canonical rescoring.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.aligned.analog_store import AnalogStore
from casmi.aligned.holdout import NOVEL_Z
from casmi.aligned.holdout import queries as holdout_queries
from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, STRUCTURES, Acquired, WriterPack
from casmi.aligned.score import Candidates, ListReader, _cuda, plan
from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows
from casmi.aligned.writer import c_feat_dim, context_len, evidence_fields
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES
from casmi.cuda_graph import compiled
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.device import cuda_autocast, inference_autocast_dtype
from casmi.inverse.annotate import formula_counts
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]
NP500_DIR = DATA_ROOT / "data/tmp/verifier_20261122/np500"
NP500_SPECTRA = DATA_ROOT / "data/bench/np-series/input-v1/input/spectra_store"
NOVEL_Z_PATH = DATA_ROOT / "data/aligned/holdouts/novel_z.parquet"
STRUCTURES_PATH = DATA_ROOT / "data/corpus/structures.parquet"
ENCODE = 64
CHUNK = 23
PLACEBO_SHIFT = 17


def _load_analog_list(store_path: Path | None, panel_name: str, mode: str, qids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]] | None:
    if store_path is None or mode == "none":
        return None
    name = f"{panel_name}_noe180" if mode == "noe180" else panel_name
    df = pl.read_parquet(store_path / "eval_analogs" / f"{name}.parquet")
    by_q: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for qid, nb, sf, sl in df.iter_rows():
        by_q[int(qid)] = (
            np.asarray(nb, np.int32),
            np.stack([np.asarray(sf, np.float32), np.asarray(sl, np.float32)], -1),
        )
    empty = (np.full(0, -1, np.int32), np.zeros((0, 2), np.float32))
    out = [by_q.get(int(q), empty) for q in qids.tolist()]
    if mode == "placebo" and len(out) > 1:
        shift = PLACEBO_SHIFT % len(out) or 1
        out = out[shift:] + out[:shift]
    return out


def _external_acquired(spectra: SpectrumStore, q_spectra: list[np.ndarray], vocab, peaks: int) -> tuple[Acquired, list[np.ndarray]]:
    flat = np.unique(np.concatenate([s for s in q_spectra if len(s)])) if any(len(s) for s in q_spectra) else np.zeros(0, np.int64)
    valid = flat[spectra.adduct_id[flat] >= 0]
    remap = np.full(len(spectra), -1, np.int64)
    remap[valid] = np.arange(len(valid), dtype=np.int64)
    mapped = []
    for s in q_spectra:
        if len(s) == 0:
            mapped.append(np.zeros(0, np.int64))
        else:
            r = remap[s]
            mapped.append(r[r >= 0])
    return Acquired.of(spectra, valid, vocab, peaks=peaks), mapped


def _load_clean_z(pack: WriterPack, max_spectra: int) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], pl.DataFrame]:
    hq = holdout_queries(pack, NOVEL_Z_PATH).filter(pl.col("pool").is_in(["z_np", "z_other"])).sort("qid")
    truths = pl.read_parquet(STRUCTURES_PATH, columns=["mol_id", "smiles", "key", "formula"]).join(
        hq.select(pl.col("mol_id").cast(pl.UInt32)), on="mol_id", how="right", maintain_order="right"
    )
    qids = hq["qid"].to_numpy().astype(np.int64)
    formula = formula_counts(truths["formula"].to_list())
    spectra = [np.asarray(x, np.int64)[:max_spectra] for x in hq["spectra"].to_list()]
    meta = hq.select("qid", "pool", "mol_id").with_columns(
        smiles=truths["smiles"], key=truths["key"], formula=truths["formula"]
    )
    return qids, formula, spectra, meta


def _load_np500(vocab, peaks_cap: int, max_spectra: int) -> tuple[Acquired, np.ndarray, np.ndarray, list[np.ndarray], pl.DataFrame]:
    t = pl.read_parquet(NP500_DIR / "queries.parquet").sort("qid")
    rows = (
        pl.read_parquet(NP500_DIR / "rows.parquet", columns=["qid", "smiles", "ik14", "key_truth", "formula", "is_true"])
        .filter("is_true")
        .unique("qid")
        .with_columns(key=pl.coalesce("key_truth", "ik14"))
    )
    t = t.join(rows.select("qid", "smiles", "key", "formula"), on="qid", how="inner").sort("qid")
    sp_store = SpectrumStore(NP500_SPECTRA)
    raw = [np.asarray(x, np.int64)[:max_spectra] for x in t["spectra"].to_list()]
    acq, spectra = _external_acquired(sp_store, raw, vocab, peaks=peaks_cap)
    qids = t["qid"].to_numpy().astype(np.int64)
    formula = formula_counts(t["formula"].to_list())
    meta = t.select("qid", "smiles", "key", "formula").with_columns(pool=pl.lit("np500"))
    return acq, qids, formula, spectra, meta


def _fill_context_chunk(rows: dict[str, np.ndarray], config, formulas: np.ndarray,
                        an_store: AnalogStore | None, an_chunk: list[tuple[np.ndarray, np.ndarray]] | None,
                        ref_pack: WriterPack) -> dict[str, np.ndarray]:
    n = len(formulas)
    K = config.context
    la = context_len(config.max_len)
    ctx = {
        "c_tok": np.full((n, K, la), config.pad, dtype=np.uint8),
        "c_formula": np.zeros((n, K, formulas.shape[1]), dtype=np.int16),
        "c_feat": np.zeros((n, K, c_feat_dim(config)), dtype=np.float32),
        "p_analog": np.zeros((n, config.peaks, K, 4), dtype=np.float32),
    }
    if an_store is not None and an_chunk is not None:
        v = {**rows, **ctx}
        el_mass = np.asarray(ELEMENT_MASSES, np.float64)
        ref_m_sp = np.asarray(ref_pack.m_sp)
        ref_sp_off = np.asarray(ref_pack.sp_off)
        ref_sp_tok = ref_pack.sp_tok
        ref_m_f = np.asarray(ref_pack.m_formula)
        for i in range(n):
            nb_m, nb_s = an_chunk[i]
            q_mass = float(formulas[i].astype(np.float64) @ el_mass)
            fill_analog_slots(v, i, i, q_mass, nb_m, nb_s, ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store)
    return ctx


def _sample_prefixes(workspace, heavy, hydrogens, stops, outputs, timing):
    """Fill each successive draw block once and account for its completed host readback."""
    start = 0
    for i, stop in enumerate(stops):
        before = time.perf_counter()
        block = workspace.sample_rounds(heavy, (stop - start) // workspace.width, hydrogens=hydrogens)
        for target, value in zip(outputs, block, strict=True):
            target[:, start:stop] = value.numpy().reshape(workspace.q_batch, stop - start, *target.shape[2:])[
                :len(target)
            ]
        timing[i] += time.perf_counter() - before
        start = stop


def _formula_size_order(formula):
    """Put similar heavy-atom inventories together for lockstep decoding."""
    heavy_counts = formula.sum(axis=1) - formula[:, ELEMENT_INDEX["H"]]
    return np.argsort(heavy_counts, kind="stable")


def decode_panel(model, vocab, source_pack, ref_pack: WriterPack, qids: np.ndarray, formula: np.ndarray,
                 spectra: list[np.ndarray], ws_list: list[float], draws: int, width: int, q_batch: int,
                 out_dir: Path, panel_name: str, ws_cache: dict, *,
                 an_store: AnalogStore | None = None, an_list: list[tuple[np.ndarray, np.ndarray]] | None = None,
                 prior_on_w0: bool = False, seed: int = 0, grouped_cross: bool = False,
                 strict_smiles: bool | str = False, temperature: float = 1.0,
                 posterior: torch.Tensor | None = None,
                 prefix_draws: tuple[int, ...] = (), group_formula_size: bool = False,
                 on_draw_batch=None) -> dict:
    device = next(model.parameters()).device
    dtype = inference_autocast_dtype(device, fp32=False)
    has_ctx = model.config.context > 0
    need_prior = prior_on_w0 or any(w != 0.0 for w in ws_list)
    if need_prior and "encode_prior" not in ws_cache:
        ws_cache["encode_prior"] = compiled(model.encode_formula, variants=8, fullgraph=True, dynamic=None)
    if not has_ctx:
        encode_cond = ws_cache.setdefault("encode_cond", compiled(model.encode, variants=8, fullgraph=True, dynamic=None))
    counts = torch.as_tensor(formula, device=device)
    heavy = model.heavy(counts)
    use_grammar = strict_smiles not in (False, "none", None)
    hydrogens = counts[:, ELEMENT_INDEX["H"]] if use_grammar else None
    rounds = -(-draws // width)
    actual_draws = rounds * width
    if prefix_draws and (tuple(sorted(set(prefix_draws))) != prefix_draws
                         or prefix_draws[0] <= 0 or prefix_draws[-1] != draws):
        raise ValueError("timed prefixes must be increasing and cover the requested archive")
    prefix_blocks = tuple(-(-n // width) * width for n in prefix_draws)
    stops = tuple(sorted(set(prefix_blocks)))
    n = len(qids)
    L = model.config.max_len
    fields = evidence_fields(model.config)

    # Pre-encode all query memories once (shared across all w values!).
    t0 = time.monotonic()
    mem_cond_all, mask_cond_all, mem_prior_all, mask_prior_all = [], [], [], []
    ctx_mem_all, ctx_mask_all = [], []
    peaks_start = 1 + model.config.spectra
    for a in range(0, n, ENCODE):
        z = min(a + ENCODE, n)
        part = slice(a, z)
        rows = hypothesis_rows(source_pack, model.config, spectra[part], formula[part])
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
        with cuda_autocast(device, dtype):
            if has_ctx:
                ctx_np = _fill_context_chunk(rows, model.config, formula[part], an_store,
                                             an_list[part] if an_list is not None else None, ref_pack)
                c_tok = torch.as_tensor(ctx_np["c_tok"], device=device)
                c_f = torch.as_tensor(ctx_np["c_formula"], device=device)
                c_feat = torch.as_tensor(ctx_np["c_feat"], device=device)
                p_an = torch.as_tensor(ctx_np["p_analog"], device=device)
                c_present = (c_tok != model.config.pad).any(-1)
                mc, mkc = model.encode(counts[part], **ev_t, p_analog=p_an, c_present=c_present)
                cm, cmk = model.encode_context(counts[part], mc[:, peaks_start:], c_tok, c_f, c_feat, p_an, p_w=ev_t["p_w"])
                ctx_mem_all.append(cm.clone())
                ctx_mask_all.append(cmk.clone())
            else:
                mc, mkc = encode_cond(counts[part], **ev_t)
            if posterior is not None:
                extra = model.posterior_memory(posterior[part]).to(mc.dtype)
                mc = torch.cat((mc, extra), dim=1)
                mkc = torch.cat((mkc, torch.ones_like(extra[..., 0], dtype=torch.bool)), dim=1)
            if need_prior:
                mp, mkp = ws_cache["encode_prior"](counts[part])
                mem_prior_all.append(mp.clone())
                mask_prior_all.append(mkp.clone())
        mem_cond_all.append(mc.clone())
        mask_cond_all.append(mkc.clone())
    mem_cond = torch.cat(mem_cond_all, 0)
    mask_cond = torch.cat(mask_cond_all, 0)
    mem_prior = torch.cat(mem_prior_all, 0) if need_prior else None
    mask_prior = torch.cat(mask_prior_all, 0) if need_prior else None
    ctx_mem = torch.cat(ctx_mem_all, 0) if has_ctx else None
    ctx_mask = torch.cat(ctx_mask_all, 0) if has_ctx else None
    if prefix_draws:
        torch.cuda.synchronize(device)
    enc_s = time.monotonic() - t0
    row_order = _formula_size_order(formula) if group_formula_size else None
    gather = torch.as_tensor(row_order, device=device) if row_order is not None else None
    restore = np.argsort(row_order) if row_order is not None else slice(None)

    stats = {"panel": panel_name, "queries": n, "draws": actual_draws, "q_batch": q_batch,
             "strict_smiles": strict_smiles, "group_formula_size": group_formula_size, "encode_s": enc_s, "arms": {}}
    for w in ws_list:
        tw = time.monotonic()
        tag = f"{panel_name}_w{w:.2f}".replace(".", "p")
        out_path = out_dir / f"{tag}.npz"
        if out_path.exists():
            stats["arms"][tag] = {"skipped": True}
            continue
        use_prior = bool(w != 0.0 or prior_on_w0)
        ws_key = ("gws", q_batch, width, use_prior, has_ctx, grouped_cross, strict_smiles, temperature)
        gws: GuidedDecodeWorkspace | None = ws_cache.get(ws_key)
        ids_out = np.empty((n, actual_draws, L), dtype=np.uint8)
        sc_out = np.empty((n, actual_draws), dtype=np.float32)
        sp_out = np.empty((n, actual_draws), dtype=np.float32)
        done_out = np.empty((n, actual_draws), dtype=bool)
        timings = np.zeros(len(stops))
        if gws is not None:
            gws.set_guidance(w)
            gws.rng.manual_seed(seed)
        done_q = 0
        for a in range(0, n, q_batch):
            z = min(a + q_batch, n)
            bs = z - a
            idx = gather[a:z] if gather is not None else torch.arange(a, z, device=device)
            if bs < q_batch:
                idx = torch.cat((idx, idx[-1:].expand(q_batch - bs)), 0)
            mc_b, mkc_b = mem_cond[idx], mask_cond[idx]
            mp_b = mem_prior[idx] if use_prior else None
            mkp_b = mask_prior[idx] if use_prior else None
            cm_b = ctx_mem[idx] if has_ctx else None
            cmk_b = ctx_mask[idx] if has_ctx else None
            hv_b = heavy[idx]
            if gws is None:
                # Close any other cached decode workspace first so VRAM stays minimal.
                for old_k in [k for k in list(ws_cache) if isinstance(k, tuple) and k[0] == "gws"]:
                    ws_cache.pop(old_k).close()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gws = GuidedDecodeWorkspace(
                    model, vocab, mc_b, mkc_b, mp_b, mkp_b, model.token_atoms,
                    width=width, length=L, guidance=w, temperature=temperature, graph_chunk=CHUNK,
                    ctx_mem=cm_b, ctx_mask=cmk_b, use_prior=use_prior, compact_cross=(q_batch > 1),
                    grouped_cross=(grouped_cross and q_batch > 1), strict_smiles=strict_smiles,
                )
                gws.rng.manual_seed(seed)
                ws_cache[ws_key] = gws
            else:
                gws.update_memory(mc_b, mkc_b, mp_b, mkp_b, cm_b, cmk_b)
            batch_out = tuple(x[a:z] for x in (ids_out, sc_out, sp_out, done_out))
            if prefix_draws:
                _sample_prefixes(gws, hv_b, hydrogens[idx] if use_grammar else None,
                                 stops, batch_out, timings)
            else:
                block = gws.sample_rounds(
                    hv_b, rounds, hydrogens=hydrogens[idx] if use_grammar else None,
                )
                for target, value in zip(batch_out, block, strict=True):
                    target[:] = value.numpy().reshape(q_batch, actual_draws, *target.shape[2:])[:bs]
            if on_draw_batch is not None:
                rows = row_order[a:z] if row_order is not None else np.arange(a, z)
                on_draw_batch(rows, batch_out)
            done_q = z
            if done_q % 128 < q_batch or done_q == n:
                print(f"[{tag}] {done_q}/{n} queries, {time.monotonic() - tw:.1f}s", flush=True)
        ids_out, sc_out, sp_out, done_out = (x[restore] for x in (ids_out, sc_out, sp_out, done_out))
        # Charge gathering, cross-KV staging and restoration to every serving prefix.
        other_s = max(0., time.monotonic() - tw - float(timings.sum()))
        np.savez(out_path, qids=qids, ids=ids_out, score_cond=sc_out, score_prior=sp_out, done=done_out)
        stats["arms"][tag] = {"seconds": time.monotonic() - tw, "complete_share": float(done_out.mean()), "use_prior": use_prior}
        if prefix_draws:
            elapsed = dict(zip(stops, other_s + timings.cumsum(), strict=True))
            stats["arms"][tag]["prefix_s"] = {n: elapsed[stop] for n, stop in zip(prefix_draws, prefix_blocks, strict=True)}
            stats["arms"][tag]["prefix_attempts"] = dict(zip(prefix_draws, prefix_blocks, strict=True))
    return stats


def rescore_canonical(model, pack: WriterPack, cands_dir: Path, out_dir: Path, *,
                      analog_store: Path | None = None, analog_mode: str = "none") -> dict:
    """Score deduplicated canonical generated structures with ListReader(prior=True) on exact DB footing."""
    device = next(model.parameters()).device
    pool = torch.cuda.graph_pool_handle()
    reader = ListReader(model, device, lambda: pool, prior=True)
    cap = PEAKS_LOSSLESS if model.config.lossless else PEAKS
    an_store = AnalogStore(analog_store) if (model.config.context > 0 and analog_store is not None and analog_mode != "none") else None

    hq = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool").is_in(["z_np", "z_other"]))
    z_sp = {int(q): np.asarray(s, np.int64) for q, s in hq.select("qid", "spectra").iter_rows()}

    sp_store = SpectrumStore(NP500_SPECTRA)
    np_q = pl.read_parquet(NP500_DIR / "queries.parquet").sort("qid")
    np_raw = [np.asarray(x, np.int64) for x in np_q["spectra"].to_list()]
    np_acq, np_mapped = _external_acquired(sp_store, np_raw, pack.vocab, peaks=cap)
    np_sp = {int(q): s for q, s in zip(np_q["qid"].to_list(), np_mapped, strict=True)}

    res = {}
    for sub in sorted(cands_dir.iterdir()):
        if not sub.is_dir() or not (sub / "table.parquet").exists():
            continue
        t0 = time.monotonic()
        t = pl.read_parquet(sub / "table.parquet")
        store = Candidates(sub)
        cand = store.rows(t["ik14"])
        qid = t["qid"].to_numpy()
        bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
        is_np500 = sub.name.startswith("np500")
        src = np_acq if is_np500 else pack
        sp_map = np_sp if is_np500 else z_sp
        qids_ord = qid[bounds[:-1]]
        spectra = [sp_map[int(q)] for q in qids_ord]
        analogs = None
        if an_store is not None:
            an_list = _load_analog_list(analog_store, "np500" if is_np500 else "clean_z", analog_mode, qids_ord)
            analogs = (an_store, an_list, pack)
        scores = reader.read(plan(src, model.config, store, cand, bounds, spectra, store.formula[cand],
                                  random=False, analogs=analogs))
        t.with_columns(
            writer_canon=pl.Series(scores["writer_canon"]).fill_nan(None),
            writer_prior=pl.Series(scores["writer_prior"]).fill_nan(None),
            writer_pmi=pl.Series(scores["writer_pmi"]).fill_nan(None),
        ).write_parquet(out_dir / f"{sub.name}_canon.parquet")
        res[sub.name] = {"rows": t.height, "seconds": time.monotonic() - t0}
        print(f"[rescore {sub.name}] {t.height} rows in {res[sub.name]['seconds']:.1f}s", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", default="clean_z,np500")
    ap.add_argument("--ws", default="0.0", help="comma-separated PMI guidance weights w")
    ap.add_argument("--draws", type=int, default=512)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--q-batch", type=int, default=2, help="queries decoded simultaneously per CUDA graph")
    ap.add_argument("--prior-on-w0", action="store_true", help="also run autoregressive prior pass when w=0")
    ap.add_argument("--analog-store", type=Path, default=None)
    ap.add_argument("--analog-mode", choices=("none", "mixed", "noe180", "placebo"), default="none")
    ap.add_argument("--strict-smiles", choices=("none", "grammar", "constrained"), default="none")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--rescore-dir", type=Path, default=None, help="if set, rescore canonicalized generated cands instead")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    model, state, _ = _cuda(args.run)
    pack = WriterPack(args.pack)
    if model.config.lossless and "peaks_kept" in pack.build and not pack.build.get("isotopes", False):
        raise ValueError(f"lossless model requires isotope-annotated 128-peak pack, got {args.pack}")

    with usage.Scope() as scope, torch.inference_mode():
        if args.rescore_dir is not None:
            report = {"run": str(args.run), "analog_mode": args.analog_mode,
                      "rescore": rescore_canonical(model, pack, args.rescore_dir, args.out,
                                                   analog_store=args.analog_store, analog_mode=args.analog_mode)}
        else:
            ws_list = [float(x) for x in args.ws.split(",") if x.strip()]
            panels = [p.strip() for p in args.panels.split(",") if p.strip()]
            an_store = AnalogStore(args.analog_store) if (model.config.context > 0 and args.analog_store is not None and args.analog_mode != "none") else None
            ws_cache: dict = {}
            report: dict = {"run": str(args.run), "step": int(state["step"]), "lossless": bool(model.config.lossless),
                            "context": int(model.config.context), "analog_mode": args.analog_mode,
                            "draws": args.draws, "q_batch": args.q_batch, "ws": ws_list, "panels": {}}
            strict_arg: bool | str = False if args.strict_smiles == "none" else args.strict_smiles
            if "clean_z" in panels:
                qids, formula, spectra, meta = _load_clean_z(pack, model.config.spectra)
                meta.write_parquet(args.out / "clean_z_meta.parquet")
                an_list = _load_analog_list(args.analog_store, "clean_z", args.analog_mode, qids) if an_store is not None else None
                report["panels"]["clean_z"] = decode_panel(
                    model, pack.vocab, pack, pack, qids, formula, spectra, ws_list, args.draws, args.width, args.q_batch,
                    args.out, "clean_z", ws_cache, an_store=an_store, an_list=an_list, prior_on_w0=args.prior_on_w0,
                    strict_smiles=strict_arg, temperature=args.temperature,
                )
            if "np500" in panels:
                cap = PEAKS_LOSSLESS if model.config.lossless else PEAKS
                acq, qids, formula, spectra, meta = _load_np500(pack.vocab, cap, model.config.spectra)
                meta.write_parquet(args.out / "np500_meta.parquet")
                an_list = _load_analog_list(args.analog_store, "np500", args.analog_mode, qids) if an_store is not None else None
                report["panels"]["np500"] = decode_panel(
                    model, pack.vocab, acq, pack, qids, formula, spectra, ws_list, args.draws, args.width, args.q_batch,
                    args.out, "np500", ws_cache, an_store=an_store, an_list=an_list, prior_on_w0=args.prior_on_w0,
                    strict_smiles=strict_arg, temperature=args.temperature,
                )
            for k in list(ws_cache):
                if isinstance(k, tuple) and k[0] == "gws":
                    ws_cache.pop(k).close()

    report["seconds"] = time.monotonic() - t0
    report["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    report["scope"] = scope.report()
    tag = "rescore_summary.json" if args.rescore_dir is not None else "decode_summary.json"
    (args.out / tag).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
