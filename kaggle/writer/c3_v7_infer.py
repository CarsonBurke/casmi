"""Live 3-engine BF16/T4-FP16 C3 candidate generator & scorer (`active-v7`).

Runs on live acquired spectra + routed queries + incumbent parent shelf:
  1. `analog_v5_24k` `FormulaHead` blind routing (`k128_plus_fh_slot3`, preserving `float64` `adduct_line`)
  2. 3-engine blind C3 decode (configurable budget: `k16_3eng` (6,6,4), `equal_48` (20,20,8), `top_64` (24,24,16)):
     - `analog_v5_24k` (`best_bf16.pt`, `k128_plus_fh_slot3`, 8 waves x 64 = 512 draws, `q_batch=16`)
     - `analog_v4_24k` (`best_bf16.pt`, K128 top-3, 8 waves x 64 = 512 draws, `q_batch=16`)
     - `CoreDecorator-v2` (`best_bf16.pt`, 2-tier 4-close + 4-deep blind cores, 8 cores x 64 = 512 draws)
  3. Fast global 2-stage dedup canonicalization + incumbent novelty dedup (`keys_sharing`)
  4. Unified `analog_v5_24k` & `analog_v4_24k` canonical/PMI rescoring on all novel candidates AND top-1
     incumbent DB references -> emits `V7Placement`-ready `features.parquet` + SHA-256 `writer-inference.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage

if __package__:
    from .c3_analog import META, AnalogBank, acquired_bags
    from .c3_wide_infer import seed_bank
else:
    from c3_analog import META, AnalogBank, acquired_bags
    from c3_wide_infer import seed_bank

POOL_BUDGETS: dict[str, tuple[int, int, int, int]] = {
    # name -> (cap_v4, cap_v5, cap_cd2, max_width)
    "k16_3eng": (6, 6, 4, 16),
    "equal_48": (20, 20, 8, 48),
    "top_64": (24, 24, 16, 64),
}
Q_BATCH = 16
WAVE_WIDTH = 64


def _load_writer_ckpt(ckpt_path: Path, device):
    import torch

    from casmi.aligned.writer import Writer, config_of
    from casmi.denovo.tokens import Vocab

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Writer(config_of(state["config"]), Vocab(tuple(state["vocab"])))
    model.load_state_dict(state["model"], strict=True)
    del state["model"]
    model = model.to(device).eval()
    return model, state


DB_GAP_K = 128


def _extract_precomputed_db_tops(parent_df: pl.DataFrame, qids: list[int]) -> pl.DataFrame | None:
    """Reuse exact Stage-2 K=128 `writer_v5` and `writer` (v4) max scores per query when completely present,
    avoiding redundant K=128 `__DBREF_` rescoring on C3 queries while preserving 100% train/serve parity."""
    if not {"writer_v5", "writer"}.issubset(parent_df.columns):
        return None
    ranked = (
        parent_df.filter(
            pl.col("qid").is_in(qids)
            & pl.col("score").is_finite()
            & pl.col("smiles").is_not_null()
            & pl.col("formula").is_not_null()
        )
        .sort(["qid", "score", "ik14"], descending=[False, True, False])
        .unique(["qid", "ik14"], keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True)
        .head(DB_GAP_K)
    )
    if ranked.is_empty():
        return None
    q_with_db = set(int(q) for q in ranked["qid"].unique().to_list())
    agg = ranked.group_by("qid").agg(
        pl.col("writer_v5").cast(pl.Float64).filter(pl.col("writer_v5").cast(pl.Float64).is_finite()).max().alias("db_v5_top"),
        pl.col("writer").cast(pl.Float64).filter(pl.col("writer").cast(pl.Float64).is_finite()).max().alias("db_v4_top"),
    )
    ok_rows = agg.filter(pl.col("db_v5_top").is_finite() & pl.col("db_v4_top").is_finite())
    if set(int(q) for q in ok_rows["qid"].to_list()) != q_with_db:
        return None
    return ok_rows.select(pl.col("qid").cast(pl.Int64), "db_v5_top", "db_v4_top")


def _blind_shelf_menus(
    parent: pl.DataFrame,
    qids: list[int],
) -> tuple[
    dict[int, list[str]],
    dict[tuple[int, str], list[tuple[str, str, str]]],
    dict[int, list[str]],
    dict[int, list[tuple[str, str]]],
]:
    """Extract blind top-3 formulas, per-(qid, formula) top-4 DB seeds `(ik14, smiles, formula)`,
    top-16 DB donor SMILES, and top-K128 DB `(smiles, formula)` per query strictly from incumbent `score`."""
    from scripts.aligned.w1_c3_rescue import _norm_hill

    ranked = (
        parent.filter(
            pl.col("qid").is_in(qids)
            & pl.col("score").is_finite()
            & pl.col("smiles").is_not_null()
            & pl.col("formula").is_not_null()
        )
        .sort(["qid", "score", "ik14"], descending=[False, True, False])
    )
    top3_f: dict[int, list[str]] = {}
    seeds_by_qf: dict[tuple[int, str], list[tuple[str, str, str]]] = {}
    donors_by_q: dict[int, list[str]] = {}
    top_db: dict[int, list[tuple[str, str]]] = {}
    seen_db_q: dict[int, set[str]] = {}
    seen_ik_qf: dict[tuple[int, str], set[str]] = {}
    for qid, ik14, smi, fm in ranked.select("qid", "ik14", "smiles", "formula").iter_rows():
        q = int(qid)
        ik = str(ik14)
        s = str(smi)
        f = str(fm)
        db_seen = seen_db_q.setdefault(q, set())
        db_list = top_db.setdefault(q, [])
        if len(db_list) < DB_GAP_K and ik not in db_seen:
            db_seen.add(ik)
            db_list.append((s, f))
        dl = donors_by_q.setdefault(q, [])
        if len(dl) < 16 and s not in dl:
            dl.append(s)
        nf = _norm_hill(f)
        fl = top3_f.setdefault(q, [])
        if nf and nf not in fl and len(fl) < 3:
            fl.append(nf)
        for key in ((q, f), (q, nf)):
            if not key[1]:
                continue
            seen = seen_ik_qf.setdefault(key, set())
            sl = seeds_by_qf.setdefault(key, [])
            if len(sl) < 4 and ik not in seen:
                seen.add(ik)
                sl.append((ik, s, f))
    return top3_f, seeds_by_qf, donors_by_q, top_db


def _known_incumbent_keys(parent_df: pl.DataFrame, all_gen: pl.DataFrame, workers: int) -> pl.DataFrame:
    from casmi.chem import keys_sharing

    p_uniq = parent_df.filter(pl.col("smiles").is_not_null()).select(pl.col("qid").cast(pl.Int64), "smiles").unique()
    inc_keys = keys_sharing(
        p_uniq["smiles"].to_list(), all_gen["smiles"].to_list(), workers,
        groups=p_uniq["qid"].to_numpy(), target_groups=all_gen["qid"].to_numpy(),
    ).astype(str)
    return p_uniq.select("qid", key=pl.Series(inc_keys)).filter(pl.col("key") != "").unique()


def _novel(df: pl.DataFrame, scol: str, cap: int, tag: str, count_col: str, known_inc: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty():
        empty_schema: dict[str, pl.DataType] = {
            "qid": pl.Int64, "key": pl.String, "smiles": pl.String, "formula": pl.String,
            scol: pl.Float64 if scol != count_col else pl.Int64,
        }
        if count_col not in empty_schema:
            empty_schema[count_col] = pl.Int64
        empty_schema[f"r_{tag}"] = pl.Int32
        return pl.DataFrame(schema=empty_schema)
    return (
        df.with_columns(pl.col("qid").cast(pl.Int64))
        .rename({"ik14": "key"})
        .join(known_inc, on=["qid", "key"], how="anti")
        .sort(["qid", scol, "key"], descending=[False, True, False])
        .unique(["qid", "key"], keep="first", maintain_order=True)
        .with_columns(pl.col("key").cum_count().over("qid").cast(pl.Int32).alias(f"r_{tag}"))
        .filter(pl.col(f"r_{tag}") <= cap)
    )


def infer_v7(
    *,
    test: Path,
    route: Path,
    ranked: Path,
    v5_ckpt: Path,
    v4_ckpt: Path,
    cd2_ckpt: Path,
    bank: Path,
    teacher: Path,
    formula_index_dir: Path,
    out: Path,
    pool_name: str = "equal_48",
    workers: int = 4,
    force_fp16: bool = False,
    allocator_gib: float = 13.5,
    alternate_v5_ckpt: Path | None = None,
    v5_issue_cap: int | None = None,
    strict_smiles: str = "none",
    temperature: float = 1.0,
) -> dict:
    """Run live C3, issue V5-only candidates, or save an alternate decoder tape."""
    import torch

    import casmi.device as precision

    if v5_issue_cap is not None and (not 1 <= v5_issue_cap <= 48 or alternate_v5_ckpt is not None):
        raise ValueError("V5 issuance requires a cap from 1 to 48 and one checkpoint")
    if pool_name not in POOL_BUDGETS:
        raise ValueError(f"unknown active-v7 pool: {pool_name} (expected {list(POOL_BUDGETS)})")
    cap_v4, cap_v5, cap_cd2, max_w = POOL_BUDGETS[pool_name]
    if not torch.cuda.is_available():
        raise RuntimeError("live active-v7 C3 inference requires CUDA")
    # Patch precision hooks BEFORE importing submodules so every module sees T4-FP16 settings consistently.
    if force_fp16:
        precision.amp_dtype = lambda _device: torch.float16
        precision.inference_autocast_dtype = lambda _device, fp32=False: None if fp32 else torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)

    from casmi.aligned.decorator import CoreDecorator, DecoratorConfig
    from casmi.aligned.score import Candidates, ListReader, plan, write_candidates
    from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows
    from casmi.aligned.writer import N_ELEMENTS, Writer, c_feat_dim, config_of, context_len, evidence_fields
    from casmi.chem import ELEMENT_MASSES, ELEMENTS, hill
    from casmi.cuda_graph import use_expandable_segments
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore
    from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16
    from scripts.aligned.eval_core_decorator import CONTEXT_KEYS, _worker_canon_queries, _worker_prep_cores
    from scripts.aligned.w1_c3_rescue import (
        SLICE_SPEC,
        TOP3_SLICES,
        _assemble_arm,
        _decode_slices,
        _resolve_unique_draws,
    )

    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    actual_mem = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, allocator_gib * 2**30 / actual_mem))

    q_df = pl.read_parquet(route).select(pl.col("qid").cast(pl.UInt32), "spectra", pl.col("p_absent").cast(pl.Float64)).sort("qid")
    qids = q_df["qid"].to_list()
    if not qids:
        if alternate_v5_ckpt is not None or v5_issue_cap is not None:
            raise ValueError("writer replay requires a nonempty frozen route")
        empty = pl.DataFrame(schema={"qid": pl.UInt32, "key": pl.String, "smiles": pl.String, "formula": pl.String})
        empty.write_parquet(out / "features.parquet")
        proof = receipt.receipt(
            {"route": route, "v5_ckpt": v5_ckpt, "v4_ckpt": v4_ckpt, "cd2_ckpt": cd2_ckpt, "bank": bank / META, "code": Path(__file__)},
            {"format": "casmi-c3-v7-3eng-infer-v1", "pool": pool_name, "max_width": max_w, "queries": 0, "rows": 0, "force_fp16": force_fp16, "wall_s": time.monotonic() - started},
        )
        proof["outputs"] = {"features.parquet": receipt.file_digest(out / "features.parquet")}
        receipt.write(out / "writer-inference.json", proof)
        return proof["config"]

    t_setup = time.monotonic()
    parent_schema = pl.scan_parquet(ranked).collect_schema().names()
    p_cols: list = [pl.col("qid").cast(pl.UInt32), "ik14", "smiles", "formula", pl.col("score").cast(pl.Float64)]
    for extra_c in ("writer_v5", "writer"):
        if extra_c in parent_schema:
            p_cols.append(pl.col(extra_c).cast(pl.Float64))
    parent_df = pl.scan_parquet(ranked).select(p_cols).filter(pl.col("qid").is_in(qids)).collect()
    top3_k128, seeds_by_qf, donors_by_q, top_db = _blind_shelf_menus(parent_df, qids)
    precomp_db_tops = _extract_precomputed_db_tops(parent_df, qids)

    analog = AnalogBank(bank, json.loads((bank / META).read_text())["config"]["cohort"])
    vocab = analog.vocab
    spectra_store = SpectrumStore(test / "spectra_store")
    adducts_path = teacher.with_name("adducts.txt") if teacher.is_file() else (teacher / "adducts.txt")
    expected_adducts = tuple(line.strip() for line in adducts_path.read_text().splitlines() if line.strip())
    if tuple(spectra_store.adducts.names) != expected_adducts:
        raise ValueError("live spectra_store adduct vocabulary order differs from signed teacher adducts.txt")
    acquired, own = acquired_bags(spectra_store, q_df["spectra"].to_list(), vocab)
    ids_an, sims_an = analog.retrieve(acquired, own, spectra_store.adducts.names, threads=workers)
    an_list = list(zip(ids_an, sims_an, strict=True))
    an_store = analog.context(spectra_store)
    ctx_pack = SimpleNamespace(
        vocab=vocab,
        **{k: getattr(acquired, k) for k in ("peak_off", "p_mz", "p_w", "s_adduct", "s_ce", "s_pmz", "adduct_deltas")},
        **vars(analog.pack),
    )

    f_mass = np.load(formula_index_dir / "group_mass.npy", mmap_mode="r")
    f_formula = np.load(formula_index_dir / "group_formula.npy", mmap_mode="r")
    timings: dict[str, float] = {"setup_analog_cpu_s": round(time.monotonic() - t_setup, 2)}

    with usage.Scope() as scope, torch.inference_mode(), TemporaryDirectory(prefix="c3-v7-", dir=out) as scratch:
        scratch_p = Path(scratch)
        dtype = precision.inference_autocast_dtype(device, fp32=False)

        # 1) FormulaHead blind routing (k128_plus_fh_slot3) using analog_v5_24k
        t_fh = time.monotonic()
        model_v5, _ = _load_writer_ckpt(v5_ckpt, device)
        cfg = model_v5.config
        fields = evidence_fields(cfg)
        dummy_f = np.zeros((1, N_ELEMENTS), dtype=np.int16)
        ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f = (
            np.asarray(ctx_pack.m_sp), np.asarray(ctx_pack.sp_off), ctx_pack.sp_tok, np.asarray(ctx_pack.m_formula)
        )
        K_ctx, la = cfg.context, context_len(cfg.max_len)
        top3_fh_slot3: dict[int, list[str]] = {}
        for i, q in enumerate(qids):
            rows = hypothesis_rows(ctx_pack, cfg, [own[i]], dummy_f)
            ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
            m0_t = model_v5.neutral_mass_from_pmz(ev_t["s_adduct"], ev_t["s_pmz"])
            m0 = float(m0_t.item())
            tol = max(m0 * 15e-6, 0.005)
            lo = int(np.searchsorted(f_mass, m0 - tol, side="left"))
            hi = int(np.searchsorted(f_mass, m0 + tol, side="right"))
            ff: list[str] = []
            if hi > lo:
                cands = np.asarray(f_formula[lo:hi], dtype=np.int16)
                if len(cands) > 512:
                    cands = cands[np.argsort(np.abs(np.asarray(f_mass[lo:hi], dtype=np.float64) - m0))[:512]]
                ctx_d = {
                    "c_tok": np.full((1, K_ctx, la), cfg.pad, dtype=np.uint8),
                    "c_formula": np.zeros((1, K_ctx, N_ELEMENTS), dtype=np.int16),
                    "c_feat": np.zeros((1, K_ctx, c_feat_dim(cfg)), dtype=np.float32),
                    "p_analog": np.zeros((1, cfg.peaks, K_ctx, 4), dtype=np.float32),
                }
                v = {**rows, **ctx_d}
                nb_m, nb_s = an_list[i]
                fill_analog_slots(v, 0, 0, m0, nb_m, nb_s, ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store)
                ev_an = dict(ev_t) | {k: torch.as_tensor(ctx_d[k], device=device) for k in ctx_d}
                with precision.cuda_autocast(device, dtype):
                    lp = model_v5.score_formulas(torch.as_tensor(cands, device=device), ev_an, blind_mass=m0_t).float().cpu().numpy()
                ff = [hill(dict(zip(ELEMENTS, map(int, cands[j].tolist()), strict=True))) for j in np.argsort(-lp)[:5]]
            kf = top3_k128.get(q, [])
            picked = list(kf[:2])
            for cand in ff:
                if cand not in picked:
                    picked.append(cand)
                    break
            for cand in kf[2:] + ff:
                if len(picked) >= 3:
                    break
                if cand not in picked:
                    picked.append(cand)
            top3_fh_slot3[q] = picked[:3]
        timings["formula_head_gpu_s"] = round(time.monotonic() - t_fh, 2)

        # 2) Build shared simulated DB seed bank for both v4 (K128) & v5 (k128_plus_fh_slot3)
        t_sb = time.monotonic()
        def _slice_plan(top3_map):
            sf, sk, s_triples = [], [], []
            for sid in TOP3_SLICES:
                _, r_idx, kind = SLICE_SPEC[sid]
                fl, sl = [], []
                for q in qids:
                    fs = top3_map.get(q, [])
                    f_str = fs[min(r_idx, len(fs) - 1)] if fs else "CH4"
                    fl.append(f_str)
                    sl.append(seeds_by_qf.get((q, f_str), [])[:4])
                sf.append(fl)
                sk.append(kind)
                s_triples.append(sl)
            return sf, sk, s_triples

        v4_f, v4_k, v4_st = _slice_plan(top3_k128) if v5_issue_cap is None else ([], [], [])
        v5_f, v5_k, v5_st = _slice_plan(top3_fh_slot3)
        uniq_triples = sorted({t for sl in (v4_st + v5_st) for row in sl for t in row})
        t_to_id = {t: i for i, t in enumerate(uniq_triples)}
        if uniq_triples:
            seed_df = pl.DataFrame(
                [(i, t[0], t[1], t[2]) for i, t in enumerate(uniq_triples)],
                schema=["seed", "ik14", "smiles", "formula"],
                orient="row",
            )
            tok_dir = scratch_p / "seed_tokens"
            write_candidates(
                tok_dir,
                seed_df.select(pl.col("seed").cast(pl.String).alias("ik14"), "smiles", "formula"),
                vocab.tokens,
                0,
                workers,
                formulas=True,
            )
            seed_cands = Candidates(tok_dir)
            adducts_path = teacher.with_name("adducts.txt") if teacher.is_file() else (teacher / "adducts.txt")
            teacher_ckpt = teacher / "ema_16477.pt" if teacher.is_dir() else teacher
            db_bank, _ = seed_bank(seed_df, seed_cands.formula, teacher_ckpt, adducts_path, device, workers)
        else:
            seed_cands = None
            db_bank = None
            v4_k = ["lib" if k.startswith("db") else k for k in v4_k]
            v5_k = ["lib" if k.startswith("db") else k for k in v5_k]
        timings["seed_bank_s"] = round(time.monotonic() - t_sb, 2)

        # 3) Decode analog_v5_24k & analog_v4_24k (q_batch=16 for 16G T4 headroom)
        qids_arr = np.asarray(qids, dtype=np.int64)
        if dtype is not None:
            _cast_decoder_bf16(model_v5, dtype)
        v5_plan = (
            vocab, ctx_pack, qids_arr, own, an_store, an_list,
            [formula_counts(fl) for fl in v5_f], v5_k,
            [[[t_to_id[t] for t in row] for row in sl] for sl in v5_st], db_bank, seed_cands,
        )
        strict_arg: bool | str = False if strict_smiles in ("none", "", None) else strict_smiles
        v5_ids, v5_sc, done_v5, rep_v5 = _decode_slices(
            model_v5, *v5_plan, draws_per_slice=WAVE_WIDTH, q_batch=Q_BATCH, tag="v7_live_v5",
            strict_smiles=strict_arg, temperature=temperature,
        )
        del model_v5
        gc.collect()
        torch.cuda.empty_cache()

        if v5_issue_cap is not None:
            t_canon = time.monotonic()
            [unique_v5], resolved, _ = _resolve_unique_draws([v5_ids], vocab.tokens, workers)
            _, rows = _assemble_arm(qids_arr, ["AAAAAAAAAAAAAA"] * len(qids), unique_v5, v5_sc, resolved)
            schema = {
                "qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String,
                "gen_score": pl.Float64, "draw_count": pl.Int64,
            }
            generated_v5 = pl.DataFrame(rows, schema=schema, orient="row")
            known = _known_incumbent_keys(parent_df, generated_v5, workers) if rows else pl.DataFrame()
            issued = _novel(generated_v5, "gen_score", v5_issue_cap, "v5", "draw_count", known)
            output = out / "v5-issued.parquet"
            issued.write_parquet(output)
            proof = receipt.receipt(
                {"route": route, "ranked": ranked, "v5_ckpt": v5_ckpt, "bank": bank / META,
                 "formula_index": [formula_index_dir / name for name in ("group_mass.npy", "group_formula.npy")],
                 "seed_teacher": teacher / "ema_16477.pt" if teacher.is_dir() else teacher,
                 "spectra_store": [spectra_store.path / name for name in (
                     "adducts.txt", "ce.npy", "intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy",
                 )],
                 "code": Path(__file__)},
                {
                    "format": "casmi-v5-issue-v1", "queries": len(qids), "rows": issued.height,
                    "queries_with_offers": issued["qid"].n_unique(), "cap": v5_issue_cap,
                    "force_fp16": force_fp16, "draws": int(v5_sc.size), "completion": float(done_v5.mean()),
                    "timings": timings | {"decode_s": rep_v5["seconds"],
                                           "canonical_issue_s": time.monotonic() - t_canon},
                    "slices_s": rep_v5["slices"], "wall_s": time.monotonic() - started,
                    "allocator_peak_gib": torch.cuda.max_memory_reserved() / 2**30, "usage": scope.report(),
                },
            )
            proof["outputs"] = {output.name: receipt.file_digest(output)}
            receipt.write(out / "writer-inference.json", proof)
            return proof["config"]

        if alternate_v5_ckpt is not None:
            alternative, alt_meta = _load_writer_ckpt(alternate_v5_ckpt, device)
            if alternative.config != cfg or tuple(alt_meta["vocab"]) != vocab.tokens:
                raise ValueError("alternate V5 decoder is incompatible with the frozen V5 formula/context plan")
            if dtype is not None:
                _cast_decoder_bf16(alternative, dtype)
            alt_ids, alt_sc, _, alt_report = _decode_slices(
                alternative, *v5_plan, draws_per_slice=WAVE_WIDTH, q_batch=Q_BATCH, tag="v7_replay_alt_v5",
                strict_smiles=strict_arg, temperature=temperature,
            )
            del alternative
            gc.collect()
            torch.cuda.empty_cache()
            timings["alternate_v5_decode_gpu_s"] = round(float(alt_report["seconds"]), 2)
        del v5_plan

        model_v4, _ = _load_writer_ckpt(v4_ckpt, device)
        if dtype is not None:
            _cast_decoder_bf16(model_v4, dtype)
        v4_ids, v4_sc, _, rep_v4 = _decode_slices(
            model_v4, vocab, ctx_pack, qids_arr, own, an_store, an_list,
            [formula_counts(fl) for fl in v4_f], v4_k,
            [[[t_to_id[t] for t in row] for row in sl] for sl in v4_st],
            db_bank, seed_cands, draws_per_slice=WAVE_WIDTH, q_batch=Q_BATCH, tag="v7_live_v4",
            strict_smiles=strict_arg, temperature=temperature,
        )
        del model_v4, db_bank
        gc.collect()
        torch.cuda.empty_cache()
        timings["v5_decode_gpu_s"] = round(float(rep_v5["seconds"]), 2)
        timings["v4_decode_gpu_s"] = round(float(rep_v4["seconds"]), 2)

        # 4) Build blind 2-tier CoreDecorator-v2 cores & decode
        t_cd_prep = time.monotonic()
        toks = vocab.tokens
        cd_fstrs = [top3_k128.get(q, ["CH4"])[0] for q in qids]
        cd_formulas = formula_counts(cd_fstrs).astype(np.int16)
        core_work = []
        for qi, q in enumerate(qids):
            donors: list[tuple[int, str]] = []
            nb_m, _ = an_list[qi]
            for r_i, m in enumerate(nb_m.tolist()[:16]):
                if m >= 0:
                    sp = int(ref_m_sp[int(m)])
                    a, b = int(ref_sp_off[sp]), int(ref_sp_off[sp + 1])
                    donors.append((r_i, "".join(toks[int(t)] for t in ref_sp_tok[a + 1 : b - 1])))
            for r_i, smi in enumerate(donors_by_q.get(q, [])[:16]):
                donors.append((r_i, smi))
            core_work.append((qi, donors, cd_formulas[qi]))
        core_rows = []
        if workers <= 1:
            core_rows = _worker_prep_cores((core_work, 8, 0.25, False, True))
        else:
            chunks = [(core_work[i::workers], 8, 0.25, False, True) for i in range(workers)]
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver")) as ex:
                for part in ex.map(_worker_prep_cores, chunks):
                    core_rows.extend(part)
        core_rows.sort(key=lambda r: (r[0], -r[6], r[7]))
        timings["cd2_prep_cpu_s"] = round(time.monotonic() - t_cd_prep, 2)
        timings["cd2_decode_gpu_s"] = 0.0
        timings["cd2_canon_cpu_s"] = 0.0

        cd_df = pl.DataFrame(schema={"qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "draws": pl.Int64, "formula": pl.String})
        pair_qi = np.asarray([r[0] for r in core_rows], dtype=np.int32)
        core_smis = [r[1] for r in core_rows]
        cd_ids = np.empty((0, WAVE_WIDTH, 0), dtype=np.uint8)
        cd_dn = np.empty((0, WAVE_WIDTH), dtype=bool)
        if core_rows:
            t_cd_dec = time.monotonic()
            atom_z = np.stack([r[2] for r in core_rows], 0)
            atom_feat = np.stack([r[3] for r in core_rows], 0)
            adj = np.stack([r[4] for r in core_rows], 0)
            core_formula = np.stack([r[5] for r in core_rows], 0)

            ck = torch.load(cd2_ckpt, map_location="cpu", weights_only=False)
            wcfg = config_of(ck["writer_config"])
            dcfg = DecoratorConfig(**ck["dec_config"])
            cd_model = CoreDecorator(Writer(wcfg, vocab), vocab, dcfg)
            cd_model.load_state_dict(ck["model"], strict=True)
            del ck
            cd_model.to(device).eval()

            sel_qi, ev_row = np.unique(pair_qi, return_inverse=True)
            v_ev = hypothesis_rows(ctx_pack, wcfg, [own[int(qi)] for qi in sel_qi], cd_formulas[sel_qi])
            n_sel, la_cd = len(sel_qi), context_len(wcfg.max_len)
            v_ev.update(
                c_tok=np.full((n_sel, wcfg.context, la_cd), wcfg.pad, dtype=np.uint8),
                c_formula=np.zeros((n_sel, wcfg.context, N_ELEMENTS), dtype=np.int16),
                c_feat=np.zeros((n_sel, wcfg.context, c_feat_dim(wcfg)), dtype=np.float32),
                p_analog=np.zeros((n_sel, wcfg.peaks, wcfg.context, 4), dtype=np.float32),
                c_idx=np.zeros(n_sel, dtype=np.int64),
            )
            for i_s, qi in enumerate(sel_qi):
                nb_m, nb_s = an_list[int(qi)]
                q_mass = float(cd_formulas[int(qi)].astype(np.float64) @ ELEMENT_MASSES)
                fill_analog_slots(v_ev, i_s, i_s, q_mass, nb_m, nb_s, ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store, slot_kind=0.0)
            ev_dict = {name: v_ev[name] for name in (*evidence_fields(wcfg), *CONTEXT_KEYS)}
            M, L = len(pair_qi), dcfg.max_edit_len
            cd_ids = np.zeros((M, WAVE_WIDTH, L), dtype=np.uint8)
            cd_dn = np.zeros((M, WAVE_WIDTH), dtype=bool)
            for s0 in range(0, M, 16):
                s1 = min(M, s0 + 16)
                qis = pair_qi[s0:s1].tolist()
                ev_t = {name: torch.as_tensor(val[ev_row[s0:s1]], device=device) for name, val in ev_dict.items()}
                with precision.cuda_autocast(device, dtype):
                    ids_b, _, dn_b = cd_model.sample_batch(
                        torch.as_tensor(cd_formulas[qis], device=device), ev_t,
                        torch.as_tensor(core_formula[s0:s1], device=device),
                        torch.as_tensor(atom_z[s0:s1], device=device),
                        torch.as_tensor(atom_feat[s0:s1], device=device),
                        torch.as_tensor(adj[s0:s1], device=device),
                        draws=WAVE_WIDTH, temperature=1.0, seed=100 + s0,
                    )
                cd_ids[s0:s1] = ids_b
                cd_dn[s0:s1] = dn_b
            del cd_model
            gc.collect()
            torch.cuda.empty_cache()
            timings["cd2_decode_gpu_s"] = round(time.monotonic() - t_cd_dec, 2)

        if alternate_v5_ckpt is not None:
            path = out / "paired-draws.npz"
            np.savez(path, qids=qids_arr, vocab=np.asarray(vocab.tokens),
                     v4_ids=v4_ids, v4_scores=v4_sc, v5_ids=v5_ids, v5_scores=v5_sc,
                     alt_v5_ids=alt_ids, alt_v5_scores=alt_sc, v4_formulas=np.asarray(v4_f), v5_formulas=np.asarray(v5_f),
                     cd2_ids=cd_ids, cd2_done=cd_dn, cd2_pair_qi=pair_qi,
                     cd2_cores=np.asarray(core_smis, dtype=str), cd2_formulas=cd_formulas)
            proof = receipt.receipt(
                {"route": route, "ranked": ranked, "v5_ckpt": v5_ckpt, "alternate_v5_ckpt": alternate_v5_ckpt,
                 "v4_ckpt": v4_ckpt, "cd2_ckpt": cd2_ckpt, "bank": bank / META,
                 "formula_index": formula_index_dir / "meta.json", "code": Path(__file__)},
                {"format": "casmi-c3-v7-paired-draws-v1", "pool": pool_name, "max_width": max_w,
                 "queries": len(qids), "wall_s": time.monotonic() - started,
                 "allocator_peak_gib": torch.cuda.max_memory_reserved() / 2**30,
                 "timings": timings, "usage": scope.report()},
            )
            proof["outputs"] = {path.name: receipt.file_digest(path)}
            receipt.write(out / "paired-draws.json", proof)
            return proof["config"]

        if core_rows:
            t_cd_can = time.monotonic()

            by_qi: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
            for p_i in range(len(pair_qi)):
                by_qi.setdefault(int(pair_qi[p_i]), []).append((core_smis[p_i], cd_ids[p_i], cd_dn[p_i]))
            q_items = [(int(qids[qi]), cd_formulas[qi], by_qi.get(qi, [])) for qi in range(len(qids))]
            cd_c_rows = []
            if workers <= 1:
                part_rows, _, _, _ = _worker_canon_queries((q_items, vocab.tokens))
                cd_c_rows.extend(part_rows)
            else:
                chunks_c = [(q_items[i::workers], vocab.tokens) for i in range(workers)]
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver")) as ex:
                    for part_rows, _, _, _ in ex.map(_worker_canon_queries, chunks_c):
                        cd_c_rows.extend(part_rows)
            if cd_c_rows:
                from rdkit import Chem, RDLogger
                from rdkit.Chem.rdMolDescriptors import CalcMolFormula

                RDLogger.DisableLog("rdApp.*")
                cd_df = pl.DataFrame(cd_c_rows, schema=["qid", "ik14", "smiles", "draws", "core_support"], orient="row")
                fmap = {}
                for s in cd_df["smiles"].unique().to_list():
                    m = Chem.MolFromSmiles(s)
                    fmap[s] = CalcMolFormula(m) if m is not None else ""
                cd_df = cd_df.with_columns(formula=pl.col("smiles").replace_strict(fmap, return_dtype=pl.String)).filter(pl.col("formula") != "")
            timings["cd2_canon_cpu_s"] = round(time.monotonic() - t_cd_can, 2)

        # 5) Global 2-stage dedup canon for v4 + v5 + incumbent novelty dedup via keys_sharing
        t_dedup = time.monotonic()
        [u4, u5], resolved, dedup_st = _resolve_unique_draws([v4_ids, v5_ids], vocab.tokens, workers)
        dummy_tk = ["AAAAAAAAAAAAAA"] * len(qids)
        _, c4_rows = _assemble_arm(qids_arr, dummy_tk, u4, v4_sc, resolved)
        _, c5_rows = _assemble_arm(qids_arr, dummy_tk, u5, v5_sc, resolved)
        gen_schema = {"qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String, "gen_score": pl.Float64, "draw_count": pl.Int64}
        v4_df = pl.DataFrame(c4_rows, schema=gen_schema, orient="row") if c4_rows else pl.DataFrame(schema=gen_schema)
        v5_df = pl.DataFrame(c5_rows, schema=gen_schema, orient="row") if c5_rows else pl.DataFrame(schema=gen_schema)

        all_gen = pl.concat([
            v4_df.select("qid", key=pl.col("ik14"), smiles="smiles"),
            v5_df.select("qid", key=pl.col("ik14"), smiles="smiles"),
            cd_df.select(pl.col("qid").cast(pl.Int64), key=pl.col("ik14"), smiles="smiles"),
        ]).unique(["qid", "key"], keep="first")

        def _write_empty() -> dict:
            empty = pl.DataFrame(schema={"qid": pl.UInt32, "key": pl.String, "smiles": pl.String, "formula": pl.String})
            empty.write_parquet(out / "features.parquet")
            proof = receipt.receipt(
                {"route": route, "v5_ckpt": v5_ckpt, "v4_ckpt": v4_ckpt, "cd2_ckpt": cd2_ckpt, "bank": bank / META, "code": Path(__file__)},
                {
                    "format": "casmi-c3-v7-3eng-infer-v1",
                    "pool": pool_name,
                    "max_width": max_w,
                    "queries": len(qids),
                    "rows": 0,
                    "force_fp16": force_fp16,
                    "wall_s": time.monotonic() - started,
                    "allocator_peak_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "usage": scope.report(),
                },
            )
            proof["outputs"] = {"features.parquet": receipt.file_digest(out / "features.parquet")}
            receipt.write(out / "writer-inference.json", proof)
            return proof["config"]

        if all_gen.is_empty():
            return _write_empty()

        known_inc = _known_incumbent_keys(parent_df, all_gen, workers)

        n4 = _novel(v4_df, "gen_score", cap_v4, "v4", "draw_count", known_inc)
        n5 = _novel(v5_df, "gen_score", cap_v5, "v5", "draw_count", known_inc)
        nc = _novel(cd_df, "draws", cap_cd2, "cd2", "draws", known_inc)

        u_rows = (
            pl.concat([
                n4.select("qid", "key", "smiles", "formula", pl.col("draw_count").cast(pl.Int64).alias("dc"), pl.col("r_v4").cast(pl.Int32).alias("prio")),
                n5.select("qid", "key", "smiles", "formula", pl.col("draw_count").cast(pl.Int64).alias("dc"), pl.col("r_v5").cast(pl.Int32).alias("prio")),
                nc.select("qid", "key", "smiles", "formula", pl.col("draws").cast(pl.Int64).alias("dc"), (pl.col("r_cd2").cast(pl.Int32) + 100).alias("prio")),
            ])
            .sort(["qid", "prio", "key"])
            .group_by(["qid", "key"], maintain_order=True)
            .agg(pl.col("smiles").first(), pl.col("formula").first(), pl.col("dc").sum().alias("draw_count"))
            .join(n4.select("qid", "key", "r_v4", pl.col("draw_count").cast(pl.Int32).alias("dc_v4")), on=["qid", "key"], how="left")
            .join(n5.select("qid", "key", "r_v5", pl.col("draw_count").cast(pl.Int32).alias("dc_v5")), on=["qid", "key"], how="left")
            .join(nc.select("qid", "key", "r_cd2", pl.col("draws").cast(pl.Int32).alias("dc_cd2")), on=["qid", "key"], how="left")
            .with_columns(
                r_v4=pl.col("r_v4").fill_null(999).cast(pl.Int32),
                r_v5=pl.col("r_v5").fill_null(999).cast(pl.Int32),
                r_cd2=pl.col("r_cd2").fill_null(999).cast(pl.Int32),
                dc_v4=pl.col("dc_v4").fill_null(0).cast(pl.Int32),
                dc_v5=pl.col("dc_v5").fill_null(0).cast(pl.Int32),
                dc_cd2=pl.col("dc_cd2").fill_null(0).cast(pl.Int32),
            )
            .sort(["qid", "key"])
        )
        if u_rows.is_empty():
            return _write_empty()
        timings["dedup_canon_cpu_s"] = round(time.monotonic() - t_dedup, 2)

        # 6) Score all novel candidates (+ K=128 DB refs ONLY if Stage-2 didn't already supply exact writer_v5/writer!)
        t_rs_prep = time.monotonic()
        reused_stage2_db = precomp_db_tops is not None
        if reused_stage2_db:
            rescore_table = u_rows.select("qid", pl.col("key").alias("ik14"), "smiles", "formula").sort("qid", maintain_order=True)
        else:
            db_ref_list = [
                (int(q), f"__DBREF_{int(q)}_{j}", smi, fm)
                for q in qids
                for j, (smi, fm) in enumerate(top_db.get(q, []))
            ]
            db_ref_schema = {"qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String}
            db_ref_rows = pl.DataFrame(db_ref_list, schema=db_ref_schema, orient="row") if db_ref_list else pl.DataFrame(schema=db_ref_schema)
            rescore_table = pl.concat([
                u_rows.select("qid", pl.col("key").alias("ik14"), "smiles", "formula"),
                db_ref_rows,
            ]).sort("qid", maintain_order=True)
        rs_dir = scratch_p / "rescore_cands"
        write_candidates(rs_dir, rescore_table, vocab.tokens, 0, workers, formulas=True)
        rs_store = Candidates(rs_dir)
        cand_idx = rs_store.rows(rescore_table["ik14"])
        q_arr = rescore_table["qid"].to_numpy()
        bounds = np.flatnonzero(np.r_[True, q_arr[1:] != q_arr[:-1], True])
        q_ord = q_arr[bounds[:-1]]
        q_to_pos = {int(q): i for i, q in enumerate(qids)}
        sp_ord = [own[q_to_pos[int(q)]] for q in q_ord.tolist()]
        an_ord = [an_list[q_to_pos[int(q)]] for q in q_ord.tolist()]
        timings["rescore_write_cpu_s"] = round(time.monotonic() - t_rs_prep, 2)

        for tag, ckpt_p in (("v5", v5_ckpt), ("v4", v4_ckpt)):
            t_tag = time.monotonic()
            mdl, _ = _load_writer_ckpt(ckpt_p, device)
            gpool = torch.cuda.graph_pool_handle()
            reader = ListReader(mdl, device, lambda g=gpool: g, prior=(tag == "v5"))
            sc = reader.read(plan(ctx_pack, mdl.config, rs_store, cand_idx, bounds, sp_ord, rs_store.formula[cand_idx],
                                  random=False, analogs=(an_store, an_ord, ctx_pack)))
            rescore_table = rescore_table.with_columns(pl.Series(f"{tag}_canon", np.asarray(sc["writer_canon"], dtype=np.float64)).fill_nan(None))
            if tag == "v5":
                rescore_table = rescore_table.with_columns(pl.Series("v5_pmi", np.asarray(sc["writer_pmi"], dtype=np.float64)).fill_nan(None))
            del mdl, reader
            gc.collect()
            torch.cuda.empty_cache()
            timings[f"rescore_{tag}_gpu_s"] = round(time.monotonic() - t_tag, 2)

        if reused_stage2_db:
            assert precomp_db_tops is not None
            db_scores = precomp_db_tops
            gen_scores = rescore_table.select("qid", pl.col("ik14").alias("key"), "v5_canon", "v5_pmi", "v4_canon")
        else:
            db_scores = (
                rescore_table.filter(pl.col("ik14").str.starts_with("__DBREF_"))
                .group_by("qid")
                .agg(
                    pl.col("v5_canon").filter(pl.col("v5_canon").is_finite()).max().alias("db_v5_top"),
                    pl.col("v4_canon").filter(pl.col("v4_canon").is_finite()).max().alias("db_v4_top"),
                )
            )
            gen_scores = rescore_table.filter(~pl.col("ik14").str.starts_with("__DBREF_")).select(
                "qid", pl.col("ik14").alias("key"), "v5_canon", "v5_pmi", "v4_canon"
            )
        features = (
            u_rows.join(gen_scores, on=["qid", "key"], validate="1:1")
            .join(db_scores, on="qid", how="left", validate="m:1")
            .join(q_df.select(pl.col("qid").cast(pl.Int64), "p_absent"), on="qid", how="left", validate="m:1")
            .with_columns(
                v5_gap=pl.col("v5_canon") - pl.col("db_v5_top"),
                v4_gap=pl.col("v4_canon") - pl.col("db_v4_top"),
                qid=pl.col("qid").cast(pl.UInt32),
            )
            .filter(pl.col("v5_canon").is_finite() & pl.col("v4_canon").is_finite())
            .sort(["qid", "v5_canon", "key"], descending=[False, True, False])
            .with_columns(rank=pl.col("key").cum_count().over("qid").cast(pl.UInt32))
        )
        features.write_parquet(out / "features.parquet")
        proof = receipt.receipt(
            {"route": route, "v5_ckpt": v5_ckpt, "v4_ckpt": v4_ckpt, "cd2_ckpt": cd2_ckpt, "bank": bank / META, "code": Path(__file__)},
            {
                "format": "casmi-c3-v7-3eng-infer-v1",
                "pool": pool_name,
                "max_width": max_w,
                "queries": len(qids),
                "rows": features.height,
                "force_fp16": force_fp16,
                "reused_stage2_db_scores": bool(reused_stage2_db),
                "rescore_rows": rescore_table.height,
                "wall_s": time.monotonic() - started,
                "v5_decode_s": rep_v5["seconds"],
                "v4_decode_s": rep_v4["seconds"],
                "timings": timings,
                "dedup": dedup_st,
                "allocator_peak_gib": torch.cuda.max_memory_reserved() / 2**30,
                "usage": scope.report(),
            },
        )
        proof["outputs"] = {"features.parquet": receipt.file_digest(out / "features.parquet")}
        receipt.write(out / "writer-inference.json", proof)
        return proof["config"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("test", "route", "ranked", "v5-ckpt", "v4-ckpt", "cd2-ckpt", "bank", "teacher", "formula-index-dir", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--pool-name", choices=tuple(POOL_BUDGETS), default="equal_48")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force-fp16", action="store_true")
    ap.add_argument("--allocator-gib", type=float, default=13.5)
    ap.add_argument("--v5-issue-cap", type=int, help="issue up to this many V5-only novel keys per query")
    ap.add_argument("--strict-smiles", choices=("none", "grammar", "constrained"), default="none")
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()
    res = infer_v7(**vars(args))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
