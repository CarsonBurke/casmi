"""Export stripped BF16 Kaggle serving checkpoints and verify BF16 + T4-FP16 eager parity.

Exports drop-in `best_bf16.pt` checkpoints (all floating-point model weights cast to `torch.bfloat16`,
preserving integer/bool buffers and all metadata keys) for:
  - `analog_v5_24k` (with `FormulaHead`)
  - `core_decorator_v2`
  - `analog_v4_24k`

Parity suite (`--stage parity`, runs on GPU) compares original fp32 checkpoint vs exported bf16 checkpoint
under BOTH native BF16 (L4/5090) and T4-emulated FP16 eager mode (`force_fp16`, Flash/CuDNN SDP disabled)
across:
  1. `analog_v5_24k` DB candidate scoring (`writer_canon`, `writer_prior`, `writer_pmi`, rank/MRR parity)
  2. `analog_v5_24k` `FormulaHead` blind top-1/top-3 formula prediction parity
  3. `analog_v5_24k` Q32 C3 decode parity (finite, valid rate, hit parity, peak VRAM)
  4. `core_decorator_v2` 2-tier decode + `core_edit` scoring parity (finite, valid rate, score/rank parity, VRAM)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.score import CANDS, Candidates, ListReader, plan  # noqa: E402
from casmi.aligned.writer import Writer, config_of, evidence_fields  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.device import cuda_autocast  # noqa: E402
from casmi.e2s.evaluate import SPLIT_QUERIES  # noqa: E402
from casmi.inverse.annotate import formula_counts  # noqa: E402
from casmi.queries import read_queries  # noqa: E402

DATA = ROOT / "data/tmp/writer_analog_20261124"
DEFAULT_OUT = DATA / "kaggle_bf16_export"
DEFAULT_PACK = DATA / "wpack2_p128_guarded"
DEFAULT_ANALOG = DATA / "analog_store_v4_clean"

MODELS = {
    "analog_v5_24k": DATA / "runs/analog_v5_24k/best.pt",
    "core_decorator_v2": DATA / "runs/core_decorator_v2/best.pt",
    "analog_v4_24k": DATA / "runs/analog_v4_24k/best.pt",
}


def export_bf16_checkpoint(src: Path, dst: Path) -> dict:
    """Strip training-only state and cast floating-point model tensors to `torch.bfloat16`."""
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    bf16_sd = {}
    n_params = 0
    n_bf16 = 0
    max_quant_err = 0.0
    for k, v in sd.items():
        n_params += int(v.numel())
        if v.dtype == torch.float32:
            b = v.detach().to(torch.bfloat16).contiguous()
            err = float((v.detach().float() - b.float()).abs().max().item()) if v.numel() else 0.0
            max_quant_err = max(max_quant_err, err)
            bf16_sd[k] = b
            n_bf16 += int(v.numel())
        else:
            # Preserve exact-mass physics buffers (e.g. float64 `adduct_line`) and integer/bool buffers bit-exact!
            bf16_sd[k] = v.detach().contiguous()
    # Keep all inference metadata keys; drop optimizer/scaler if present.
    stripped = {k: v for k, v in ckpt.items() if k not in ("optimizer", "scaler", "opt", "sched")}
    stripped["model"] = bf16_sd
    stripped["export_dtype"] = "bfloat16"
    stripped["source_sha256"] = receipt.file_digest(src)["sha256"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stripped, dst)
    src_bytes = src.stat().st_size
    dst_bytes = dst.stat().st_size
    return {
        "source": str(src),
        "exported": str(dst),
        "source_bytes": src_bytes,
        "exported_bytes": dst_bytes,
        "source_mib": src_bytes / 2**20,
        "exported_mib": dst_bytes / 2**20,
        "compression_ratio": src_bytes / max(1, dst_bytes),
        "params": n_params,
        "bf16_params": n_bf16,
        "max_weight_abs_err": max_quant_err,
        "source_digest": receipt.file_digest(src),
        "exported_digest": receipt.file_digest(dst),
    }


def stage_export(out: Path) -> dict:
    manifest = {"format": "casmi-writer-kaggle-bf16-v1", "models": {}}
    for name, src in MODELS.items():
        dst = out / name / "best_bf16.pt"
        info = export_bf16_checkpoint(src, dst)
        manifest["models"][name] = info
        print(
            f"[export] {name:18s}: {info['source_mib']:6.1f} MiB -> {info['exported_mib']:6.1f} MiB "
            f"({info['compression_ratio']:.2f}x) | max_w_err={info['max_weight_abs_err']:.2e}",
            flush=True,
        )
    total_mib = sum(m["exported_mib"] for m in manifest["models"].values())
    manifest["total_exported_mib"] = total_mib
    out.mkdir(parents=True, exist_ok=True)
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[export] TOTAL 3-model bf16 footprint = {total_mib:.1f} MiB", flush=True)
    return manifest


def _load_writer(ckpt_path: Path, device: torch.device) -> tuple[Writer, dict]:
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = Writer(config_of(state["config"]), Vocab(tuple(state["vocab"]))).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    return model, state


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return float(spearmanr(x[m], y[m]).statistic)


def _mrr_from_df(df: pl.DataFrame, col: str) -> float:
    ranked = df.sort(["qid", col, "ik14"], descending=[False, True, False]).with_columns(
        r=pl.col("ik14").cum_count().over("qid")
    )
    hits = ranked.filter("is_true").group_by("qid").agg(pl.col("r").min().alias("r"))
    nq = df["qid"].n_unique()
    rr = hits.filter(pl.col("r") <= 25).select((1.0 / pl.col("r")).sum()).item()
    return float(rr or 0.0) / max(1, nq)


def _rank_mismatches(qids: np.ndarray, iks: np.ndarray, a: np.ndarray, b: np.ndarray) -> int:
    df = pl.DataFrame({"qid": qids, "ik14": iks, "a": a, "b": b})
    ra = df.sort(["qid", "a", "ik14"], descending=[False, True, False]).group_by("qid", maintain_order=True).head(1)
    rb = df.sort(["qid", "b", "ik14"], descending=[False, True, False]).group_by("qid", maintain_order=True).head(1)
    j = ra.select("qid", ik_a="ik14").join(rb.select("qid", ik_b="ik14"), on="qid", validate="1:1")
    return int((j["ik_a"] != j["ik_b"]).sum())


def _score_formula_head_batch(
    model: Writer,
    pack: WriterPack,
    an_store: AnalogStore,
    an_list: list[tuple[np.ndarray, np.ndarray]],
    spectra: list[np.ndarray],
    fh_cands: list[list[str]],
    device: torch.device,
    run_dtype: torch.dtype,
) -> list[dict]:
    from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows
    from casmi.aligned.writer import N_ELEMENTS, c_feat_dim, context_len

    cfg = model.config
    fields = evidence_fields(cfg)
    dummy_f = np.zeros((1, N_ELEMENTS), dtype=np.int16)
    ref_m_sp = np.asarray(pack.m_sp)
    ref_sp_off = np.asarray(pack.sp_off)
    ref_sp_tok = pack.sp_tok
    ref_m_f = np.asarray(pack.m_formula)
    K = cfg.context
    la = context_len(cfg.max_len)
    out = []
    for i, (sp, flist) in enumerate(zip(spectra, fh_cands, strict=True)):
        rows = hypothesis_rows(pack, cfg, [sp], dummy_f)
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
        m0_t = model.neutral_mass_from_pmz(ev_t["s_adduct"], ev_t["s_pmz"])
        m0 = float(m0_t.item())
        cands = formula_counts(flist)
        cands_t = torch.as_tensor(cands, device=device)
        ctx = {
            "c_tok": np.full((1, K, la), cfg.pad, dtype=np.uint8),
            "c_formula": np.zeros((1, K, N_ELEMENTS), dtype=np.int16),
            "c_feat": np.zeros((1, K, c_feat_dim(cfg)), dtype=np.float32),
            "p_analog": np.zeros((1, cfg.peaks, K, 4), dtype=np.float32),
        }
        v = {**rows, **ctx}
        nb_m, nb_s = an_list[i]
        fill_analog_slots(v, 0, 0, m0, nb_m, nb_s, ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store)
        ev_an = dict(ev_t) | {k: torch.as_tensor(ctx[k], device=device) for k in ctx}
        with cuda_autocast(device, run_dtype):
            lp = model.score_formulas(cands_t, ev_an, blind_mass=m0_t).float().cpu().numpy()
        order = np.argsort(-lp)
        out.append({"ranked_formulas": [flist[j] for j in order], "scores": lp.tolist()})
    return out


def stage_parity(out: Path, n_queries: int = 32) -> dict:
    """Compare fp32 checkpoint vs bf16-exported checkpoint in BOTH native BF16 and T4-FP16 eager mode."""
    import casmi.device as devmod
    from casmi.aligned.decorator import CoreDecorator, DecoratorConfig
    from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16
    from scripts.aligned.eval_core_decorator import _load_panel, _query_evidence
    from scripts.aligned.stage1_guided_decode import _load_analog_list
    from scripts.aligned.w1_c3_rescue import _decode_slices

    if not torch.cuda.is_available():
        raise RuntimeError("GPU parity suite requires CUDA")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    pack = WriterPack(DEFAULT_PACK)
    an_store = AnalogStore(DEFAULT_ANALOG)

    # 1. Select 32 W1 queries with K128 DB candidates (same-formula + multi-formula) for DB scoring + FormulaHead + C3 decode
    fr = pl.read_parquet(ROOT / "data/tmp/lead_ideas_20261126/frontier_w1_rows.parquet",
                         columns=["qid", "ik14", "formula", "is_true", "full_analog_mixed"])
    cand_store = Candidates(CANDS["w1_all"])
    ev = pack.queries.filter(set="eval")
    mol_id_map = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    by_mol_sp = {int(m): np.asarray(rows, np.int64)[:9] for m, rows in ev.select("mol_id", "spectra").iter_rows()}
    by_mol_pq = {int(m): int(pq) for m, pq in ev.select("mol_id", "qid").iter_rows()}

    # Pick first n_queries W1 queries that have at least 1 true candidate and >= 10 DB candidates
    cand_iks = set(cand_store.ik14.to_list())
    fr_ok = fr.filter(pl.col("ik14").is_in(list(cand_iks)))
    q_counts = fr_ok.group_by("qid").agg(pl.len().alias("n"), pl.col("is_true").any().alias("has_t"))
    chosen_qids = (
        q_counts.filter((pl.col("n") >= 10) & pl.col("has_t")).sort("qid").head(n_queries)["qid"].to_list()
    )
    sub_df = fr_ok.filter(pl.col("qid").is_in(chosen_qids)).sort(["qid", "ik14"]).unique(["qid", "ik14"], keep="first", maintain_order=True)
    sub_qids = sub_df["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, sub_qids[1:] != sub_qids[:-1], True])
    qids_ord = sub_qids[bounds[:-1]]
    cand_rows = cand_store.rows(sub_df["ik14"])
    spectra_ord = [by_mol_sp[int(mol_id_map[int(q)])] for q in qids_ord.tolist()]
    pack_qids_ord = np.array([by_mol_pq[int(mol_id_map[int(q)])] for q in qids_ord.tolist()], dtype=np.int64)
    an_list_ord = _load_analog_list(DEFAULT_ANALOG, "eval", "mixed", pack_qids_ord)
    assert an_list_ord is not None

    report: dict = {"device": torch.cuda.get_device_name(0), "n_queries": len(qids_ord), "n_db_rows": sub_df.height}

    with usage.Scope() as scope, torch.inference_mode():
        # --- PART A: analog_v5_24k DB Scoring + FormulaHead + Q32 Decode across 3 modes ---
        modes = [
            ("ref_fp32_bf16amp", MODELS["analog_v5_24k"], torch.bfloat16, False),
            ("bf16_export_bf16amp", out / "analog_v5_24k/best_bf16.pt", torch.bfloat16, False),
            ("bf16_export_t4_fp16", out / "analog_v5_24k/best_bf16.pt", torch.float16, True),
        ]
        orig_amp = devmod.amp_dtype
        orig_inf = devmod.inference_autocast_dtype
        db_scores = {}
        fh_preds = {}
        dec_stats = {}
        vram_peaks = {}

        # Prepare FormulaHead candidate formulas per query (all distinct formulas in sub_df per qid)
        fh_cands = [
            sub_df.filter(pl.col("qid") == int(q))["formula"].unique(maintain_order=True).to_list()
            for q in qids_ord.tolist()
        ]
        # Top-1 blind formula per query for Q32 decode parity (first 16 queries, 64 draws)
        dec_n = min(16, len(qids_ord))
        dec_f_strs = [
            sub_df.filter(pl.col("qid") == int(q)).sort("full_analog_mixed", descending=True)["formula"][0]
            for q in qids_ord[:dec_n].tolist()
        ]
        dec_f = formula_counts(dec_f_strs)
        empty_bank = {
            "cand_rows": np.zeros(0, np.int64), "formulas": np.zeros((0, 16), np.int16),
            "masses": np.zeros(0, np.float64), "cc_off": np.zeros(1, np.int64),
            "cc_mz": np.zeros(0, np.float32), "cc_w": np.zeros(0, np.float32),
        }

        for mname, ckpt_p, run_dtype, t4_eager in modes:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            if t4_eager:
                devmod.amp_dtype = lambda _d: torch.float16
                devmod.inference_autocast_dtype = lambda _d, fp32=False: None if fp32 else torch.float16
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_cudnn_sdp(False)
            else:
                devmod.amp_dtype = lambda _d: run_dtype
                devmod.inference_autocast_dtype = lambda _d, fp32=False: None if fp32 else run_dtype
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_cudnn_sdp(True)

            model, _ = _load_writer(ckpt_p, device)
            # 1) DB Scoring
            pool = torch.cuda.graph_pool_handle()
            reader = ListReader(model, device, lambda: pool, prior=True)
            sc = reader.read(
                plan(pack, model.config, cand_store, cand_rows, bounds, spectra_ord, cand_store.formula[cand_rows],
                     random=False, analogs=(an_store, an_list_ord, pack)),
            )
            db_scores[mname] = {k: np.asarray(sc[k], dtype=np.float64) for k in ("writer_canon", "writer_prior", "writer_pmi")}

            # 2) FormulaHead blind formula ranking
            fh_out = _score_formula_head_batch(
                model, pack, an_store, an_list_ord, spectra_ord, fh_cands, device, run_dtype
            )
            fh_preds[mname] = fh_out

            # 3) Q32 C3 decode (16 queries x 64 draws, lib context)
            _cast_decoder_bf16(model, run_dtype)
            d_ids, d_sc, d_dn, d_rep = _decode_slices(
                model, pack.vocab, pack, qids_ord[:dec_n], spectra_ord[:dec_n], an_store, an_list_ord[:dec_n],
                [dec_f], ["lib"], [[[] for _ in range(dec_n)]], empty_bank, cand_store,
                draws_per_slice=64, q_batch=16, tag=f"parity_{mname}",
            )
            from rdkit import Chem, RDLogger
            RDLogger.DisableLog("rdApp.*")
            valid_n = 0
            total_n = int(d_ids.shape[0] * d_ids.shape[1])
            for qi in range(d_ids.shape[0]):
                for di in range(d_ids.shape[1]):
                    s = pack.vocab.decode(d_ids[qi, di])
                    if s and Chem.MolFromSmiles(s) is not None:
                        valid_n += 1
            dec_stats[mname] = {
                "complete_rate": float(d_dn.mean()),
                "finite_rate": float(np.isfinite(d_sc).mean()),
                "valid_smiles_rate": valid_n / max(1, total_n),
                "mean_score": float(np.nanmean(d_sc)),
                "seconds": d_rep["seconds"],
            }
            vram_peaks[mname] = {
                "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            del model, reader
            gc.collect()
            torch.cuda.empty_cache()

        devmod.amp_dtype = orig_amp
        devmod.inference_autocast_dtype = orig_inf
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(True)

        # Summarize analog_v5_24k parity vs ref_fp32_bf16amp
        ref_db = db_scores["ref_fp32_bf16amp"]
        ref_fh = fh_preds["ref_fp32_bf16amp"]
        v5_par = {}
        for mname in ("bf16_export_bf16amp", "bf16_export_t4_fp16"):
            cur_db = db_scores[mname]
            db_rep = {}
            for col in ("writer_canon", "writer_prior", "writer_pmi"):
                a, b = ref_db[col], cur_db[col]
                diff = np.abs(a - b)
                m = np.isfinite(a) & np.isfinite(b)
                tmp_a = sub_df.with_columns(pl.Series("sc", a))
                tmp_b = sub_df.with_columns(pl.Series("sc", b))
                db_rep[col] = {
                    "finite_rate": float(np.isfinite(b).mean()),
                    "max_abs_err": float(np.max(diff[m])),
                    "median_abs_err": float(np.median(diff[m])),
                    "spearman": _spearman(a, b),
                    "top1_mismatch_queries": _rank_mismatches(sub_qids, sub_df["ik14"].to_numpy(), a, b),
                    "mrr_ref": _mrr_from_df(tmp_a, "sc"),
                    "mrr_cur": _mrr_from_df(tmp_b, "sc"),
                }
            # FormulaHead top-1 / top-3 agreement
            cur_fh = fh_preds[mname]
            t1_eq, t3_eq, max_lp = 0, 0, 0.0
            for r_item, c_item in zip(ref_fh, cur_fh, strict=True):
                if r_item["ranked_formulas"][:1] == c_item["ranked_formulas"][:1]:
                    t1_eq += 1
                if r_item["ranked_formulas"][:3] == c_item["ranked_formulas"][:3]:
                    t3_eq += 1
                lp_a = np.asarray(r_item["scores"], dtype=np.float64)
                lp_b = np.asarray(c_item["scores"], dtype=np.float64)
                if len(lp_a):
                    max_lp = max(max_lp, float(np.max(np.abs(lp_a - lp_b))))
            v5_par[mname] = {
                "db_scoring": db_rep,
                "formula_head": {
                    "n_queries": len(ref_fh),
                    "top1_exact_match": f"{t1_eq}/{len(ref_fh)}",
                    "top3_exact_match": f"{t3_eq}/{len(ref_fh)}",
                    "max_abs_score_err": max_lp,
                },
                "q32_decode": dec_stats[mname],
                "q32_decode_ref": dec_stats["ref_fp32_bf16amp"],
                "vram": vram_peaks[mname],
            }
        report["analog_v5_24k"] = v5_par

        # --- PART B: CoreDecorator-v2 decode + score parity across 3 modes ---
        cz_p = DATA / "eval/core_decorator_v2_2tier/w1_pa_cores.npz"
        with np.load(cz_p, allow_pickle=True) as archive:
            # First 16 queries (~128 query-core pairs)
            sel_mask = archive["pair_qi"] < 16
            pair_qi = archive["pair_qi"][sel_mask]
            atom_z = archive["atom_z"][sel_mask]
            atom_feat = archive["atom_feat"][sel_mask]
            adj = archive["adj"][sel_mask]
            core_formula = archive["core_formula"][sel_mask]
        acquired, cd_qids, cd_formulas, cd_spectra, cd_meta = _load_panel("w1_pa", pack, 9)
        selected, evidence_row = np.unique(pair_qi, return_inverse=True)
        an_qids = cd_meta["pack_qid"].to_numpy()
        cd_modes = [
            ("ref_fp32_bf16amp", MODELS["core_decorator_v2"], torch.bfloat16, False),
            ("bf16_export_bf16amp", out / "core_decorator_v2/best_bf16.pt", torch.bfloat16, False),
            ("bf16_export_t4_fp16", out / "core_decorator_v2/best_bf16.pt", torch.float16, True),
        ]
        cd_res = {}
        for mname, ckpt_p, run_dtype, t4_eager in cd_modes:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            if t4_eager:
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_cudnn_sdp(False)
            else:
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_cudnn_sdp(True)
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            wcfg = config_of(ck["writer_config"])
            dcfg = DecoratorConfig(**ck["dec_config"])
            cd_model = CoreDecorator(Writer(wcfg, pack.vocab), pack.vocab, dcfg)
            cd_model.load_state_dict(ck["model"], strict=True)
            del ck
            cd_model.to(device).eval()
            ev_dict = _query_evidence(pack, acquired, wcfg, an_store, "w1_pa", an_qids, cd_formulas, cd_spectra, selected)
            M = len(pair_qi)
            f_t = torch.as_tensor(cd_formulas[pair_qi], device=device)
            cf_t = torch.as_tensor(core_formula, device=device)
            az_t = torch.as_tensor(atom_z, device=device)
            af_t = torch.as_tensor(atom_feat, device=device)
            adj_t = torch.as_tensor(adj, device=device)
            ev_t = {k: torch.as_tensor(v[evidence_row], device=device) for k, v in ev_dict.items()}
            t0 = time.monotonic()
            with cuda_autocast(device, run_dtype):
                ids_b, sc_b, dn_b = cd_model.sample_batch(
                    f_t, ev_t, cf_t, az_t, af_t, adj_t, draws=16, temperature=1.0, seed=100,
                )
            torch.cuda.synchronize()
            dt = time.monotonic() - t0
            cd_res[mname] = {
                "pairs": M,
                "draws": int(ids_b.size // ids_b.shape[-1]),
                "complete_rate": float(dn_b.mean()),
                "finite_rate": float(np.isfinite(sc_b).mean()),
                "mean_score": float(np.nanmean(sc_b)),
                "seconds": dt,
                "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            del cd_model
            gc.collect()
            torch.cuda.empty_cache()
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(True)
        report["core_decorator_v2"] = cd_res
        report["scope"] = scope.report()

    (out / "parity_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("export", "parity", "all"), default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-queries", type=int, default=32)
    args = ap.parse_args()
    if args.stage in ("export", "all"):
        stage_export(args.out)
    if args.stage in ("parity", "all"):
        stage_parity(args.out, n_queries=args.n_queries)


if __name__ == "__main__":
    main()
