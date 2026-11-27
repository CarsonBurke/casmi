"""End-to-end active-v6 Stage-3 verifier W1 replay of the 3-engine C3 portfolio
(`analog_v4_24k` + `analog_v5_24k/k128_plus_fh_slot3` + 2-tier `CoreDecorator-v2`).

Completes all 549 active-v6 prefix queries (`route_rank 1..550`, zero missing actions,
100% label-free blind nomination), deduplicates against the full incumbent W1 shelf,
packs & scores the unified Top-64 novel pool ONCE with Omni V4 (FP16) + E2E v7 +
`analog_v5_24k` + `analog_v4_24k`, and runs exact 5-fold family-OOF `WidePlacement`
composed with the disjoint frozen active-v6 suffix (`route_rank 551..1375`).
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.c3_placement import ACTIONS, CAP, SLOTS, WIDTHS, decide, positions, standardize, top_candidates  # noqa: E402
from casmi.aligned.c3_wide_placement import feature_arrays as wide_feature_arrays  # noqa: E402
from casmi.aligned.decorator import CoreDecorator, DecoratorConfig  # noqa: E402
from casmi.aligned.core_edit import MAX_CORE_ATOMS, core_graph_arrays, extract_two_tier_cores  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.score import CANDS, Candidates, ListReader, _cuda, plan, write_candidates  # noqa: E402
from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows  # noqa: E402
from casmi.aligned.writer import N_ELEMENTS, Writer, c_feat_dim, config_of, context_len, evidence_fields  # noqa: E402
from casmi.chem import ELEMENT_MASSES, ELEMENTS, hill, keys_sharing  # noqa: E402
from casmi.compile_cache import grant  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.device import cuda_autocast, inference_autocast_dtype  # noqa: E402
from casmi.e2s.evaluate import SPLIT_QUERIES  # noqa: E402
from casmi.inverse.annotate import formula_counts  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16, _simulate_db_seed_bank  # noqa: E402
from scripts.aligned.eval_core_decorator import CONTEXT_KEYS, _mol_smiles, _worker_canon_queries, _worker_prep_cores  # noqa: E402
from scripts.aligned.stage1_guided_decode import _load_analog_list  # noqa: E402
from scripts.aligned.w1_c3_rescue import (  # noqa: E402
    DEFAULT_ANALOG,
    DEFAULT_FR_W1,
    DEFAULT_PACK,
    DEFAULT_TEACHER_CKPT,
    SLICE_SPEC,
    TOP3_SLICES,
    _assemble_arm,
    _decode_slices,
    _norm_hill,
    _resolve_unique_draws,
)
from scripts.c3_rerank import exposure, native, w1  # noqa: E402
from scripts.c3_rerank.widen_report import scope_table  # noqa: E402
from scripts.editsearch.c3_w1_oof_placement import exact_geometry, expected_cost, placements  # noqa: E402
from scripts.editsearch.c3_w1_writer_issue import baseline, sources  # noqa: E402
from scripts.iso_unified.evaluate import paired  # noqa: E402
from scripts.kaggle.c3_live_placement import fit as fit_placement  # noqa: E402

DATA = ROOT / "data/tmp/writer_analog_20261124"
DEFAULT_OUT = DATA / "w1_active_v6_3eng"
RUN_V4 = DATA / "runs/analog_v4_24k"
RUN_V5 = DATA / "runs/analog_v5_24k"
CKPT_CD2 = DATA / "runs/core_decorator_v2/best.pt"
V4_DIR = DATA / "w1_c3_rescue_v4_24k"
V5_DIR = DATA / "w1_c3_rescue_v5_24k"
CD2_W1PA = DATA / "eval/core_decorator_v2_2tier/w1_pa_cands.parquet"
FORMULA_INDEX = ROOT / "data/cache/formula_index"
SPECTRUM_STORE = ROOT / "data/corpus/spectra_store"
ACTIVE_V6_Q = ROOT / "data/tmp/kaggle_c3_live_20261126/active-v6-calibration-parity/query.parquet"
PREFIX_PLAN = ROOT / "data/tmp/c3_open_20261126/oof_final/writer-multi-guarded.parquet"
PREFIX_GUARD = ROOT / "data/tmp/c3_open_20261126/oof_h1/w1-acquisition.parquet"
PREFIX_PRIOR = ROOT / "data/tmp/c3_open_20261126/issuance/full-read/blind-per-query.parquet"
BAGS_P = ROOT / "data/tmp/lead_ideas_20261126/frontier_w1_bags.parquet"


def _prefix_rosters() -> tuple[list[int], list[int], list[int]]:
    pref_qids = sorted(pl.read_parquet(PREFIX_PLAN)["qid"].to_list())
    have_v45 = set(pl.read_parquet(V5_DIR / "w1_rescue_meta.parquet")["qid"].to_list())
    eb = pl.read_parquet(ROOT / "data/tmp/lead_ideas_20261126/error_budget_w1.parquet")
    have_cd2 = set(eb.filter(pl.col("full_loss_parent_absent") > 0)["qid"].to_list())
    miss_v45 = sorted(q for q in pref_qids if q not in have_v45)
    miss_cd2 = sorted(q for q in pref_qids if q not in have_cd2)
    return pref_qids, miss_v45, miss_cd2


def _blind_k128_top3_and_seeds(qids: list[int]) -> tuple[dict[int, list[str]], dict[tuple[int, str], list[str]], dict[int, list[str]]]:
    """Strictly label-free top-3 formulas, per-(qid, formula) top-4 DB seeds, and top-16 DB donors from K128."""
    fr = (
        pl.scan_parquet(DEFAULT_FR_W1)
        .select("qid", "ik14", "formula", "full_analog_mixed")
        .filter(pl.col("qid").is_in(qids) & pl.col("full_analog_mixed").is_finite() & pl.col("formula").is_not_null())
        .collect()
        .sort(["qid", "full_analog_mixed", "ik14"], descending=[False, True, False])
    )
    top3_f: dict[int, list[str]] = {}
    seeds_by_qf: dict[tuple[int, str], list[str]] = {}
    donors_by_q: dict[int, list[str]] = {}
    for qid, ik14, fm, _ in fr.iter_rows():
        q = int(qid)
        ik = str(ik14)
        f = str(fm)
        d = donors_by_q.setdefault(q, [])
        if len(d) < 16 and ik not in d:
            d.append(ik)
        fl = top3_f.setdefault(q, [])
        nf = _norm_hill(f)
        if nf and nf not in fl and len(fl) < 3:
            fl.append(nf)
        for key in ((q, f), (q, nf)):
            if not key[1]:
                continue
            s = seeds_by_qf.setdefault(key, [])
            if len(s) < 4 and ik not in s:
                s.append(ik)
    return top3_f, seeds_by_qf, donors_by_q


def stage_prep_cores(out: Path, workers: int) -> None:
    """CPU Stage 1: build strictly blind 2-tier CoreDecorator-v2 cores for the 335 missing prefix queries."""
    t0 = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    _, _, miss_cd2 = _prefix_rosters()
    pack = WriterPack(DEFAULT_PACK)
    an_store = AnalogStore(DEFAULT_ANALOG)
    toks = pack.vocab.tokens
    top3_f, _, donors_by_q = _blind_k128_top3_and_seeds(miss_cd2)

    ev = pack.queries.filter(set="eval")
    mol_id_map = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    by_mol_pq = {int(m): int(pq) for m, pq in ev.select("mol_id", "qid").iter_rows()}
    pack_qids = np.array([by_mol_pq[int(mol_id_map[q])] for q in miss_cd2], dtype=np.int64)
    an_list = _load_analog_list(DEFAULT_ANALOG, "eval", "mixed", pack_qids)
    assert an_list is not None

    cands = Candidates(CANDS["w1_all"])
    uniq_iks = sorted({ik for iks in donors_by_q.values() for ik in iks})
    cand_rows = cands.rows(pl.Series("ik14", uniq_iks))
    ik_to_smi: dict[str, str] = {}
    for ik, cr in zip(uniq_iks, cand_rows.tolist(), strict=True):
        if cr < 0:
            continue
        sp = int(cands.sp[cr])
        if sp >= int(cands.sp[cr + 1]):
            continue
        a, b = int(cands.off[sp]), int(cands.off[sp + 1])
        ik_to_smi[ik] = "".join(toks[int(t)] for t in cands.tok[a + 1 : b - 1])

    f_strs = [top3_f.get(q, ["CH4"])[0] for q in miss_cd2]
    formulas = formula_counts(f_strs).astype(np.int16)
    work = []
    for qi, qid in enumerate(miss_cd2):
        donors: list[tuple[int, str]] = []
        nb_m, _ = an_list[qi]
        for r_i, m in enumerate(nb_m.tolist()[:16]):
            if m >= 0:
                donors.append((r_i, _mol_smiles(pack, int(m))))
        for r_i, ik in enumerate(donors_by_q.get(qid, [])[:16]):
            smi = ik_to_smi.get(ik)
            if smi:
                donors.append((r_i, smi))
        work.append((qi, donors, formulas[qi]))

    w = min(workers, grant())
    chunks = [(work[i::w], 8, 0.25, False, True) for i in range(w)]
    rows = []
    with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("forkserver")) as ex:
        for part in ex.map(_worker_prep_cores, chunks):
            rows.extend(part)
    rows.sort(key=lambda r: (r[0], -r[6], r[7]))
    np.savez(
        out / "miss_cd2_cores.npz",
        qids=np.array(miss_cd2, dtype=np.int64),
        pack_qids=pack_qids,
        formulas=formulas,
        pair_qi=np.array([r[0] for r in rows], dtype=np.int32),
        core_smis=np.array([r[1] for r in rows], dtype=object),
        atom_z=np.stack([r[2] for r in rows], 0),
        atom_feat=np.stack([r[3] for r in rows], 0),
        adj=np.stack([r[4] for r in rows], 0),
        core_formula=np.stack([r[5] for r in rows], 0),
    )
    q_cov = len(set(r[0] for r in rows))
    print(f"[prep_cores] {q_cov}/{len(miss_cd2)} queries covered | {len(rows)} pairs in {time.monotonic()-t0:.1f}s", flush=True)


def stage_decode_missing(out: Path) -> None:
    """GPU Stage 2: FormulaHead + v4_24k + v5_24k (286 q) + CoreDecorator-v2 (335 q) blind decode."""
    from casmi.aligned.pack import FormulaIndex

    if not torch.cuda.is_available():
        raise RuntimeError("decode_missing requires CUDA")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    _, miss_v45, _ = _prefix_rosters()
    pack = WriterPack(DEFAULT_PACK)
    an_store = AnalogStore(DEFAULT_ANALOG)
    cand_store = Candidates(CANDS["w1_all"])
    top3_k128, seeds_by_qf, _ = _blind_k128_top3_and_seeds(miss_v45)

    ev = pack.queries.filter(set="eval")
    mol_id_map = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    by_mol_sp = {int(m): np.asarray(rows, np.int64)[:9] for m, rows in ev.select("mol_id", "spectra").iter_rows()}
    by_mol_pq = {int(m): int(pq) for m, pq in ev.select("mol_id", "qid").iter_rows()}

    qids_45 = np.array(miss_v45, dtype=np.int64)
    spectra_45 = [by_mol_sp[int(mol_id_map[q])] for q in miss_v45]
    pq_45 = np.array([by_mol_pq[int(mol_id_map[q])] for q in miss_v45], dtype=np.int64)
    an_45 = _load_analog_list(DEFAULT_ANALOG, "eval", "mixed", pq_45)
    assert an_45 is not None

    with usage.Scope() as scope, torch.inference_mode():
        t0 = time.monotonic()
        # 1) FormulaHead blind routing on miss_v45 -> k128_plus_fh_slot3
        model_v5, _, _ = _cuda(RUN_V5)
        dtype = inference_autocast_dtype(device, fp32=False)
        cfg = model_v5.config
        fields = evidence_fields(cfg)
        fidx = FormulaIndex(DEFAULT_PACK)
        f_mass = np.asarray(fidx.mass, dtype=np.float64)
        f_formula = np.asarray(fidx.formula, dtype=np.int16)
        dummy_f = np.zeros((1, N_ELEMENTS), dtype=np.int16)
        ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok, np.asarray(pack.m_formula)
        K, la = cfg.context, context_len(cfg.max_len)

        top3_fh_slot3: dict[int, list[str]] = {}
        fh_rows = []
        for i, q in enumerate(miss_v45):
            rows = hypothesis_rows(pack, cfg, [spectra_45[i]], dummy_f)
            ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
            m0_t = model_v5.neutral_mass_from_pmz(ev_t["s_adduct"], ev_t["s_pmz"])
            m0 = float(m0_t.item())
            tol = max(m0 * 15e-6, 0.005)
            lo = int(np.searchsorted(f_mass, m0 - tol, side="left"))
            hi = int(np.searchsorted(f_mass, m0 + tol, side="right"))
            ff: list[str] = []
            if hi > lo:
                cands = f_formula[lo:hi]
                if len(cands) > 512:
                    cands = cands[np.argsort(np.abs(f_mass[lo:hi] - m0))[:512]]
                ctx = {
                    "c_tok": np.full((1, K, la), cfg.pad, dtype=np.uint8),
                    "c_formula": np.zeros((1, K, N_ELEMENTS), dtype=np.int16),
                    "c_feat": np.zeros((1, K, c_feat_dim(cfg)), dtype=np.float32),
                    "p_analog": np.zeros((1, cfg.peaks, K, 4), dtype=np.float32),
                }
                v = {**rows, **ctx}
                nb_m, nb_s = an_45[i]
                fill_analog_slots(v, 0, 0, m0, nb_m, nb_s, ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store)
                ev_an = dict(ev_t) | {k: torch.as_tensor(ctx[k], device=device) for k in ctx}
                with cuda_autocast(device, dtype):
                    lp = model_v5.score_formulas(torch.as_tensor(cands, device=device), ev_an, blind_mass=m0_t).float().cpu().numpy()
                ord_a = np.argsort(-lp)[:5]
                ff = [hill(dict(zip(ELEMENTS, map(int, cands[j].tolist()), strict=True))) for j in ord_a]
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
            fh_rows.append((q, kf[0] if kf else "", kf[1] if len(kf) > 1 else "", kf[2] if len(kf) > 2 else "",
                            ff[0] if ff else "", picked[2] if len(picked) > 2 else ""))
        pl.DataFrame(fh_rows, schema=["qid", "k128_f1", "k128_f2", "k128_f3", "fh_f1", "slot3_f"], orient="row").write_parquet(
            out / "miss_v45_fh_routing.parquet"
        )
        t_fh = time.monotonic() - t0
        print(f"[decode/fh] {len(miss_v45)} queries routed in {t_fh:.1f}s", flush=True)

        # Build shared DB seed bank for both v4 (k128) and v5 (k128_plus_fh_slot3) TOP3_SLICES (8 slices = 512 draws)
        def build_slice_inputs(top3_map: dict[int, list[str]]):
            sf_strs, skinds, s_iks = [], [], []
            for sid in TOP3_SLICES:
                _, f_rank_idx, skind = SLICE_SPEC[sid]
                fl, sl = [], []
                for q in miss_v45:
                    fs = top3_map.get(q, [])
                    if not fs:
                        fl.append("CH4")
                        sl.append([])
                    else:
                        f_str = fs[min(f_rank_idx, len(fs) - 1)]
                        fl.append(f_str)
                        sl.append(seeds_by_qf.get((q, f_str), [])[:4])
                sf_strs.append(fl)
                skinds.append(skind)
                s_iks.append(sl)
            return sf_strs, skinds, s_iks

        v4_fstrs, v4_kinds, v4_siks = build_slice_inputs(top3_k128)
        v5_fstrs, v5_kinds, v5_siks = build_slice_inputs(top3_fh_slot3)
        uniq_iks = sorted({ik for sl in (v4_siks + v5_siks) for row in sl for ik in row})
        ik_to_id = {ik: i for i, ik in enumerate(uniq_iks)}
        db_bank = _simulate_db_seed_bank(uniq_iks, {}, cand_store, DEFAULT_TEACHER_CKPT, device)

        # 2) Decode v5_24k (k128_plus_fh_slot3)
        if dtype is not None:
            _cast_decoder_bf16(model_v5, dtype)
        v5_ids, v5_sc, v5_dn, rep_v5 = _decode_slices(
            model_v5, pack.vocab, pack, qids_45, spectra_45, an_store, an_45,
            [formula_counts(fl) for fl in v5_fstrs], v5_kinds,
            [[[ik_to_id[ik] for ik in row] for row in sl] for sl in v5_siks],
            db_bank, cand_store, draws_per_slice=64, q_batch=16, tag="pref_miss_v5",
        )
        np.savez(out / "miss_v5_draws.npz", qids=qids_45, ids=v5_ids, score_cond=v5_sc, done=v5_dn)
        del model_v5
        gc.collect()
        torch.cuda.empty_cache()

        # 3) Decode v4_24k (K128)
        model_v4, _, _ = _cuda(RUN_V4)
        if dtype is not None:
            _cast_decoder_bf16(model_v4, dtype)
        v4_ids, v4_sc, v4_dn, rep_v4 = _decode_slices(
            model_v4, pack.vocab, pack, qids_45, spectra_45, an_store, an_45,
            [formula_counts(fl) for fl in v4_fstrs], v4_kinds,
            [[[ik_to_id[ik] for ik in row] for row in sl] for sl in v4_siks],
            db_bank, cand_store, draws_per_slice=64, q_batch=16, tag="pref_miss_v4",
        )
        np.savez(out / "miss_v4_draws.npz", qids=qids_45, ids=v4_ids, score_cond=v4_sc, done=v4_dn)
        del model_v4, db_bank
        gc.collect()
        torch.cuda.empty_cache()

        # 4) Decode CoreDecorator-v2 (2-tier) on miss_cd2 (335 q)
        with np.load(out / "miss_cd2_cores.npz", allow_pickle=True) as cz:
            cd_qids = cz["qids"]
            cd_pqs = cz["pack_qids"]
            cd_formulas = cz["formulas"]
            pair_qi = cz["pair_qi"]
            atom_z = cz["atom_z"]
            atom_feat = cz["atom_feat"]
            adj = cz["adj"]
            core_formula = cz["core_formula"]
        cd_spectra = [by_mol_sp[int(mol_id_map[int(q)])] for q in cd_qids.tolist()]
        an_cd = _load_analog_list(DEFAULT_ANALOG, "eval", "mixed", cd_pqs)
        assert an_cd is not None

        ck = torch.load(CKPT_CD2, map_location="cpu", weights_only=False)
        wcfg = config_of(ck["writer_config"])
        dcfg = DecoratorConfig(**ck["dec_config"])
        cd_model = CoreDecorator(Writer(wcfg, pack.vocab), pack.vocab, dcfg)
        cd_model.load_state_dict(ck["model"], strict=True)
        del ck
        cd_model.to(device).eval()

        selected, evidence_row = np.unique(pair_qi, return_inverse=True)
        v_ev = hypothesis_rows(pack, wcfg, [cd_spectra[int(qi)] for qi in selected], cd_formulas[selected])
        n_sel = len(selected)
        la_cd = context_len(wcfg.max_len)
        v_ev.update(
            c_tok=np.full((n_sel, wcfg.context, la_cd), wcfg.pad, dtype=np.uint8),
            c_formula=np.zeros((n_sel, wcfg.context, N_ELEMENTS), dtype=np.int16),
            c_feat=np.zeros((n_sel, wcfg.context, c_feat_dim(wcfg)), dtype=np.float32),
            p_analog=np.zeros((n_sel, wcfg.peaks, wcfg.context, 4), dtype=np.float32),
            c_idx=np.zeros(n_sel, dtype=np.int64),
        )
        for i_s, qi in enumerate(selected):
            nb_m, nb_s = an_cd[int(qi)]
            q_mass = float(cd_formulas[int(qi)].astype(np.float64) @ ELEMENT_MASSES)
            fill_analog_slots(v_ev, i_s, i_s, q_mass, nb_m, nb_s, ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store, slot_kind=0.0)
        ev_dict = {name: v_ev[name] for name in (*evidence_fields(wcfg), *CONTEXT_KEYS)}

        M = len(pair_qi)
        L = dcfg.max_edit_len
        D = 64
        cd_ids = np.zeros((M, D, L), dtype=np.uint8)
        cd_dn = np.zeros((M, D), dtype=bool)
        t_cd = time.monotonic()
        for s0 in range(0, M, 64):
            s1 = min(M, s0 + 64)
            qis = pair_qi[s0:s1].tolist()
            ev_t = {name: torch.as_tensor(val[evidence_row[s0:s1]], device=device) for name, val in ev_dict.items()}
            with cuda_autocast(device, dtype):
                ids_b, _, dn_b = cd_model.sample_batch(
                    torch.as_tensor(cd_formulas[qis], device=device), ev_t,
                    torch.as_tensor(core_formula[s0:s1], device=device),
                    torch.as_tensor(atom_z[s0:s1], device=device),
                    torch.as_tensor(atom_feat[s0:s1], device=device),
                    torch.as_tensor(adj[s0:s1], device=device),
                    draws=D, temperature=1.0, seed=100 + s0,
                )
            cd_ids[s0:s1] = ids_b
            cd_dn[s0:s1] = dn_b
        np.savez(out / "miss_cd2_draws.npz", ids=cd_ids, done=cd_dn)
        cd_sec = time.monotonic() - t_cd
        print(f"[decode/cd2] {M} pairs x {D} in {cd_sec:.1f}s (done={cd_dn.mean():.4f})", flush=True)

        summary = {
            "miss_v45": len(miss_v45), "miss_cd2": len(cd_qids),
            "fh_s": t_fh, "v5_s": rep_v5["seconds"], "v4_s": rep_v4["seconds"], "cd2_s": cd_sec,
            "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
            "total_seconds": time.monotonic() - t0,
            "scope": scope.report(),
        }
        (out / "decode_missing_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps({k: summary[k] for k in ("fh_s", "v5_s", "v4_s", "cd2_s", "gpu_peak_gb", "total_seconds")}, indent=1), flush=True)


def stage_canon_and_pack(out: Path, workers: int) -> None:
    """CPU Stage 3: global-dedup canon -> merge 549 prefix -> incumbent novelty dedup -> pack Top-64 native & writer store."""
    t0 = time.monotonic()
    w = min(workers, grant())
    pack = WriterPack(DEFAULT_PACK)
    pref_qids, _, _ = _prefix_rosters()
    bags = pl.read_parquet(BAGS_P).filter("guarded").sort("qid")
    tk_map = {int(q): str(k)[:14] for q, k in bags.select("qid", "truth_key").iter_rows()}

    with usage.Scope() as scope:
        # 1) Jointly canonicalize miss_v4 + miss_v5 draws with global 2-stage dedup (cached idempotently!)
        p_m4, p_m5, p_mcd = out / "miss_v4_canon.parquet", out / "miss_v5_canon.parquet", out / "miss_cd2_canon.parquet"
        dedup_st: dict = {}
        if p_m4.exists() and p_m5.exists():
            miss_v4_df = pl.read_parquet(p_m4)
            miss_v5_df = pl.read_parquet(p_m5)
            print(f"[canon/v4+v5] loaded cached ({miss_v4_df.height:,} / {miss_v5_df.height:,} rows)", flush=True)
        else:
            z4 = np.load(out / "miss_v4_draws.npz")
            z5 = np.load(out / "miss_v5_draws.npz")
            [u4, u5], resolved, dedup_st = _resolve_unique_draws([z4["ids"], z5["ids"]], pack.vocab.tokens, w)
            print(f"[canon/v4+v5] {dedup_st}", flush=True)
            q45 = z4["qids"]
            tks45 = [tk_map[int(q)] for q in q45.tolist()]
            _, c4_rows = _assemble_arm(q45, tks45, u4, z4["score_cond"], resolved)
            _, c5_rows = _assemble_arm(q45, tks45, u5, z5["score_cond"], resolved)
            miss_v4_df = pl.DataFrame(c4_rows, schema=["qid", "ik14", "smiles", "formula", "gen_score", "draw_count"], orient="row")
            miss_v5_df = pl.DataFrame(c5_rows, schema=["qid", "ik14", "smiles", "formula", "gen_score", "draw_count"], orient="row")
            miss_v4_df.write_parquet(p_m4)
            miss_v5_df.write_parquet(p_m5)

        # 2) Canonicalize miss_cd2 draws (cached idempotently!)
        if p_mcd.exists():
            miss_cd_df = pl.read_parquet(p_mcd)
            print(f"[canon/cd2] loaded cached ({miss_cd_df.height:,} rows)", flush=True)
        else:
            with np.load(out / "miss_cd2_cores.npz", allow_pickle=True) as cz, np.load(out / "miss_cd2_draws.npz") as dz:
                cd_qids = cz["qids"]
                cd_formulas = cz["formulas"]
                pair_qi = cz["pair_qi"]
                core_smis = cz["core_smis"]
                cd_ids = dz["ids"]
                cd_dn = dz["done"]
            by_qi: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
            for p_i in range(len(pair_qi)):
                by_qi.setdefault(int(pair_qi[p_i]), []).append((str(core_smis[p_i]), cd_ids[p_i], cd_dn[p_i]))
            q_items = [(int(cd_qids[qi]), cd_formulas[qi], by_qi.get(qi, [])) for qi in range(len(cd_qids))]
            chunks = [(q_items[i::w], pack.vocab.tokens) for i in range(w)]
            cd_rows = []
            with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("forkserver")) as ex:
                for part_rows, _, _, _ in ex.map(_worker_canon_queries, chunks):
                    cd_rows.extend(part_rows)
            miss_cd_df = pl.DataFrame(cd_rows, schema=["qid", "ik14", "smiles", "draws", "core_support"], orient="row")
            miss_cd_df.write_parquet(p_mcd)
            print(f"[canon/cd2] {miss_cd_df.height:,} novel rows across {miss_cd_df['qid'].n_unique()} queries", flush=True)

        # 3) Merge existing + missing across all 549 prefix queries!
        v4_all = pl.concat([
            pl.read_parquet(V4_DIR / "blind_top3_top48.parquet").filter(pl.col("qid").is_in(pref_qids)),
            miss_v4_df,
        ]).cast({"qid": pl.Int64, "gen_score": pl.Float64, "draw_count": pl.Int64})
        v5_all = pl.concat([
            pl.read_parquet(V5_DIR / "blind_top3_top48.parquet").filter(pl.col("qid").is_in(pref_qids)),
            miss_v5_df,
        ]).cast({"qid": pl.Int64, "gen_score": pl.Float64, "draw_count": pl.Int64})
        cd_all = pl.concat([
            pl.read_parquet(CD2_W1PA).filter(pl.col("qid").is_in(pref_qids)).select("qid", "ik14", "smiles", "draws"),
            miss_cd_df.select("qid", "ik14", "smiles", "draws"),
        ]).cast({"qid": pl.Int64, "draws": pl.Int64})

        # Add formula to cd_all via RDKit (fast: only distinct SMILES)
        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        RDLogger.DisableLog("rdApp.*")
        cd_fmap = {}
        for s in cd_all["smiles"].unique().to_list():
            m = Chem.MolFromSmiles(s)
            cd_fmap[s] = CalcMolFormula(m) if m is not None else ""
        cd_all = cd_all.with_columns(formula=pl.col("smiles").replace_strict(cd_fmap, return_dtype=pl.String)).filter(pl.col("formula") != "")

        # 4) Deduplicate strictly against the ENTIRE incumbent W1 shelf (exact active-v6 novelty contract!)
        paths, _ = sources(ROOT / "data")
        pref_bags = bags.filter(pl.col("qid").is_in(pref_qids))
        known_inc = (
            baseline(paths, pref_bags)
            .select(pl.col("qid").cast(pl.Int64), key=pl.col("key").str.slice(0, 14))
            .filter(pl.col("key").is_not_null() & (pl.col("key") != ""))
            .unique()
        )
        print(f"[novelty] incumbent holds {known_inc.height:,} distinct (qid, key) pairs across 549 prefix queries", flush=True)

        # Rank novel candidates within each engine
        def novel_rank(df: pl.DataFrame, score_col: str, cap: int, prefix_name: str) -> pl.DataFrame:
            return (
                df.rename({"ik14": "key"})
                .join(known_inc, on=["qid", "key"], how="anti")
                .sort(["qid", score_col, "key"], descending=[False, True, False])
                .unique(["qid", "key"], keep="first", maintain_order=True)
                .with_columns(pl.col("key").cum_count().over("qid").alias(f"r_{prefix_name}"))
                .filter(pl.col(f"r_{prefix_name}") <= cap)
            )

        n4 = novel_rank(v4_all, "gen_score", 24, "v4")
        n5 = novel_rank(v5_all, "gen_score", 24, "v5")
        nc = novel_rank(cd_all, "draws", 16, "cd2")

        # Union into Top-64 preserving per-engine ranks (r_v4, r_v5, r_cd2) and total draw_count
        u_rows = (
            pl.concat([
                n4.select("qid", "key", "smiles", "formula", pl.col("draw_count").alias("dc"), pl.col("r_v4").alias("prio")),
                n5.select("qid", "key", "smiles", "formula", pl.col("draw_count").alias("dc"), pl.col("r_v5").alias("prio")),
                nc.select("qid", "key", "smiles", "formula", pl.col("draws").alias("dc"), (pl.col("r_cd2") + 100).alias("prio")),
            ])
            .sort(["qid", "prio", "key"])
            .group_by(["qid", "key"], maintain_order=True)
            .agg(
                pl.col("smiles").first(),
                pl.col("formula").first(),
                pl.col("dc").sum().alias("draw_count"),
            )
            .join(n4.select("qid", "key", "r_v4", pl.col("gen_score").alias("v4_gen"), pl.col("draw_count").alias("dc_v4")), on=["qid", "key"], how="left")
            .join(n5.select("qid", "key", "r_v5", pl.col("gen_score").alias("v5_gen"), pl.col("draw_count").alias("dc_v5")), on=["qid", "key"], how="left")
            .join(nc.select("qid", "key", "r_cd2", pl.col("draws").alias("dc_cd2")), on=["qid", "key"], how="left")
            .with_columns(
                r_v4=pl.col("r_v4").fill_null(999).cast(pl.Int32),
                r_v5=pl.col("r_v5").fill_null(999).cast(pl.Int32),
                r_cd2=pl.col("r_cd2").fill_null(999).cast(pl.Int32),
                dc_v4=pl.col("dc_v4").fill_null(0).cast(pl.Int32),
                dc_v5=pl.col("dc_v5").fill_null(0).cast(pl.Int32),
                dc_cd2=pl.col("dc_cd2").fill_null(0).cast(pl.Int32),
            )
            .sort(["qid", "draw_count", "key"], descending=[False, True, False])
            .with_columns(
                writer_rank=pl.col("key").cum_count().over("qid").cast(pl.Int32),
                panel=pl.lit("w1"),
                ik14=pl.col("key"),
            )
        )
        max_w = int(u_rows["writer_rank"].max())
        assert max_w <= 64, f"unexpected max width {max_w}"

        # Build queries table with exact first-nine physical scans from oof_features/requests.parquet
        req_f = pl.read_parquet(ROOT / "data/tmp/c3_open_20261126/oof_features/requests.parquet").select(
            pl.col("qid").cast(pl.Int64), "spectra", "p_absent"
        ).filter(pl.col("qid").is_in(pref_qids)).sort("qid").with_columns(panel=pl.lit("w1"))

        pool_dir = out / "pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        u_rows.write_parquet(pool_dir / "pool.parquet")
        req_f.write_parquet(pool_dir / "queries.parquet")
        pool_meta = {
            "config": {"format": "frozen-c3-proposals-v1", "native_width": max_w, "queries": req_f.height, "rows": u_rows.height},
            "outputs": {
                "pool.parquet": receipt.file_digest(pool_dir / "pool.parquet"),
                "queries.parquet": receipt.file_digest(pool_dir / "queries.parquet"),
            },
        }
        receipt.write(pool_dir / "pool.json", pool_meta)

        # 5) Pack native Omni V4 + E2E v7 (with CountFP) AND write_candidates store for v5_24k + v4_24k rescore
        native_dir = out / "native" / "w1"
        native.pack(pool_dir, "w1", SPECTRUM_STORE, native_dir, fp=True, stage_count=True, workers=w)
        wstore_dir = out / "writer_cands"
        written = write_candidates(wstore_dir, u_rows.select("qid", "ik14", "smiles", "formula"),
                                   pack.vocab.tokens, random=0, workers=w, formulas=True)
        (wstore_dir / "build.json").write_text(json.dumps(written, indent=1) + "\n")

        # Quick reach diagnostics on Top-64 & Equal-48
        u_hit = u_rows.join(bags.select(pl.col("qid").cast(pl.Int64), tk=pl.col("truth_key").str.slice(0, 14)), on="qid", how="left").with_columns(
            is_true=pl.col("key") == pl.col("tk")
        )
        t64_hits = int(u_hit.filter(pl.col("is_true"))["qid"].n_unique())
        e48_hits = int(u_hit.filter(pl.col("is_true") & ((pl.col("r_v4") <= 20) | (pl.col("r_v5") <= 20) | (pl.col("r_cd2") <= 8)))["qid"].n_unique())
        print(
            f"[canon_and_pack] DONE in {time.monotonic()-t0:.1f}s | rows={u_rows.height:,} max_w={max_w} "
            f"| novel truth reach on 549 prefix: Equal-48={e48_hits} Top-64={t64_hits} (vs active-v6 old prefix 149)",
            flush=True,
        )
        (out / "pack_summary.json").write_text(json.dumps({
            "rows": u_rows.height, "max_w": max_w, "equal48_hits": e48_hits, "top64_hits": t64_hits,
            "dedup": dedup_st, "scope": scope.report(),
        }, indent=1) + "\n")


def stage_score_verifiers(out: Path) -> None:
    """GPU Stage 4: score the packed Top-64 pool ONCE with Omni V4 (FP16), E2E v7, v5_24k, and v4_24k."""
    from casmi.isoformer.eval import score_suite
    from casmi.omni.evaluate import Read, score as omni_score

    if not torch.cuda.is_available():
        raise RuntimeError("score_verifiers requires CUDA")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")

    native_dir = out / "native" / "w1"
    pool_df = pl.read_parquet(out / "pool/pool.parquet").sort(["qid", "writer_rank"])
    table = pl.read_parquet(native_dir / "table.parquet", columns=["qid", "ik14", "key", "row", "ok"])
    sc_dir = out / "scores"
    sc_dir.mkdir(parents=True, exist_ok=True)
    omni_ckpt = ROOT / exposure.OMNI
    e2e_ckpt = ROOT / exposure.E2E

    timings = {}
    with usage.Scope() as scope, torch.inference_mode():
        # 1) Omni V4 (FP16) — reuse if already written cleanly
        omni_out = native_dir / "scores/c3_omni_channels.parquet"
        if not omni_out.exists():
            t0 = time.monotonic()
            native.count(native_dir, omni_ckpt)
            timings["omni_count_s"] = time.monotonic() - t0
            t1 = time.monotonic()
            omni_score([native_dir], [Read.parse(f"c3_omni={omni_ckpt}@fp16")])
            torch.cuda.synchronize()
            timings["omni_score_s"] = time.monotonic() - t1
        omni_raw = pl.read_parquet(omni_out).select(
            pl.col("qid").cast(pl.Int64), "ik14", pl.col("score").cast(pl.Float64).alias("omni"),
            pl.col("ll").cast(pl.Float64).alias("omni_ll"),
        )
        gc.collect()
        torch.cuda.empty_cache()

        # 2) E2E v7 (exact active-v6 verifier, cands=64, ctx_k=32; requires highest matmul precision)
        torch.set_float32_matmul_precision("highest")
        t2 = time.monotonic()
        e2e_raw_path = sc_dir / "e2e_raw.parquet"
        score_suite(
            e2e_ckpt,
            [{
                "kind": "bags", "table": native_dir, "bags_dir": native_dir,
                "fp_map": {"default": native_dir / "fp"}, "cands": 64, "ctx_k": 32,
                "max_units": 1, "out": e2e_raw_path,
            }],
            backbone_ckpt=omni_ckpt,
            backbone_sha256=receipt.file_digest(omni_ckpt)["sha256"],
        )
        torch.cuda.synchronize()
        timings["e2e_score_s"] = time.monotonic() - t2
        e2e_raw = pl.read_parquet(e2e_raw_path).select(
            pl.col("qid").cast(pl.Int64), "ik14", pl.col("score").cast(pl.Float64).alias("e2e"),
            pl.col("r_iso").cast(pl.Float64).alias("e2e_residual"),
        )
        gc.collect()
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision("high")

        # 3) Unified analog_v5_24k & analog_v4_24k writer_canon rescoring on every novel candidate!
        pack = WriterPack(DEFAULT_PACK)
        an_store = AnalogStore(DEFAULT_ANALOG)
        wstore = Candidates(out / "writer_cands")
        ev = pack.queries.filter(set="eval")
        mol_id_map = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
        by_mol_sp = {int(m): np.asarray(rows, np.int64)[:9] for m, rows in ev.select("mol_id", "spectra").iter_rows()}
        by_mol_pq = {int(m): int(pq) for m, pq in ev.select("mol_id", "qid").iter_rows()}

        cand_rows = wstore.rows(pool_df["ik14"])
        q_arr = pool_df["qid"].to_numpy()
        bounds = np.flatnonzero(np.r_[True, q_arr[1:] != q_arr[:-1], True])
        q_ord = q_arr[bounds[:-1]]
        sp_ord = [by_mol_sp[int(mol_id_map[int(q)])] for q in q_ord.tolist()]
        pq_ord = np.array([by_mol_pq[int(mol_id_map[int(q)])] for q in q_ord.tolist()], dtype=np.int64)
        an_ord = _load_analog_list(DEFAULT_ANALOG, "eval", "mixed", pq_ord)
        assert an_ord is not None

        w_cols = {}
        for tag, rpath in (("v5", RUN_V5), ("v4", RUN_V4)):
            tw = time.monotonic()
            model, _, device = _cuda(rpath)
            gpool = torch.cuda.graph_pool_handle()
            reader = ListReader(model, device, lambda: gpool, prior=True)
            sc = reader.read(plan(pack, model.config, wstore, cand_rows, bounds, sp_ord, wstore.formula[cand_rows],
                                  random=False, analogs=(an_store, an_ord, pack)))
            torch.cuda.synchronize()
            timings[f"{tag}_rescore_s"] = time.monotonic() - tw
            w_cols[f"{tag}_canon"] = np.asarray(sc["writer_canon"], dtype=np.float64)
            w_cols[f"{tag}_pmi"] = np.asarray(sc["writer_pmi"], dtype=np.float64)
            del model, reader
            gc.collect()
            torch.cuda.empty_cache()

        scored = (
            pool_df.with_columns(
                *(pl.Series(k, v).fill_nan(None) for k, v in w_cols.items()),
            )
            .with_columns(
                writer_blend=pl.when(pl.col("v5_canon").is_finite() & pl.col("v4_canon").is_finite())
                .then(0.5 * (pl.col("v5_canon") + pl.col("v4_canon")))
                .otherwise(pl.coalesce("v5_canon", "v4_canon"))
            )
            .join(omni_raw, on=["qid", "ik14"], how="left", validate="1:1")
            .join(e2e_raw, on=["qid", "ik14"], how="left", validate="1:1")
        )
        scored.write_parquet(sc_dir / "top64_scored.parquet")
        rep = {
            "rows": scored.height,
            "finite": {c: int(scored[c].is_finite().fill_null(False).sum()) for c in ("v5_canon", "v4_canon", "writer_blend", "omni", "e2e")},
            "timings": timings,
            "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
            "scope": scope.report(),
        }
        (sc_dir / "score_summary.json").write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps(rep, indent=1), flush=True)


def stage_replay(out: Path) -> None:
    """CPU Stage 5: exact 5-fold family-OOF WidePlacement replay on 549 prefix + frozen active-v6 suffix."""
    bags = (
        pl.read_parquet(BAGS_P).filter("guarded")
        .join(pl.read_parquet(PREFIX_PRIOR, columns=["qid", "legacy_2q", "parent_hit", "requested"]), on="qid", validate="1:1")
        .sort("qid")
    )
    v6_q = pl.read_parquet(ACTIVE_V6_Q).sort("qid")
    assert bags["qid"].equals(v6_q["qid"])
    keep_bags = v6_q["selection_qualified"].to_numpy()
    parent = bags["legacy_2q"].to_numpy()
    v6_prefix = v6_q["prefix"].to_numpy()
    # Exact frozen suffix delta on route_rank 551..1375 (100% disjoint from 549 prefix!)
    v6_suff_omni_r2_delta = v6_q["omni_only_ridge_risk2"].to_numpy() - v6_prefix
    v6_suff_ver_r1_delta = v6_q["verifier_ridge_risk1"].to_numpy() - v6_prefix

    req_raw = pl.read_parquet(out / "pool/queries.parquet").with_columns(pl.col("qid").cast(pl.Int64)).sort("qid")
    guard = pl.read_parquet(PREFIX_GUARD, columns=["qid", "admit"]).with_columns(pl.col("qid").cast(pl.Int64))
    req = (
        req_raw.join(bags.select(pl.col("qid").cast(pl.Int64), "truth_key", "family", "fold_family", "legacy_2q"), on="qid", validate="1:1")
        .join(guard, on="qid", validate="1:1")
        .sort("qid")
    )
    assert req.height == 549 and int(req["admit"].sum()) == 468
    idx = np.searchsorted(bags["qid"].cast(pl.Int64).to_numpy(), req["qid"].to_numpy())
    # Verify 100% disjointness between prefix idx and suffix delta!
    assert np.all(v6_suff_omni_r2_delta[idx] == 0.0) and np.all(v6_suff_ver_r1_delta[idx] == 0.0)

    paths, _ = sources(ROOT / "data")
    full = baseline(paths, bags).with_columns(pl.col("qid").cast(pl.Int64))
    geometry = exact_geometry(full.join(req.select("qid"), on="qid", how="semi"), req)
    del full
    ranks, damage = placements(
        geometry.select(*(f"gap_{s}" for s in SLOTS)).to_numpy(),
        geometry["truth_level"].fill_null(0).to_numpy(),
        geometry["truth_width"].to_numpy(),
        parent[idx],
    )
    req = req.hstack(geometry.select(*(f"gap_{s}" for s in SLOTS)))
    admit = req["admit"].to_numpy()
    folds = req["fold_family"].to_numpy()
    target = req["truth_key"].to_numpy()
    ordinal = np.arange(req.height)

    # Blind top-1 DB v5_canon & v4_canon per query (from w1_all_q.parquet & frontier_w1_rows.parquet!)
    db_v5_top = (
        pl.scan_parquet(DATA / "eval/analog_v5_24k/panels/analog_mixed/w1_all_q.parquet")
        .select(pl.col("qid").cast(pl.Int64), pl.col("q").cast(pl.Float64))
        .filter(pl.col("qid").is_in(req["qid"].to_list()) & pl.col("q").is_finite())
        .group_by("qid").agg(pl.col("q").max().alias("db_v5_top"))
        .collect()
    )
    db_v4_top = (
        pl.scan_parquet(DEFAULT_FR_W1)
        .select(pl.col("qid").cast(pl.Int64), pl.col("writer_analog_mixed").cast(pl.Float64))
        .filter(pl.col("qid").is_in(req["qid"].to_list()) & pl.col("writer_analog_mixed").is_finite())
        .group_by("qid").agg(pl.col("writer_analog_mixed").max().alias("db_v4_top"))
        .collect()
    )

    scored = (
        pl.read_parquet(out / "scores/top64_scored.parquet")
        .join(req.select("qid", "p_absent"), on="qid", how="left", validate="m:1")
        .join(db_v5_top, on="qid", how="left", validate="m:1")
        .join(db_v4_top, on="qid", how="left", validate="m:1")
        .with_columns(
            v5_gap=pl.col("v5_canon") - pl.col("db_v5_top"),
            v4_gap=pl.col("v4_canon") - pl.col("db_v4_top"),
            in_v4=(pl.col("r_v4") < 999).cast(pl.Float64),
            in_v5=(pl.col("r_v5") < 999).cast(pl.Float64),
            in_cd2=(pl.col("r_cd2") < 999).cast(pl.Float64),
        )
        .with_columns(n_eng=pl.col("in_v4") + pl.col("in_v5") + pl.col("in_cd2"))
    )

    def rich_feature_arrays(rows: pl.DataFrame, requests: pl.DataFrame, readers: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Width-invariant Stage-3 3-engine calibrator features (100% blind): separate v5/v4 canon + PMI +
        DB canon gaps (`v5_gap`, `v4_gap`) + multi-engine consensus (`n_eng`, per-engine counts/ranks) +
        top-referenced score gaps (`(sc - top1) / std`, `1/(1+rank)`) that do NOT dilute as K grows 16->48->64."""
        channels = ("v5_canon", "v4_canon", "v5_pmi", *readers)
        rows = rows.with_columns(
            *(pl.when(pl.col(s).is_finite()).then(pl.col(s).cast(pl.Float64)).alias(s) for s in channels),
            log_dc_v4=pl.col("dc_v4").log1p(),
            log_dc_v5=pl.col("dc_v5").log1p(),
            log_dc_cd2=pl.col("dc_cd2").log1p(),
            draw_share=pl.col("draw_count") / pl.col("draw_count").sum().over("qid"),
            v5_gap_f=pl.col("v5_gap").fill_null(0.0),
            v4_gap_f=pl.col("v4_gap").fill_null(0.0),
            inv_r_v4=1.0 / (2.0 + pl.col("r_v4").clip(upper_bound=64)),
            inv_r_v5=1.0 / (2.0 + pl.col("r_v5").clip(upper_bound=64)),
            inv_r_cd2=1.0 / (2.0 + pl.col("r_cd2").clip(upper_bound=64)),
        )
        q_sum = [
            pl.len().alias("num_cands"),
            (-pl.col("draw_share") * pl.col("draw_share").log()).sum().alias("draw_entropy"),
            pl.col("draw_share").max().alias("draw_peak"),
            pl.col("v5_gap_f").max().alias("max_v5_gap"),
            pl.col("v4_gap_f").max().alias("max_v4_gap"),
            pl.col("n_eng").max().alias("max_n_eng"),
        ]
        c_cols = [
            "p_absent", "log_dc_v4", "log_dc_v5", "log_dc_cd2", "draw_share",
            "v5_gap_f", "v4_gap_f", "n_eng", "in_cd2", "inv_r_v4", "inv_r_v5", "inv_r_cd2",
        ]
        vals = []
        for name in channels:
            sc = pl.col(name)
            top1 = sc.max().over("qid")
            scale = sc.std(ddof=0).over("qid").clip(lower_bound=1e-8)
            rank = sc.rank(method="average", descending=True).over("qid")
            vals.extend([
                ((sc - top1) / scale).alias(f"{name}_topz"),
                (1.0 / (1.0 + rank)).alias(f"{name}_rr"),
            ])
            c_cols.extend([f"{name}_topz", f"{name}_rr"])
            s_ord = sc.sort(descending=True, nulls_last=True)
            q_sum.extend([s_ord.first().alias(f"{name}_top"), (s_ord.first() - s_ord.get(1, null_on_oob=True)).alias(f"{name}_gap")])
        agg = requests.select("qid", "p_absent").join(rows.group_by("qid").agg(*q_sum), on="qid", how="left", validate="1:1", maintain_order="left")
        return rows.with_columns(*vals).select(c_cols).to_numpy(), agg.drop("qid").to_numpy()

    # Define pool budgets (all exact subsets of the single scored Top-64 table!)
    pools = {
        "v4_16": pl.col("r_v4") <= 16,
        "v5_16": pl.col("r_v5") <= 16,
        "k16_3eng": (pl.col("r_v4") <= 6) | (pl.col("r_v5") <= 6) | (pl.col("r_cd2") <= 4),
        "v4_24+v5_24": (pl.col("r_v4") <= 24) | (pl.col("r_v5") <= 24),
        "equal_48": (pl.col("r_v4") <= 20) | (pl.col("r_v5") <= 20) | (pl.col("r_cd2") <= 8),
        "top_64": (pl.col("r_v4") <= 24) | (pl.col("r_v5") <= 24) | (pl.col("r_cd2") <= 16),
    }
    arms = {
        "wide_writer_v5": ("wide", "v5_canon", ()),
        "wide_omni": ("wide", "writer_blend", ("omni",)),
        "wide_verifier": ("wide", "writer_blend", ("omni", "e2e")),
        "rich_writer_only": ("rich", "v5_canon", ()),
        "rich_omni": ("rich", "writer_blend", ("omni",)),
        "rich_verifier": ("rich", "writer_blend", ("omni", "e2e")),
    }

    # Baselines: active-v6 Omni K16 prefix (.709353 / .683187) & E2E K16 prefix (.709539 / .683874) & verifier (.711802 / .686190)
    v6_omni_r2 = v6_q["omni_only_ridge_risk2"].to_numpy()
    v6_ver_r1 = v6_q["verifier_ridge_risk1"].to_numpy()
    disj_mask = ~bags["any_candidate_identity_donor"].to_numpy()
    fams = bags["family"].to_numpy()

    results = {}
    print(f"\nActive-v6 baselines (strict n=2736 / disjoint n=1713):")
    print(f"  legacy_2q            : {parent.mean():.6f} / {parent[disj_mask].mean():.6f}")
    print(f"  v6 prefix (E2E K16)  : {v6_prefix.mean():.6f} / {v6_prefix[disj_mask].mean():.6f}")
    print(f"  v6 full (Omni risk2) : {v6_omni_r2.mean():.6f} / {v6_omni_r2[disj_mask].mean():.6f}  (served ref: .709353 / .683187)")
    print(f"  v6 full (Ver  risk1) : {v6_ver_r1.mean():.6f} / {v6_ver_r1[disj_mask].mean():.6f}\n")

    for pname, mask_expr in pools.items():
        sub_base = scored.filter(mask_expr).sort(["qid", "key"])
        # Keep only rows with finite v5_canon & v4_canon (drop rare unspellable/null rows cleanly)
        sub_base = sub_base.filter(pl.col("v5_canon").is_finite() & pl.col("v4_canon").is_finite())
        n_reach = int(sub_base.join(req.select("qid", "truth_key"), left_on=["qid", "key"], right_on=["qid", "truth_key"], how="semi")["qid"].n_unique())
        results[pname] = {"rows": sub_base.height, "truth_reach": n_reach, "arms": {}}
        print(f"=== POOL {pname:12s} (rows={sub_base.height:5d}, truth_reach={n_reach}/214 pa + pr) ===")

        for aname, (fmode, wcol, readers) in arms.items():
            rows = sub_base.with_columns(writer=pl.col(wcol))
            owner = np.searchsorted(req["qid"].to_numpy(), rows["qid"].to_numpy())
            truth = rows["key"].to_numpy() == target[owner]
            cx, qx = wide_feature_arrays(rows, req, readers) if fmode == "wide" else rich_feature_arrays(rows, req, readers)
            probs = np.full(len(rows), np.nan)
            ridge = np.full(damage.shape, np.nan)
            for fold in np.unique(folds):
                train = folds != fold
                held = ~train[owner]
                fitted = fit_placement(cx, qx, owner, truth, damage, train)
                cmean, cscale, cw = np.asarray(fitted["candidate_mean"]), np.asarray(fitted["candidate_scale"]), np.asarray(fitted["candidate_w"])
                qmean, qscale, qw = np.asarray(fitted["query_mean"]), np.asarray(fitted["query_scale"]), np.asarray(fitted["query_w"])
                from casmi.aligned.c3_placement import conditional_p, risk_basis
                zh = standardize(cx[held], cmean, cscale)
                logits = np.column_stack((np.ones(len(zh)), zh)) @ cw
                held_q = np.searchsorted(req["qid"].to_numpy()[~train], rows["qid"].to_numpy()[held])
                p_h, _ = conditional_p(logits, held_q, int((~train).sum()))
                probs[held] = p_h
                q_h = standardize(qx[~train], qmean, qscale)
                ridge[~train] = np.clip(risk_basis(q_h) @ qw, 0.0, 1.0)
            assert np.isfinite(probs).all() and np.isfinite(ridge).all()
            top, top_p, counts = top_candidates(rows["key"].to_numpy(), owner, probs, req.height)
            results[pname]["arms"][aname] = {}

            for risk in (1.0, 2.0):
                actions = decide(top_p, ranks, risk * ridge, counts, admit)
                rank = ranks[ordinal, actions]
                hit = (top == target[:, None]) & (np.arange(CAP)[None, :] < WIDTHS[actions, None])
                reward = np.divide(hit, rank, out=np.zeros(rank.shape), where=rank > 0).sum(1)
                pref_after = parent.copy()
                pref_after[idx] = parent[idx] + reward - damage[ordinal, actions]
                keys_hit = np.zeros(bags.height, dtype=bool)
                keys_hit[idx] = hit.any(1)

                # Compose with frozen active-v6 suffix (Omni risk2 AND Verifier risk1)!
                full_omni_r2 = pref_after + v6_suff_omni_r2_delta
                full_ver_r1 = pref_after + v6_suff_ver_r1_delta
                evict_c12 = int((((bags["cls"] == "C1") | (bags["cls"] == "C2")).to_numpy() & (parent > 0) & (full_omni_r2 == 0)).sum())
                evict_all = int(((parent > 0) & (full_omni_r2 == 0)).sum())
                vs_v6_s = paired(full_omni_r2 - v6_omni_r2, fams)
                vs_v6_d = paired((full_omni_r2 - v6_omni_r2)[disj_mask], fams[disj_mask])
                vs_v6v_s = paired(full_ver_r1 - v6_ver_r1, fams)
                vs_v6v_d = paired((full_ver_r1 - v6_ver_r1)[disj_mask], fams[disj_mask])
                rec = {
                    "prefix_strict": float(pref_after.mean()),
                    "prefix_disjoint": float(pref_after[disj_mask].mean()),
                    "full_omni_r2_strict": float(full_omni_r2.mean()),
                    "full_omni_r2_disjoint": float(full_omni_r2[disj_mask].mean()),
                    "full_omni_r2_qualified": float(full_omni_r2[keep_bags].mean()),
                    "full_ver_r1_strict": float(full_ver_r1.mean()),
                    "full_ver_r1_disjoint": float(full_ver_r1[disj_mask].mean()),
                    "vs_v6_omni_r2_strict": vs_v6_s,
                    "vs_v6_omni_r2_disjoint": vs_v6_d,
                    "vs_v6_ver_r1_strict": vs_v6v_s,
                    "vs_v6_ver_r1_disjoint": vs_v6v_d,
                    "prefix_true_issued": int(hit.any(1).sum()),
                    "prefix_queries_acted": int((actions > 0).sum()),
                    "prefix_keys_issued": int(WIDTHS[actions].sum()),
                    "c12_evictions": evict_c12,
                    "total_evictions": evict_all,
                }
                results[pname]["arms"][aname][f"risk{int(risk)}"] = rec
                if aname in ("wide_omni", "wide_verifier", "rich_omni", "rich_verifier") and risk == 1.0:
                    ci_s = vs_v6_s.get("ci95") or vs_v6_s.get("ci") or [vs_v6_s.get("lo", 0.0), vs_v6_s.get("hi", 0.0)]
                    ci_d = vs_v6_d.get("ci95") or vs_v6_d.get("ci") or [vs_v6_d.get("lo", 0.0), vs_v6_d.get("hi", 0.0)]
                    print(
                        f"  {aname:15s} r1 | pref={rec['prefix_strict']:.5f}/{rec['prefix_disjoint']:.5f} "
                        f"| +v6_omni_r2={rec['full_omni_r2_strict']:.5f} ({vs_v6_s['delta']:+.5f} [{ci_s[0]:+.4f},{ci_s[1]:+.4f}]) "
                        f"| disj={rec['full_omni_r2_disjoint']:.5f} ({vs_v6_d['delta']:+.5f} [{ci_d[0]:+.4f},{ci_d[1]:+.4f}]) "
                        f"| +v6_ver_r1={rec['full_ver_r1_strict']:.5f}/{rec['full_ver_r1_disjoint']:.5f} "
                        f"| hits={rec['prefix_true_issued']:3d} evict_c12={evict_c12}"
                    )

    out_p = out / "replay_report.json"
    out_p.write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nSaved replay report -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("prep_cores", "decode_missing", "canon_and_pack", "score_verifiers", "replay"), required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.stage == "prep_cores":
        stage_prep_cores(args.out, args.workers)
    elif args.stage == "decode_missing":
        stage_decode_missing(args.out)
    elif args.stage == "canon_and_pack":
        stage_canon_and_pack(args.out, args.workers)
    elif args.stage == "score_verifiers":
        stage_score_verifiers(args.out)
    elif args.stage == "replay":
        stage_replay(args.out)


if __name__ == "__main__":
    main()
