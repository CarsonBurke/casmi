"""Phase 1 GPU Diagnostic (fast ~25s pass):
- Reads already-computed Q3C Forward-v4.0 scores (`p1_q3c_forward_scores.parquet`, adds same-formula vs all-offer split)
- Q3B: Clean Writer V5 teacher-forced log q(truth | S, f), log p(truth | f), and PMI vs top-16 Writer V5 decoys
- Q2:  Spec2FP v2 retrieval over ALL 437,759 admitted COCONUT+LOTUS scaffolds (unrestricted, +-150 Da, +-50 Da)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

from casmi import usage
from casmi.aligned.analog_store import AnalogStore, calc_carrier_cos
from casmi.aligned.pack import WriterPack
from casmi.aligned.writer import Writer, WriterConfig, evidence_fields
from casmi.aligned.wdata import hypothesis_rows
from casmi.chem import morgan_cache, pack_morgan
from casmi.cuda_graph import use_expandable_segments
from casmi.denovo.tokens import Vocab
from casmi.e2s.isomers import IsomerStore
from casmi.inverse.annotate import formula_counts
from casmi.inverse.fingerprint import FP_DIM
from casmi.spec2fp.fingerprints import BITS
from casmi.spec2fp.model import Evidence, SharedSpec2FP, Spec2FP
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from scripts.aligned.stage1_guided_decode import _external_acquired, _fill_context_chunk

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = ROOT / "data"
OUT = DATA / "tmp/specsearch_20261129"
PACK = DATA / "tmp/writer_v5_v4_20261128/roles-fit/pack"
ANALOG = DATA / "tmp/writer_v5_v4_20261128/roles-fit/analog"
WRITER_CKPT = DATA / "tmp/writer_v5_v4_20261128/fit/best.pt"
SPEC2FP_CKPT = DATA / "tmp/spec2fp_20261124/v2-fit/model.pt"
SPEC2FP_CLEAN_Z = DATA / "tmp/spec2fp_20261124/eval/clean-z"
ISSUE = DATA / "tmp/np_denovo_20261128/issue-clean-grouped/z_np"


def tanimoto_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(b) == 0:
        return np.empty(0, dtype=np.float32)
    ab = int(np.bitwise_count(a).sum())
    bb = np.bitwise_count(b).sum(axis=1, dtype=np.int32)
    inter = np.bitwise_count(b & a[None, :]).sum(axis=1, dtype=np.int32)
    return (inter / np.maximum(1, ab + bb - inter)).astype(np.float32)


def summarize_q3c_from_parquet(truths: pl.DataFrame, offers: pl.DataFrame, hit_qids: set[int]) -> dict:
    df = pl.read_parquet(OUT / "p1_q3c_forward_scores.parquet")
    # Attach truth_formula and offer formula so we can separate same-formula decoys from all top-16 decoys!
    tf_map = truths.select("qid", pl.col("formula").alias("truth_formula"))
    off_f = offers.select("qid", "smiles", pl.col("formula").alias("cand_formula")).unique(subset=["qid", "smiles"])
    df = (
        df.join(tf_map, on="qid", how="left")
        .join(off_f, on=["qid", "smiles"], how="left")
        .with_columns(
            same_formula=pl.when(pl.col("is_truth")).then(True).otherwise(pl.col("cand_formula") == pl.col("truth_formula"))
        )
    )

    def eval_ranking(sub: pl.DataFrame, score_col: str) -> dict:
        top1 = top3 = n_q = 0
        mrr = 0.0
        margins, rhos = [], []
        for (qid,), grp in sub.group_by("qid"):
            t_rows = grp.filter(pl.col("is_truth"))
            d_rows = grp.filter(~pl.col("is_truth"))
            if t_rows.height != 1 or d_rows.height == 0:
                continue
            n_q += 1
            t_sc = float(t_rows[score_col][0])
            d_sc = d_rows[score_col].to_numpy()
            n_better = int(np.sum(d_sc > t_sc))
            n_tied = int(np.sum(d_sc == t_sc))
            rank = n_better + 1.0 + 0.5 * n_tied
            if n_better == 0 and n_tied == 0:
                top1 += 1
            if rank <= 3.0:
                top3 += 1
            mrr += 1.0 / rank
            margins.append(t_sc - float(np.max(d_sc)))
            if len(d_sc) >= 5:
                d_tan = d_rows["tanimoto_to_truth"].to_numpy()
                if np.std(d_tan) > 1e-6 and np.std(d_sc) > 1e-6:
                    rho = float(spearmanr(d_sc, d_tan).statistic)
                    if np.isfinite(rho):
                        rhos.append(rho)
        return {
            "n_queries": n_q,
            "top1_wins": top1,
            "top1_pct": round(100.0 * top1 / max(1, n_q), 2),
            "top3_pct": round(100.0 * top3 / max(1, n_q), 2),
            "mrr17": round(mrr / max(1, n_q), 4),
            "median_margin_vs_best_decoy": round(float(np.median(margins)), 4) if margins else 0.0,
            "decoy_spearman_rho_median": round(float(np.median(rhos)), 4) if rhos else 0.0,
            "decoy_spearman_rho_mean": round(float(np.mean(rhos)), 4) if rhos else 0.0,
            "decoy_spearman_pos_pct": round(100.0 * float(np.mean(np.array(rhos) > 0)), 2) if rhos else 0.0,
        }

    misses = df.filter(~pl.col("qid").is_in(list(hit_qids)))
    misses_sf = misses.filter(pl.col("same_formula"))
    cols = ["spec_ll_sum", "spec_ll_mean", "explained", "pred_matched_mass", "bilat_05", "bilat_10", "bilat_20", "bilat_log"]
    return {
        "all_top16": {c: eval_ranking(df, c) for c in cols},
        "misses_all_top16": {c: eval_ranking(misses, c) for c in cols},
        "misses_same_formula_top16": {c: eval_ranking(misses_sf, c) for c in cols},
    }


@torch.no_grad()
def run_q3b_writer_tf(
    truths: pl.DataFrame,
    queries_df: pl.DataFrame,
    offers: pl.DataFrame,
    donors_df: pl.DataFrame,
    hit_qids: set[int],
    device: torch.device,
) -> dict:
    """Compute clean Writer V5 teacher-forced log q(truth | S, f), log p(truth | f), and PMI on z_np."""
    t0 = perf_counter()
    print("=== Q3B: Writer V5 Teacher-Forced log q(truth | S, f) ===", flush=True)
    vocab = Vocab(tuple(json.loads((PACK / "vocab.json").read_text())["tokens"]))
    ckpt = torch.load(check_unsealed(WRITER_CKPT), map_location="cpu", weights_only=False)
    cfg = WriterConfig(**ckpt["config"])
    model = Writer(cfg, vocab).to(device).eval()
    model.load_state_dict(ckpt["model"])
    del ckpt

    ss = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
    ref_pack = WriterPack(check_unsealed(PACK))
    an_store = AnalogStore(check_unsealed(ANALOG))

    q_spec_map = {int(r["qid"]): np.asarray(r["spectra"], dtype=np.int64)[: cfg.spectra] for r in queries_df.iter_rows(named=True)}
    donor_map = {int(r["qid"]): [int(x) for x in r["donor_owner"] if int(x) >= 0][: cfg.context] for r in donors_df.iter_rows(named=True)}
    top16 = offers.filter(pl.col("source_rank") <= 16)
    by_q: dict[int, list[dict]] = {}
    for r in top16.iter_rows(named=True):
        by_q.setdefault(int(r["qid"]), []).append(r)

    active_truths = []
    raw_specs = []
    for r in truths.iter_rows(named=True):
        qid = int(r["qid"])
        sp = q_spec_map.get(qid, np.zeros(0, dtype=np.int64))
        sp = sp[ss.adduct_id[sp] >= 0]
        if len(sp) == 0:
            continue
        active_truths.append(r)
        raw_specs.append(sp)

    acq, mapped_specs = _external_acquired(ss, raw_specs, vocab, peaks=cfg.peaks)
    q_formulas_str = [r["formula"] for r in active_truths]
    q_formulas = formula_counts(q_formulas_str)
    an_list = [
        (
            np.asarray(donor_map.get(int(r["qid"]), []), dtype=np.int64),
            np.ones(len(donor_map.get(int(r["qid"]), [])), dtype=np.float32),
        )
        for r in active_truths
    ]

    N_q = len(active_truths)
    fields = evidence_fields(cfg)
    peaks_start = 1 + cfg.spectra
    mem_cond_list, mask_cond_list, ctx_mem_list, ctx_mask_list = [], [], [], []
    mem_prior_list, mask_prior_list = [], []
    counts_all = torch.as_tensor(q_formulas, device=device)

    for a in range(0, N_q, 32):
        z = min(a + 32, N_q)
        rows = hypothesis_rows(acq, cfg, mapped_specs[a:z], q_formulas[a:z])
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
        # Compute real carrier-matched cosine similarities for each query's 4 donors
        chunk_an = []
        for li in range(z - a):
            nb_m = np.asarray(donor_map.get(int(active_truths[a + li]["qid"]), []), dtype=np.int64)
            qp = int((rows["p_slot"][li] != 255).sum())
            sims = np.zeros((len(nb_m), 2), dtype=np.float32)
            for di, dm in enumerate(nb_m):
                cval = float(calc_carrier_cos(
                    li, qp, rows["p_slot"], rows["p_mz"], rows["p_w"],
                    rows["s_adduct"], an_store.adduct_carrier, int(dm),
                    an_store.cc_off, an_store.cc_mz, an_store.cc_w,
                ))
                sims[di, 0] = cval
                sims[di, 1] = cval
            chunk_an.append((nb_m, sims))
        ctx_np = _fill_context_chunk(rows, cfg, q_formulas[a:z], an_store, chunk_an, ref_pack)
        c_tok = torch.as_tensor(ctx_np["c_tok"], device=device)
        c_f = torch.as_tensor(ctx_np["c_formula"], device=device)
        c_feat = torch.as_tensor(ctx_np["c_feat"], device=device)
        p_an = torch.as_tensor(ctx_np["p_analog"], device=device)
        c_present = (c_tok != cfg.pad).any(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mc, mkc = model.encode(counts_all[a:z], **ev_t, p_analog=p_an, c_present=c_present)
            cm, cmk = model.encode_context(counts_all[a:z], mc[:, peaks_start:], c_tok, c_f, c_feat, p_an, p_w=ev_t["p_w"])
            mp, mkp = model.encode_formula(counts_all[a:z])
        mem_cond_list.append(mc)
        mask_cond_list.append(mkc)
        ctx_mem_list.append(cm)
        ctx_mask_list.append(cmk)
        mem_prior_list.append(mp)
        mask_prior_list.append(mkp)

    mem_cond = torch.cat(mem_cond_list, 0)
    mask_cond = torch.cat(mask_cond_list, 0)
    ctx_mem = torch.cat(ctx_mem_list, 0)
    ctx_mask = torch.cat(ctx_mask_list, 0)
    mem_prior = torch.cat(mem_prior_list, 0)
    mask_prior = torch.cat(mask_prior_list, 0)

    tok_rows, owner_rows, meta_rows = [], [], []
    L = cfg.max_len
    n_truth_unencodable = 0
    for qi, r in enumerate(active_truths):
        qid = int(r["qid"])
        t_f = r["formula"]
        t_mk = r["mkey"]
        mol_t = Chem.MolFromSmiles(r["smiles"])
        if mol_t is not None:
            Chem.RemoveStereochemistry(mol_t)
            t_smi = Chem.MolToSmiles(mol_t, canonical=True)
        else:
            t_smi = r["smiles"]
        enc_t = vocab.encode(t_smi)
        if enc_t is not None and len(enc_t) <= L:
            arr = np.full(L, cfg.pad, dtype=np.int64)
            arr[: len(enc_t)] = enc_t
            tok_rows.append(arr)
            owner_rows.append(qi)
            meta_rows.append((qid, True, t_smi, 0, float("nan")))
        else:
            n_truth_unencodable += 1

        for cand in by_q.get(qid, []):
            if cand["metric_key"] == t_mk or cand["formula"] != t_f:
                continue
            enc_c = vocab.encode(cand["smiles"])
            if enc_c is None or len(enc_c) > L:
                continue
            arr = np.full(L, cfg.pad, dtype=np.int64)
            arr[: len(enc_c)] = enc_c
            tok_rows.append(arr)
            owner_rows.append(qi)
            meta_rows.append((qid, False, cand["smiles"], int(cand["source_rank"]), float(cand["gen_score"])))

    tok_t = torch.from_numpy(np.stack(tok_rows, axis=0)).to(device)
    own_t = torch.tensor(owner_rows, dtype=torch.long, device=device)
    n_seq = len(tok_rows)
    log_q = np.zeros(n_seq, dtype=np.float64)
    log_p = np.zeros(n_seq, dtype=np.float64)
    n_toks = np.zeros(n_seq, dtype=np.int32)

    for a in range(0, n_seq, 128):
        z = min(a + 128, n_seq)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res_q = model.read(tok_t[a:z], own_t[a:z], counts_all, mem_cond, mask_cond, ctx_mem, ctx_mask)
            res_p = model.read(tok_t[a:z], own_t[a:z], counts_all, mem_prior, mask_prior)
        log_q[a:z] = -res_q[:, 0].float().cpu().numpy()
        log_p[a:z] = -res_p[:, 0].float().cpu().numpy()
        n_toks[a:z] = res_q[:, 1].cpu().numpy().astype(np.int32)

    records = [
        {
            "qid": qid,
            "is_truth": is_t,
            "smiles": smi,
            "source_rank": srank,
            "gen_score": gscore,
            "log_q": float(log_q[i]),
            "log_p": float(log_p[i]),
            "pmi": float(log_q[i] - log_p[i]),
            "n_toks": int(n_toks[i]),
        }
        for i, (qid, is_t, smi, srank, gscore) in enumerate(meta_rows)
    ]
    df_tf = pl.DataFrame(records)
    df_tf.write_parquet(OUT / "p1_q3b_writer_tf.parquet")

    def summarize_tf(sub: pl.DataFrame) -> dict:
        dq_max, dq_med, dpmi_max = [], [], []
        t_logq, t_logp, t_pmi, d_logq_max = [], [], [], []
        top1_q = top1_pmi = 0
        mrr_q = mrr_pmi = 0.0
        n_q = 0
        for (qid,), grp in sub.group_by("qid"):
            t_r = grp.filter(pl.col("is_truth"))
            d_r = grp.filter(~pl.col("is_truth"))
            if t_r.height != 1 or d_r.height == 0:
                continue
            n_q += 1
            lq_t, lp_t, pm_t = float(t_r["log_q"][0]), float(t_r["log_p"][0]), float(t_r["pmi"][0])
            lq_d = d_r["log_q"].to_numpy()
            pm_d = d_r["pmi"].to_numpy()
            t_logq.append(lq_t)
            t_logp.append(lp_t)
            t_pmi.append(pm_t)
            d_logq_max.append(float(np.max(lq_d)))
            dq_max.append(lq_t - float(np.max(lq_d)))
            dq_med.append(lq_t - float(np.median(lq_d)))
            dpmi_max.append(pm_t - float(np.max(pm_d)))
            rq = int(np.sum(lq_d > lq_t)) + 1
            rp = int(np.sum(pm_d > pm_t)) + 1
            if rq == 1:
                top1_q += 1
            if rp == 1:
                top1_pmi += 1
            mrr_q += 1.0 / rq
            mrr_pmi += 1.0 / rp
        return {
            "n_queries": n_q,
            "truth_log_q_median": round(float(np.median(t_logq)), 3) if t_logq else 0.0,
            "best_decoy_log_q_median": round(float(np.median(d_logq_max)), 3) if d_logq_max else 0.0,
            "truth_log_p_median": round(float(np.median(t_logp)), 3) if t_logp else 0.0,
            "truth_pmi_median": round(float(np.median(t_pmi)), 3) if t_pmi else 0.0,
            "delta_log_q_vs_best_decoy_median": round(float(np.median(dq_max)), 3) if dq_max else 0.0,
            "delta_log_q_vs_best_decoy_p25": round(float(np.quantile(dq_max, 0.25)), 3) if dq_max else 0.0,
            "delta_log_q_vs_best_decoy_p75": round(float(np.quantile(dq_max, 0.75)), 3) if dq_max else 0.0,
            "delta_log_q_vs_med_decoy_median": round(float(np.median(dq_med)), 3) if dq_med else 0.0,
            "delta_pmi_vs_best_decoy_median": round(float(np.median(dpmi_max)), 3) if dpmi_max else 0.0,
            "top1_by_log_q_pct": round(100.0 * top1_q / max(1, n_q), 2),
            "mrr_by_log_q": round(mrr_q / max(1, n_q), 4),
            "top1_by_pmi_pct": round(100.0 * top1_pmi / max(1, n_q), 2),
            "mrr_by_pmi": round(mrr_pmi / max(1, n_q), 4),
        }

    del model, mem_cond, ctx_mem, mem_prior
    torch.cuda.empty_cache()

    return {
        "elapsed_s": round(perf_counter() - t0, 2),
        "n_truth_unencodable_len_gt_162": n_truth_unencodable,
        "misses_with_right_formula_decoys": summarize_tf(df_tf.filter(~pl.col("qid").is_in(list(hit_qids)))),
        "hits_with_right_formula_decoys": summarize_tf(df_tf.filter(pl.col("qid").is_in(list(hit_qids)))),
        "all_with_right_formula_decoys": summarize_tf(df_tf),
    }


@torch.no_grad()
def run_q2_spec2fp_retrieval(
    truths: pl.DataFrame,
    hit_qids: set[int],
    device: torch.device,
) -> dict:
    """Test Spec2FP v2 retrieval over ALL 437,759 admitted COCONUT+LOTUS molecules on z_np (unrestricted + mass-windowed)."""
    t0 = perf_counter()
    print("=== Q2: Spec2FP v2 Retrieval over 437k Admitted COCONUT+LOTUS ===", flush=True)
    loaded = torch.load(check_unsealed(SPEC2FP_CKPT), map_location=device, weights_only=True)
    arch = loaded.get("architecture", "independent")
    cls = {"independent": Spec2FP, "shared": SharedSpec2FP}[arch]
    model = cls(BITS, len(loaded["adducts"])).to(device).eval()
    model.load_state_dict(loaded["state"])
    del loaded

    rows_cz = pl.read_parquet(check_unsealed(SPEC2FP_CLEAN_Z / "rows.parquet"))
    z_qids = set(truths["qid"].to_list())
    q_hyps = rows_cz.filter(pl.col("qid").is_in(list(z_qids))).select("qid", "hyp").unique().sort("qid")
    print(f"z_np queries in Spec2FP clean-z pack: {q_hyps.height}", flush=True)

    ev_root = SPEC2FP_CLEAN_Z / "right"
    ev_keys = ("mz", "weight", "fragment", "flags", "formula", "adduct", "ce", "precursor")
    tensors = {k: torch.from_numpy(np.load(check_unsealed(ev_root / f"{k}.npy"), allow_pickle=False)).to(device) for k in ev_keys}
    ranges = np.load(check_unsealed(ev_root / "block_start.npy"), allow_pickle=False)

    n_hyps = len(ranges) - 1
    lo_all, hi_all = int(ranges[0]), int(ranges[n_hyps])
    priors, resids = [], []
    for a in range(lo_all, hi_all, 256):
        z = min(a + 256, hi_all)
        vals = {k: v[a:z] for k, v in tensors.items()}
        fl = vals.pop("flags")
        spec = Evidence(**vals, valid=fl > 0, annotated=fl == 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            law = model(spec)
        priors.append(law.prior.float())
        resids.append(law.residual.float())
    lengths = torch.from_numpy(np.diff(ranges)).to(device)
    prior_all = torch.segment_reduce(torch.cat(priors, 0), "mean", lengths=lengths)
    resid_all = torch.segment_reduce(torch.cat(resids, 0), "mean", lengths=lengths)
    del tensors, priors, resids, model
    torch.cuda.empty_cache()

    sel_hyps = q_hyps["hyp"].to_numpy()
    sel_qids = q_hyps["qid"].to_list()
    p_m2 = prior_all[sel_hyps, FP_DIM : FP_DIM + 2048]
    r_m2 = resid_all[sel_hyps, FP_DIM : FP_DIM + 2048]
    post_logits = p_m2 + r_m2
    post_probs = torch.sigmoid(post_logits)
    p_sum = post_probs.sum(dim=1, keepdim=True)

    # Strict embargoed COCONUT+LOTUS bank (437,759 rows) from IsomerStore
    fk_arr = np.load(check_unsealed(DATA / "tmp/writer_v5_v4_20261128/roles-fit/forbidden_keys.npy"), allow_pickle=False)
    forbidden = {k.decode() if isinstance(k, bytes) else str(k) for k in fk_arr}
    all_c3 = pl.read_parquet(check_unsealed(DATA / "tmp/c3_search_20261124/inputs/truths.parquet"))
    forbidden.update(all_c3["mkey"].to_list())
    forbidden_b = np.array(sorted(k.encode("ascii") for k in forbidden if len(k) == 14), dtype="|S14")

    store = IsomerStore(check_unsealed(DATA / "e2s/isomers"), unmasked=True)
    np_rows = np.flatnonzero((store.flags & 6) != 0)
    np_rows = np_rows[~np.isin(store.ik14[np_rows], forbidden_b)]
    N_bank = len(np_rows)
    bank_fp = np.ascontiguousarray(store.fp[np_rows])
    # Exact neutral mass of each COCONUT/LOTUS row via its formula group
    bank_mass = store.group_mass[store.group_of(np_rows)].astype(np.float32)

    # Query exact neutral mass (from truth formula, same as precursor mass to <15ppm)
    truth_map = {int(r["qid"]): (r["smiles"], r["formula"]) for r in truths.iter_rows(named=True)}
    from casmi.chem import ELEMENT_MASSES
    el_m = np.asarray(ELEMENT_MASSES, dtype=np.float64)
    q_mass = (formula_counts([truth_map[q][1] for q in sel_qids]).astype(np.float64) @ el_m).astype(np.float32)
    q_mass_t = torch.from_numpy(q_mass).to(device).unsqueeze(1)  # (N_q, 1)

    K_TOP = 128
    N_q = len(sel_qids)
    modes = ("post_ll", "post_tanimoto", "resid_llr", "post_tanimoto_pm100da", "post_tanimoto_pm30da")
    top_scores = {m: torch.full((N_q, K_TOP), -1e9, device=device) for m in modes}
    top_idx = {m: torch.full((N_q, K_TOP), -1, dtype=torch.long, device=device) for m in modes}

    bit_shifts_be = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
    W_post_ll = post_logits.half()
    W_post_p = post_probs.half()
    W_resid = r_m2.half()

    t_scan = perf_counter()
    CHUNK = 32768
    for a in range(0, N_bank, CHUNK):
        z = min(a + CHUNK, N_bank)
        # IsomerStore.fp is np.packbits(..., bitorder="big").view(np.uint64): unpack big-endian per byte!
        u8 = bank_fp[a:z].view(np.uint8)  # (C, 256)
        t8 = torch.from_numpy(u8).to(device, non_blocking=True)
        bits = ((t8.unsqueeze(-1) >> bit_shifts_be) & 1).reshape(z - a, 2048).half()
        y_sum = bits.float().sum(dim=1).unsqueeze(0)
        m_chunk = torch.from_numpy(bank_mass[a:z]).to(device, non_blocking=True).unsqueeze(0)
        dm = (q_mass_t - m_chunk).abs()

        s_ll = (W_post_ll @ bits.T).float()
        dot_p = (W_post_p @ bits.T).float()
        s_tan = dot_p / (p_sum + y_sum - dot_p).clamp_min(1e-6)
        s_res = (W_resid @ bits.T).float()
        s_tan_100 = s_tan.masked_fill(dm > 100.0, -1e9)
        s_tan_30 = s_tan.masked_fill(dm > 30.0, -1e9)

        chunk_ids = torch.arange(a, z, device=device, dtype=torch.long).unsqueeze(0).expand(N_q, -1)
        for m, sc in (
            ("post_ll", s_ll),
            ("post_tanimoto", s_tan),
            ("resid_llr", s_res),
            ("post_tanimoto_pm100da", s_tan_100),
            ("post_tanimoto_pm30da", s_tan_30),
        ):
            tk_s, tk_i = torch.topk(sc, k=min(K_TOP, z - a), dim=1)
            tk_glob = chunk_ids.gather(1, tk_i)
            comb_s = torch.cat([top_scores[m], tk_s], dim=1)
            comb_i = torch.cat([top_idx[m], tk_glob], dim=1)
            new_s, perm = torch.topk(comb_s, k=K_TOP, dim=1)
            top_scores[m] = new_s
            top_idx[m] = comb_i.gather(1, perm)

    scan_s = perf_counter() - t_scan
    print(f"Spec2FP v2 scored {N_bank:,} COCONUT+LOTUS mols x {N_q} queries in {scan_s:.3f}s ({1000*scan_s/N_q:.2f} ms/query)!", flush=True)

    mc = morgan_cache()
    t_smis = [truth_map[q][0] for q in sel_qids]
    t_rows = mc.rows(pl.Series("smiles", t_smis), workers=1)
    t_cols = mc.columns()
    t_fps = pack_morgan(t_cols["idx"], t_cols["off"], t_rows)

    is_miss = np.array([q not in hit_qids for q in sel_qids], dtype=bool)

    # Also grab matched Q1 baseline on these EXACT same 171 queries (for apples-to-apples comparison!)
    q1_df = pl.read_parquet(OUT / "p1_q1_per_query.parquet")
    q1_sub = pl.DataFrame({"qid": sel_qids}).join(q1_df, on="qid", how="left")
    matched_baselines = {}
    for col in ("w4_max_tan", "w16_max_tan", "wk48_max_tan", "coconut_lotus_max_tan"):
        mv = q1_sub[col].to_numpy()[is_miss]
        matched_baselines[col] = {
            "median": round(float(np.median(mv)), 4),
            "mean": round(float(np.mean(mv)), 4),
            "ge_050": int(np.sum(mv >= 0.50)),
            "ge_065": int(np.sum(mv >= 0.65)),
            "ge_080": int(np.sum(mv >= 0.80)),
            "ge_050_pct": round(100.0 * float(np.mean(mv >= 0.50)), 2),
            "ge_065_pct": round(100.0 * float(np.mean(mv >= 0.65)), 2),
        }

    results = {
        "n_queries": N_q,
        "n_misses": int(is_miss.sum()),
        "bank_size": N_bank,
        "scan_gpu_s": round(scan_s, 3),
        "ms_per_query": round(1000.0 * scan_s / N_q, 2),
        "matched_171_baselines": matched_baselines,
    }
    for m in modes:
        idx_cpu = top_idx[m].cpu().numpy()
        mode_res = {}
        for k in (4, 16, 32, 128):
            max_tans = np.zeros(N_q, dtype=np.float32)
            for qi in range(N_q):
                cand_fps = bank_fp[idx_cpu[qi, :k]]
                max_tans[qi] = float(tanimoto_batch(t_fps[qi], cand_fps).max())
            mv = max_tans[is_miss]
            mode_res[f"top{k}"] = {
                "median": round(float(np.median(mv)), 4),
                "mean": round(float(np.mean(mv)), 4),
                "ge_050": int(np.sum(mv >= 0.50)),
                "ge_065": int(np.sum(mv >= 0.65)),
                "ge_080": int(np.sum(mv >= 0.80)),
                "ge_050_pct": round(100.0 * float(np.mean(mv >= 0.50)), 2),
                "ge_065_pct": round(100.0 * float(np.mean(mv >= 0.65)), 2),
                "ge_080_pct": round(100.0 * float(np.mean(mv >= 0.80)), 2),
            }
        results[m] = mode_res

    pt_idx = top_idx["post_tanimoto"].cpu().numpy()[:, :32]
    np.savez(OUT / "p1_q2_spec2fp_top32_coconut.npz", qids=np.asarray(sel_qids, dtype=np.int64), isomer_rows=np_rows[pt_idx])
    results["elapsed_s"] = round(perf_counter() - t0, 2)
    return results


def main() -> None:
    use_expandable_segments()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    with usage.Scope(whole=True) as scope:
        truths = (
            pl.read_parquet(check_unsealed(DATA / "tmp/c3_search_20261124/inputs/truths.parquet"))
            .filter(pl.col("pool") == "z_np")
            .sort("qid")
        )
        queries_df = (
            pl.read_parquet(check_unsealed(DATA / "tmp/c3_search_20261124/inputs/queries.parquet"))
            .filter(pl.col("pool") == "z_np")
            .sort("qid")
        )
        offers = pl.read_parquet(check_unsealed(ISSUE / "offers-512.parquet"))
        donors_df = pl.read_parquet(check_unsealed(ISSUE / "donors.parquet")).sort("qid")

        hit_qids = set(
            offers.join(truths.select("qid", "mkey"), on="qid", how="inner")
            .filter(pl.col("metric_key") == pl.col("mkey"))["qid"]
            .to_list()
        )

        q3c = summarize_q3c_from_parquet(truths, offers, hit_qids)
        q3b = run_q3b_writer_tf(truths, queries_df, offers, donors_df, hit_qids, device)
        q2 = run_q2_spec2fp_retrieval(truths, hit_qids, device)

        report = {
            "q3c_forward_v4": q3c,
            "q3b_writer_v5_tf": q3b,
            "q2_spec2fp_v2_coconut": q2,
            "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        }
    report["scope"] = scope.report()
    (OUT / "p1_gpu_diag.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
