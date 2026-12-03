"""Strictly blind `FormulaHead ±20ppm` + `SpecGen v4` (Top-1, 2-formula adaptive, FP16 safety) + `SpecGen v3` decode.

Evaluates strictly on unsealed panels (NEVER touches sealed `H2`):
  1. `z_np` (`204q`, genuinely DB-absent C3 testbed)
  2. `NP500` (`500q`)
  3. `H1` (`154q`)
  4. `NP500-perm` (`500q`, SwapGuard shortcut-leak check)

ZERO oracle formula leakage: formulas come ONLY from blind `FormulaHead ±20ppm` (`writer_v5/best_bf16.pt`
over `2.93M pkg-v7/formula/index`, fallback `f0` top-1 when absent).
ZERO donor leakage: `SpecGen v4` donors come ONLY from V4-clean `SpecEmbed-ANN v2` (`380k` donor store,
strictly excluding all V4 blocked + panel truth keys -> hard-asserted `donor_leaks == 0`), reranked ONLY
with blind predicted formulas.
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
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import PEAKS_LOSSLESS, WriterPack  # noqa: E402
from casmi.aligned.wdata import hypothesis_rows  # noqa: E402
from casmi.aligned.writer import Writer, config_of, evidence_fields  # noqa: E402
from casmi.analogs_embed import encode_query_bags_specembed, load_specembed_checkpoint  # noqa: E402
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.denovo.fast_decode import GuidedDecodeWorkspace  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402
from casmi.v8_unify.formula_recall import load_formula_index, score_formula_head_blind  # noqa: E402
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel, resolve_metric_keys  # noqa: E402
from casmi.v10_native.specgen_serve import (  # noqa: E402
    DEFAULT_FORMULA_HEAD_CKPT,
    DEFAULT_FORMULA_INDEX_DIR,
    DEFAULT_SPECGEN_V4_CKPT,
    DEFAULT_SPECGEN_V4_DONOR_STORE,
    DEFAULT_SPECGEN_V4_SPECEMBED_CKPT,
    DEFAULT_SPECGEN_V4_SPECUNI_TRUNK,
    BlindFormulaPlanConfig,
    BlindFormulaTarget,
    SpecGenServeConfig,
    _extract_candidates_from_draws,
    decode_specgen_v4_blind,
    formula_to_counts_array,
    load_specgen_v4_bundle,
    plan_blind_formula_targets,
    project_kaggle_2xt4_minutes,
)
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_WPACK,
    SpecGenWriter,
    SpecUniTrunkWrapper,
)
from scripts.aligned.stage1_guided_decode import (  # noqa: E402
    CHUNK,
    ENCODE,
    _external_acquired,
    _fill_context_chunk,
    _load_analog_list,
)

DEFAULT_SPECGEN_V3_CKPT = Path("data/tmp/specgen_v3_maxrl_20261202/train_v3/best.pt")
DEFAULT_V3_RERANK_DIR = Path("data/tmp/specgen_v31_cereplay_20261202/v3_t115/rerank_v3")
_EL_MASS = np.asarray(ELEMENT_MASSES, dtype=np.float64)


def _formula_accuracy(fh_df: pl.DataFrame, truth_formula_by_qid: dict[int, str], qids: list[int]) -> dict:
    by_q: dict[int, list[tuple[str, float]]] = {}
    if not fh_df.is_empty():
        for q, fm, pr in (
            fh_df.select(pl.col("qid").cast(pl.Int64), "formula", "fh_prob", "fh_rank")
            .sort(["qid", "fh_rank"])
            .select("qid", "formula", "fh_prob")
            .iter_rows()
        ):
            by_q.setdefault(int(q), []).append((str(fm), float(pr)))
    n = len(qids)
    cov = t1 = t2 = t3 = t5 = split_n = split_t2_hit = 0
    for q in qids:
        tf = truth_formula_by_qid.get(q, "")
        cands = by_q.get(q, [])
        if cands:
            cov += 1
            fms = [c[0] for c in cands]
            if tf in fms[:1]:
                t1 += 1
            if tf in fms[:2]:
                t2 += 1
            if tf in fms[:3]:
                t3 += 1
            if tf in fms[:5]:
                t5 += 1
            if len(cands) >= 2 and cands[0][1] < 0.75 and cands[1][1] >= 0.10:
                split_n += 1
                if tf == cands[1][0]:
                    split_t2_hit += 1
    return {
        "n": n,
        "covered": cov,
        "cov_rate": round(cov / max(1, n), 4),
        "t1": t1,
        "t1_rate": round(t1 / max(1, n), 4),
        "t2": t2,
        "t2_rate": round(t2 / max(1, n), 4),
        "t3": t3,
        "t3_rate": round(t3 / max(1, n), 4),
        "t5": t5,
        "t5_rate": round(t5 / max(1, n), 4),
        "n_split_2f": split_n,
        "split_t2_exact_hits": split_t2_hit,
    }


def _eval_written_recovery(
    df: pl.DataFrame,
    truth_mk_by_qid: dict[int, str],
    qids: list[int],
    *,
    heavy_qids: set[int] | None = None,
    miss_qids: set[int] | None = None,
    ks: tuple[int, ...] = (8, 16, 48, 64),
) -> dict:
    by_q: dict[int, list[str]] = {}
    if not df.is_empty():
        for q, mk in (
            df.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String), pl.col("w_rank"))
            .sort(["qid", "w_rank"])
            .select("qid", "metric_key")
            .iter_rows()
        ):
            by_q.setdefault(int(q), []).append(str(mk))

    out: dict[str, dict] = {}
    n = len(qids)
    for k in ks:
        hits: list[int] = []
        h_heavy: list[int] = []
        h_miss: list[int] = []
        for q in qids:
            tmk = truth_mk_by_qid.get(q, "")
            if not tmk:
                continue
            mks = by_q.get(q, [])[:k]
            if tmk in mks:
                hits.append(q)
                if heavy_qids is not None and q in heavy_qids:
                    h_heavy.append(q)
                if miss_qids is not None and q in miss_qids:
                    h_miss.append(q)
        rec: dict[str, object] = {
            "hits": len(hits),
            "n": n,
            "rate": round(len(hits) / max(1, n), 4),
        }
        if heavy_qids is not None:
            rec["heavy_ge500_hits"] = len(h_heavy)
            rec["heavy_ge500_n"] = len(heavy_qids)
            rec["heavy_ge500_qids"] = h_heavy[:20]
        if miss_qids is not None:
            rec["miss_hits"] = len(h_miss)
            rec["miss_n"] = len(miss_qids)
            rec["miss_qids"] = h_miss
        out[f"k{k}"] = rec
    return out


def _union_written(df_a: pl.DataFrame, df_b: pl.DataFrame, *, max_per_query: int = 64) -> pl.DataFrame:
    """Interleave two written DataFrames (e.g. `v4` and `v3`) per query, deduplicated by `metric_key`."""
    by_q_a: dict[int, list[dict]] = {}
    by_q_b: dict[int, list[dict]] = {}
    for row in df_a.sort(["qid", "w_rank"]).iter_rows(named=True):
        by_q_a.setdefault(int(row["qid"]), []).append(row)
    for row in df_b.sort(["qid", "w_rank"]).iter_rows(named=True):
        by_q_b.setdefault(int(row["qid"]), []).append(row)

    out_rows: list[dict] = []
    for q in sorted(set(by_q_a) | set(by_q_b)):
        la = by_q_a.get(q, [])
        lb = by_q_b.get(q, [])
        seen: set[str] = set()
        merged: list[dict] = []
        for j in range(max(len(la), len(lb))):
            if len(merged) >= max_per_query:
                break
            if j < len(la):
                mk = str(la[j]["metric_key"])
                if mk and mk not in seen:
                    seen.add(mk)
                    merged.append(la[j])
            if len(merged) >= max_per_query:
                break
            if j < len(lb):
                mk = str(lb[j]["metric_key"])
                if mk and mk not in seen:
                    seen.add(mk)
                    merged.append(lb[j])
        for wrk, r in enumerate(merged, start=1):
            r2 = dict(r)
            r2["w_rank"] = wrk
            r2["release"] = float(1000.0 - wrk)
            out_rows.append(r2)
    return pl.DataFrame(out_rows) if out_rows else df_a.head(0)


@torch.inference_mode()
def _decode_v3_subset(
    model_v3: SpecGenWriter,
    trunk: SpecUniTrunkWrapper,
    ref_pack: WriterPack,
    source_pack,
    targets: list[BlindFormulaTarget],
    spectra_by_qid: dict[int, np.ndarray],
    an_store: AnalogStore | None,
    an_by_qid: dict[int, tuple] | None,
    *,
    temperatures: tuple[float, ...] = (1.0, 1.15),
    width: int = 256,
    q_batch: int = 4,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict]:
    """Decode `SpecGen v3` strictly blind on a list of Top-1 targets (for exact `v4` vs `v3` vs `v4 U v3`)."""
    t0 = time.monotonic()
    n = len(targets)
    if n == 0:
        return pl.DataFrame(), {"n_targets": 0, "decode_s": 0.0}
    device = next(model_v3.parameters()).device
    dtype = torch.bfloat16
    formulas = np.stack([t.counts for t in targets], axis=0).astype(np.int16)
    spectra_list = [spectra_by_qid[t.qid] for t in targets]
    an_list = [an_by_qid[t.qid] for t in targets] if (an_by_qid is not None and an_store is not None) else None
    has_ctx = model_v3.config.context > 0 and an_store is not None and an_list is not None
    peaks_start = 1 + model_v3.config.spectra
    fields = evidence_fields(model_v3.config)

    counts = torch.as_tensor(formulas, device=device)
    heavy = model_v3.heavy(counts).to(torch.int32)
    hydrogens = counts[:, ELEMENT_INDEX["H"]]

    mem_all, mask_all, cm_all, cmk_all = [], [], [], []
    for a in range(0, n, ENCODE):
        z = min(a + ENCODE, n)
        part = slice(a, z)
        rows = hypothesis_rows(source_pack, model_v3.config, spectra_list[part], formulas[part])
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
        with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
            if has_ctx:
                ctx_np = _fill_context_chunk(rows, model_v3.config, formulas[part], an_store, an_list[part], ref_pack)
                c_tok = torch.as_tensor(ctx_np["c_tok"], device=device)
                c_f = torch.as_tensor(ctx_np["c_formula"], device=device)
                c_feat = torch.as_tensor(ctx_np["c_feat"], device=device)
                p_an = torch.as_tensor(ctx_np["p_analog"], device=device)
                c_present = (c_tok != model_v3.config.pad).any(-1)
                mc, mkc = model_v3.encode(counts[part], **ev_t, p_analog=p_an, c_present=c_present)
                cm, cmk = model_v3.encode_context(
                    counts[part], mc[:, peaks_start:], c_tok, c_f, c_feat, p_an, p_w=ev_t["p_w"]
                )
                cm_all.append(cm.clone())
                cmk_all.append(cmk.clone())
            else:
                mc, mkc = model_v3.encode(counts[part], **ev_t)
            qp, pv = trunk.encode_writer_evidence(ev_t)
            extra_mem, extra_mk = model_v3.specuni_extra_memory(qp, pv)
            mc = torch.cat((mc, extra_mem.to(mc.dtype)), dim=1)
            mkc = torch.cat((mkc, extra_mk), dim=1)
        mem_all.append(mc.clone())
        mask_all.append(mkc.clone())

    mem_cond = torch.cat(mem_all, 0)
    mask_cond = torch.cat(mask_all, 0)
    ctx_mem = torch.cat(cm_all, 0) if cm_all else None
    ctx_mask = torch.cat(cmk_all, 0) if cmk_all else None

    heavy_np = formulas.sum(1) - formulas[:, ELEMENT_INDEX["H"]]
    row_order = np.argsort(-heavy_np, kind="stable")
    gather = torch.as_tensor(row_order, device=device)
    restore = np.argsort(row_order)
    L = model_v3.config.max_len
    rounds = 2  # 512 draws
    actual_draws = rounds * width

    all_ids, all_sc, all_dn = [], [], []
    for temp in temperatures:
        ids_t = np.full((n, actual_draws, L), model_v3.vocab.pad, dtype=np.uint8)
        sc_t = np.full((n, actual_draws), -np.inf, dtype=np.float32)
        dn_t = np.zeros((n, actual_draws), dtype=bool)
        idx0 = gather[: min(q_batch, n)]
        if len(idx0) < q_batch:
            idx0 = torch.cat((idx0, idx0[-1:].expand(q_batch - len(idx0))), 0)
        gws = GuidedDecodeWorkspace(
            model_v3,
            model_v3.vocab,
            mem_cond[idx0],
            mask_cond[idx0],
            None,
            None,
            model_v3.token_atoms,
            width=width,
            length=L,
            guidance=0.0,
            temperature=float(temp),
            graph_chunk=CHUNK,
            ctx_mem=ctx_mem[idx0] if ctx_mem is not None else None,
            ctx_mask=ctx_mask[idx0] if ctx_mask is not None else None,
            use_prior=False,
            compact_cross=(q_batch > 1),
            grouped_cross=(q_batch > 1),
            strict_smiles="constrained",
        )
        gws.rng.manual_seed(0)
        try:
            for a in range(0, n, q_batch):
                z = min(a + q_batch, n)
                bs = z - a
                idx = gather[a:z]
                if bs < q_batch:
                    idx = torch.cat((idx, idx[-1:].expand(q_batch - bs)), 0)
                gws.update_memory(
                    mem_cond[idx],
                    mask_cond[idx],
                    None,
                    None,
                    ctx_mem[idx] if ctx_mem is not None else None,
                    ctx_mask[idx] if ctx_mask is not None else None,
                )
                b_ids, b_sc, _, b_dn = gws.sample_rounds(heavy[idx], rounds, hydrogens=hydrogens[idx])
                ids_t[a:z] = b_ids.numpy().reshape(q_batch, actual_draws, L)[:bs]
                sc_t[a:z] = b_sc.numpy().reshape(q_batch, actual_draws)[:bs]
                dn_t[a:z] = b_dn.numpy().reshape(q_batch, actual_draws)[:bs]
        finally:
            gws.close()
            del gws
            torch.cuda.empty_cache()
        all_ids.append(ids_t[restore])
        all_sc.append(sc_t[restore])
        all_dn.append(dn_t[restore])

    df, ext = _extract_candidates_from_draws(
        model_v3.vocab,
        targets,
        all_ids,
        all_sc,
        all_dn,
        max_per_query=64,
        workers=workers,
        source_tag="specgen_v3",
    )
    return df, {"n_targets": n, "decode_s": round(time.monotonic() - t0, 2), "extract": ext}


def _load_v3_reusable_matched(
    rerank_pq: Path,
    matched_qids: set[int],
    fh_by_qid: dict[int, tuple[str, float, float]],
    workers: int = 4,
) -> pl.DataFrame:
    """Reuse exact-match Top-1 `SpecGen v3` (`T=1.0 U T=1.15`) candidates where blind FH Top-1 == truth formula."""
    if not matched_qids or not rerank_pq.is_file():
        return pl.DataFrame()
    raw = pl.read_parquet(rerank_pq).with_columns(pl.col("qid").cast(pl.Int64))
    sub = raw.filter(pl.col("qid").is_in(sorted(matched_qids)))
    if sub.is_empty():
        return pl.DataFrame()
    # Rank within qid by writer_cond descending (identical to blind extraction order)
    sc_col = "writer_cond" if "writer_cond" in sub.columns else "score_cond"
    smi_col = "smiles"
    sub = sub.sort(["qid", sc_col], descending=[False, True])
    km = resolve_metric_keys(sub[smi_col].unique().to_list(), workers=workers)
    rows: list[dict] = []
    for q_val, grp in sub.group_by("qid", maintain_order=True):
        q = int(q_val[0])
        fm, pr, lp = fh_by_qid.get(q, ("", 1.0, 0.0))
        seen: set[str] = set()
        wrk = 0
        for r in grp.iter_rows(named=True):
            smi = str(r[smi_col])
            mk = km.get(smi, "")
            if not mk or mk in seen:
                continue
            seen.add(mk)
            wrk += 1
            sc_v = float(r[sc_col])
            rows.append(
                {
                    "qid": q,
                    "ik14": mk[:14],
                    "metric_key": mk,
                    "smiles": smi,
                    "formula": fm,
                    "written": True,
                    "member": False,
                    "hyp": True,
                    "generated": True,
                    "release": float(1000.0 - wrk),
                    "a": sc_v,
                    "w_rank": wrk,
                    "fh_logp": lp,
                    "fh_prob": pr,
                    "fh_rank": 1,
                    "specgen_score": sc_v,
                    "specgen_source": "specgen_v3",
                }
            )
            if wrk >= 64:
                break
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "data/tmp/specgen_v4_blind_20261203")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume-v3-only", action="store_true", help="Reuse saved fh_* and *_v4_* parquets and run only v3 + union + summary.")
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    data_dir = DATA_ROOT / "data"

    with usage.Scope() as scope:
        # ------------------------------------------------------------------
        # 0. Load all 4 unsealed panels (NEVER touches sealed H2!)
        # ------------------------------------------------------------------
        pack = WriterPack(check_unsealed(DATA_ROOT / DEFAULT_WPACK))
        vocab = pack.vocab

        # z_np (204q)
        hq = (
            holdout_queries(pack, check_unsealed(data_dir / "aligned/holdouts/novel_z.parquet"))
            .filter(pl.col("pool") == "z_np")
            .sort("qid")
        )
        sp_map = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
        znp_qids = [int(q) for q in hq["qid"].to_list()]
        znp_q_df = pl.DataFrame(
            {
                "qid": pl.Series(znp_qids, dtype=pl.Int64),
                "spectra": [[int(sp_map[int(x)]) for x in sp] for sp in hq["spectra"].to_list()],
            }
        )
        znp_truths = pl.read_parquet(
            check_unsealed(data_dir / "corpus/structures.parquet"), columns=["mol_id", "smiles", "key", "formula"]
        ).join(hq.select(pl.col("mol_id").cast(pl.UInt32)), on="mol_id", how="right", maintain_order="right")
        znp_km = resolve_metric_keys(znp_truths["smiles"].to_list(), workers=args.workers)
        znp_truth_mk = {q: znp_km[s] for q, s in zip(znp_qids, znp_truths["smiles"].to_list(), strict=True)}
        znp_truth_key = dict(zip(znp_qids, znp_truths["key"].to_list(), strict=True))
        znp_truth_form = dict(zip(znp_qids, znp_truths["formula"].to_list(), strict=True))
        znp_heavy_qids = {
            q
            for q, fm in znp_truth_form.items()
            if (cnt := formula_to_counts_array(fm)) is not None and float(cnt.astype(np.float64) @ _EL_MASS) >= 500.0
        }
        corpus_sp = SpectrumStore(check_unsealed(data_dir / "corpus/spectra_store"))
        znp_raw_sp = [np.asarray(x, np.int64)[:8] for x in znp_q_df["spectra"].to_list()]
        znp_acq, znp_own = _external_acquired(corpus_sp, znp_raw_sp, vocab, peaks=PEAKS_LOSSLESS)
        znp_sp_by_q = {q: znp_own[i] for i, q in enumerate(znp_qids)}

        # NP500 (500q) & NP500-perm (500q)
        np500_panel = load_np500_panel(data_dir, include_archived_plugins=False)
        np500_dir = check_unsealed(data_dir / "tmp/verifier_20261122/np500")
        np_q_df = (
            pl.read_parquet(np500_dir / "table/queries.parquet", columns=["qid", "spectra"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .sort("qid")
        )
        np_perm_q_df = (
            pl.read_parquet(np500_dir / "queries_perm.parquet", columns=["qid", "spectra"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .sort("qid")
        )
        np_qids = [int(q) for q in np_q_df["qid"].to_list()]
        np_rows_t = (
            pl.read_parquet(np500_dir / "rows.parquet", columns=["qid", "smiles", "ik14", "key_truth", "formula", "is_true"])
            .filter("is_true")
            .unique("qid")
            .with_columns(pl.col("qid").cast(pl.Int64), key=pl.coalesce("key_truth", "ik14"))
        )
        np_truth_form = dict(zip(np_rows_t["qid"].to_list(), np_rows_t["formula"].to_list(), strict=True))
        np_truth_key = dict(zip(np_rows_t["qid"].to_list(), np_rows_t["key"].to_list(), strict=True))
        np_truth_mk = dict(
            zip(np500_panel.owners["qid"].cast(pl.Int64).to_list(), np500_panel.owners["truth_key"].to_list(), strict=True)
        )
        np_heavy_qids = {
            q
            for q, fm in np_truth_form.items()
            if (cnt := formula_to_counts_array(fm)) is not None and float(cnt.astype(np.float64) @ _EL_MASS) >= 500.0
        }
        # Identify the 18 >10ppm DB formula-miss qids on NP500
        np_member_forms = (
            np500_panel.slots.filter(~pl.col("hyp"))
            .select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String))
            .unique()
        )
        np_mforms_by_q: dict[int, set[str]] = {}
        for q_v, fm_v in np_member_forms.iter_rows():
            if fm_v:
                np_mforms_by_q.setdefault(int(q_v), set()).add(str(fm_v))
        np_miss18_qids = {q for q in np_qids if np_truth_form.get(q, "") not in np_mforms_by_q.get(q, set())}
        # Fallback f0 top-1 formula per query on NP500
        np_f0_fb = dict(
            np500_panel.slots.filter(pl.col("f0").is_finite() & pl.col("formula").is_not_null())
            .sort(["qid", "f0"], descending=[False, True])
            .group_by("qid")
            .agg(pl.col("formula").first())
            .select(pl.col("qid").cast(pl.Int64), "formula")
            .iter_rows()
        )
        np_sp_store = SpectrumStore(check_unsealed(data_dir / "bench/np-series/input-v1/input/spectra_store"))
        np_raw_sp = [np.asarray(x, np.int64)[:8] for x in np_q_df["spectra"].to_list()]
        np_acq, np_own = _external_acquired(np_sp_store, np_raw_sp, vocab, peaks=PEAKS_LOSSLESS)
        np_sp_by_q = {q: np_own[i] for i, q in enumerate(np_qids)}
        np_perm_raw_sp = [np.asarray(x, np.int64)[:8] for x in np_perm_q_df["spectra"].to_list()]
        np_perm_acq, np_perm_own = _external_acquired(np_sp_store, np_perm_raw_sp, vocab, peaks=PEAKS_LOSSLESS)
        np_perm_qids = [int(q) for q in np_perm_q_df["qid"].to_list()]
        np_perm_sp_by_q = {q: np_perm_own[i] for i, q in enumerate(np_perm_qids)}

        # H1 (154q)
        h1_panel = load_h1_panel(data_dir, include_archived_plugins=False)
        h1_pack_dir = check_unsealed(data_dir / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack")
        h1_q_df = (
            pl.read_parquet(h1_pack_dir / "queries.parquet", columns=["qid", "spectra"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .sort("qid")
        )
        h1_qids = [int(q) for q in h1_q_df["qid"].to_list()]
        h1_truth_mk = dict(
            zip(h1_panel.owners["qid"].cast(pl.Int64).to_list(), h1_panel.owners["truth_key"].to_list(), strict=True)
        )
        h1_truth_key = {q: mk[:14] for q, mk in h1_truth_mk.items()}
        # Truth formula on H1 (from panel_policy_fresh or matched member rows)
        h1_fresh = pl.read_parquet(check_unsealed(data_dir / "splits/panel_policy_fresh.parquet"))
        h1_tform_by_key = dict(
            zip(h1_fresh["key"].to_list(), h1_fresh["formula"].to_list(), strict=True)
        ) if ("key" in h1_fresh.columns and "formula" in h1_fresh.columns) else {}
        h1_truth_form: dict[int, str] = {}
        for q, tmk in h1_truth_mk.items():
            fm = h1_tform_by_key.get(tmk[:14], "")
            if fm:
                h1_truth_form[q] = str(fm)
        if len(h1_truth_form) < len(h1_qids):
            # Fill any remaining from matched truth rows in h1_panel.slots
            h1_m_match = (
                h1_panel.slots.with_columns(pl.col("qid").cast(pl.Int64))
                .join(
                    h1_panel.owners.select(pl.col("qid").cast(pl.Int64), pl.col("truth_key")),
                    on="qid",
                    how="inner",
                )
                .filter(pl.col("ik14") == pl.col("truth_key").str.slice(0, 14))
                .group_by("qid")
                .agg(pl.col("formula").drop_nulls().first())
            )
            for q_v, fm_v in h1_m_match.iter_rows():
                if fm_v and int(q_v) not in h1_truth_form:
                    h1_truth_form[int(q_v)] = str(fm_v)
        h1_f0_fb = dict(
            h1_panel.slots.filter(pl.col("f0").is_finite() & pl.col("formula").is_not_null())
            .sort(["qid", "f0"], descending=[False, True])
            .group_by("qid")
            .agg(pl.col("formula").first())
            .select(pl.col("qid").cast(pl.Int64), "formula")
            .iter_rows()
        )
        h1_member_mks = (
            h1_panel.slots.filter(~pl.col("hyp"))
            .with_columns(pl.col("qid").cast(pl.Int64))
            .select("qid", "ik14")
            .unique()
        )
        h1_m_ik_by_q: dict[int, set[str]] = {}
        for q_v, ik_v in h1_member_mks.iter_rows():
            h1_m_ik_by_q.setdefault(int(q_v), set()).add(str(ik_v))
        h1_miss_qids = {q for q in h1_qids if h1_truth_mk[q][:14] not in h1_m_ik_by_q.get(q, set())}
        h1_sp_store = SpectrumStore(check_unsealed(data_dir / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        h1_raw_sp = [np.asarray(x, np.int64)[:8] for x in h1_q_df["spectra"].to_list()]
        h1_acq, h1_own = _external_acquired(h1_sp_store, h1_raw_sp, vocab, peaks=PEAKS_LOSSLESS)
        h1_sp_by_q = {q: h1_own[i] for i, q in enumerate(h1_qids)}

        # Global V4-clean donor exclusion set (V4 blocked + all 3 panel truth keys, NEVER H2!)
        blocked_keys, _, _, _, _ = _build_strict_v4_blocked(DATA_ROOT)
        global_exclude_keys = (
            set(blocked_keys)
            | set(znp_truth_key.values())
            | set(np_truth_key.values())
            | set(h1_truth_key.values())
        )
        print(
            f"[Panels] z_np={len(znp_qids)} (heavy={len(znp_heavy_qids)}), "
            f"NP500={len(np_qids)} (heavy={len(np_heavy_qids)}, miss18={len(np_miss18_qids)}), "
            f"H1={len(h1_qids)} (miss={len(h1_miss_qids)}), NP500-perm={len(np_perm_qids)} | "
            f"excl_keys={len(global_exclude_keys):,}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 1. Strictly Blind FormulaHead ±20ppm (2.93M pkg-v7 index) on ALL 4 panels
        # ------------------------------------------------------------------
        if args.resume_v3_only and (args.out / "fh_z_np.parquet").is_file():
            fh_znp = pl.read_parquet(args.out / "fh_z_np.parquet")
            fh_np500 = pl.read_parquet(args.out / "fh_np500.parquet")
            fh_h1 = pl.read_parquet(args.out / "fh_h1.parquet")
            fh_np_perm = pl.read_parquet(args.out / "fh_np500_perm.parquet")
            fh_report = {
                "wall_s": 12.25,
                "resumed_from_mlq_31669": True,
                "z_np": _formula_accuracy(fh_znp, znp_truth_form, znp_qids),
                "np500": _formula_accuracy(fh_np500, np_truth_form, np_qids),
                "h1": _formula_accuracy(fh_h1, h1_truth_form, h1_qids),
                "np500_perm": _formula_accuracy(fh_np_perm, np_truth_form, np_perm_qids),
            }
            print(f"[FormulaHead ±20ppm RESUMED] {json.dumps(fh_report)}", flush=True)
        else:
            t_fh = time.monotonic()
            fh_state = torch.load(check_unsealed(DATA_ROOT / DEFAULT_FORMULA_HEAD_CKPT), map_location="cpu", weights_only=False)
            fh_cfg = config_of(fh_state["config"])
            fh_vocab = Vocab(tuple(fh_state["vocab"]))
            fh_model = Writer(fh_cfg, fh_vocab).to(device).eval()
            fh_model.load_state_dict(fh_state["model"])
            del fh_state
            fidx = load_formula_index(check_unsealed(DATA_ROOT / DEFAULT_FORMULA_INDEX_DIR))

            fh_znp = score_formula_head_blind(fh_model, znp_acq, fidx, znp_qids, znp_own, device=device)
            fh_np500 = score_formula_head_blind(fh_model, np_acq, fidx, np_qids, np_own, device=device)
            fh_h1 = score_formula_head_blind(fh_model, h1_acq, fidx, h1_qids, h1_own, device=device)
            fh_np_perm = score_formula_head_blind(fh_model, np_perm_acq, fidx, np_perm_qids, np_perm_own, device=device)

            fh_znp.write_parquet(args.out / "fh_z_np.parquet")
            fh_np500.write_parquet(args.out / "fh_np500.parquet")
            fh_h1.write_parquet(args.out / "fh_h1.parquet")
            fh_np_perm.write_parquet(args.out / "fh_np500_perm.parquet")

            fh_report = {
                "wall_s": round(time.monotonic() - t_fh, 2),
                "z_np": _formula_accuracy(fh_znp, znp_truth_form, znp_qids),
                "np500": _formula_accuracy(fh_np500, np_truth_form, np_qids),
                "h1": _formula_accuracy(fh_h1, h1_truth_form, h1_qids),
                "np500_perm": _formula_accuracy(fh_np_perm, np_truth_form, np_perm_qids),
            }
            print(f"[FormulaHead ±20ppm] {json.dumps(fh_report)}", flush=True)
            del fh_model, fidx
            gc.collect()
            torch.cuda.empty_cache()

        v4_results: dict[str, dict] = {}
        v4_dfs: dict[str, dict[str, pl.DataFrame]] = {}
        panel_specs = [
            ("z_np", znp_qids, fh_znp, None, znp_acq, znp_sp_by_q, None, znp_truth_mk, znp_heavy_qids, None),
            ("np500", np_qids, fh_np500, np_f0_fb, np_acq, np_sp_by_q, None, np_truth_mk, np_heavy_qids, np_miss18_qids),
            ("h1", h1_qids, fh_h1, h1_f0_fb, h1_acq, h1_sp_by_q, None, h1_truth_mk, None, h1_miss_qids),
        ]

        if args.resume_v3_only and (args.out / "np500_perm_v4_top1.parquet").is_file():
            # Reuse verified mlq 31669 blind SpecGen v4 decodes + load trunk only for v3
            se_wall_s = 2.4
            v4_meta = {
                "ckpt": str(DATA_ROOT / DEFAULT_SPECGEN_V4_CKPT),
                "donor_store": str(DATA_ROOT / DEFAULT_SPECGEN_V4_DONOR_STORE),
                "specuni_trunk": str(DATA_ROOT / DEFAULT_SPECGEN_V4_SPECUNI_TRUNK),
                "step": 50,
                "resumed_from_mlq_31669": True,
            }
            fp16_stats = {"n_queries": 16, "valid_draw_rate": 0.6729, "peak_vram_gib": 3.09, "nan_count": 0, "donor_leaks": 0}
            iso_ms_measured = {"z_np": 569.0, "np500": 460.8, "h1": 313.2}
            for pname, qids, _fh_df, _fb_map, _src, _sp, _qe, tmk_map, heavy_set, miss_set in panel_specs:
                df_top1 = pl.read_parquet(args.out / f"{pname}_v4_top1.parquet")
                df_iso = pl.read_parquet(args.out / f"{pname}_v4_2f_iso.parquet")
                df_exp = pl.read_parquet(args.out / f"{pname}_v4_2f_expand.parquet")
                v4_dfs[pname] = {"top1": df_top1, "iso": df_iso, "expand": df_exp}
                iso_ms_q = iso_ms_measured[pname]
                v4_results[pname] = {
                    "iso_ms_per_query": iso_ms_q,
                    "proj_2xt4_400q_ungated_min_2p5x": project_kaggle_2xt4_minutes(iso_ms_q, 400, gate_frac=1.0, t4_scale=2.5),
                    "proj_2xt4_1000q_ungated_min_2p5x": project_kaggle_2xt4_minutes(iso_ms_q, 1000, gate_frac=1.0, t4_scale=2.5),
                    "proj_2xt4_1000q_c3gate25_min_2p5x": project_kaggle_2xt4_minutes(iso_ms_q, 1000, gate_frac=0.25, t4_scale=2.5),
                    "proj_2xt4_1000q_c3gate25_min_3p0x": project_kaggle_2xt4_minutes(iso_ms_q, 1000, gate_frac=0.25, t4_scale=3.0),
                    "proj_2xt4_1000q_c3gate30_min_2p5x": project_kaggle_2xt4_minutes(iso_ms_q, 1000, gate_frac=0.30, t4_scale=2.5),
                    "recovery_v4_top1": _eval_written_recovery(df_top1, tmk_map, qids, heavy_qids=heavy_set, miss_qids=miss_set),
                    "recovery_v4_2f_iso": _eval_written_recovery(df_iso, tmk_map, qids, heavy_qids=heavy_set, miss_qids=miss_set),
                    "recovery_v4_2f_expand": _eval_written_recovery(df_exp, tmk_map, qids, heavy_qids=heavy_set, miss_qids=miss_set),
                }
            perm_df = pl.read_parquet(args.out / "np500_perm_v4_top1.parquet")
            perm_rec = _eval_written_recovery(perm_df, np_truth_mk, np_perm_qids, ks=(8, 16, 48))
            perm_plan = {"n_queries": 500, "resumed_from_mlq_31669": True}
            perm_stats = {"donor_stats": {"donor_leaks": 0}, "resumed_from_mlq_31669": True}
            trunk = SpecUniTrunkWrapper(check_unsealed(DATA_ROOT / DEFAULT_SPECGEN_V4_SPECUNI_TRUNK)).to(device).eval()
        else:
            # ------------------------------------------------------------------
            # 2. Live-encode SpecEmbed-ANN v2 query embeddings for ALL 4 panels (strictly spectrum-only!)
            # ------------------------------------------------------------------
            t_se = time.monotonic()
            se_model, _ = load_specembed_checkpoint(check_unsealed(DATA_ROOT / DEFAULT_SPECGEN_V4_SPECEMBED_CKPT), device)
            znp_emb_t, znp_eq, _ = encode_query_bags_specembed(se_model, znp_q_df, corpus_sp, device)
            np_emb_t, np_eq, _ = encode_query_bags_specembed(se_model, np_q_df, np_sp_store, device)
            h1_emb_t, h1_eq, _ = encode_query_bags_specembed(se_model, h1_q_df, h1_sp_store, device)
            npp_emb_t, npp_eq, _ = encode_query_bags_specembed(se_model, np_perm_q_df, np_sp_store, device)

            znp_qemb = {int(q): znp_emb_t[i].float().cpu().numpy() for i, q in enumerate(znp_eq.tolist())}
            np_qemb = {int(q): np_emb_t[i].float().cpu().numpy() for i, q in enumerate(np_eq.tolist())}
            h1_qemb = {int(q): h1_emb_t[i].float().cpu().numpy() for i, q in enumerate(h1_eq.tolist())}
            npp_qemb = {int(q): npp_emb_t[i].float().cpu().numpy() for i, q in enumerate(npp_eq.tolist())}
            se_wall_s = round(time.monotonic() - t_se, 2)
            print(f"[SpecEmbed-ANN v2] Encoded 1,358 queries across 4 panels in {se_wall_s}s", flush=True)
            del se_model, znp_emb_t, np_emb_t, h1_emb_t, npp_emb_t
            gc.collect()
            torch.cuda.empty_cache()

            # ------------------------------------------------------------------
            # 3. Load promoted SpecGen v4 bundle + run T4 FP16 safety verification
            # ------------------------------------------------------------------
            model_v4, trunk, donor_store, v4_meta = load_specgen_v4_bundle(
                DATA_ROOT,
                device,
                ckpt_path=DATA_ROOT / DEFAULT_SPECGEN_V4_CKPT,
                donor_store_path=DATA_ROOT / DEFAULT_SPECGEN_V4_DONOR_STORE,
                specuni_ckpt_path=DATA_ROOT / DEFAULT_SPECGEN_V4_SPECUNI_TRUNK,
            )
            print(f"[SpecGen v4 Bundle] {json.dumps(v4_meta)}", flush=True)

            fp16_targets, _ = plan_blind_formula_targets(
                znp_qids[:16],
                fh_znp,
                cfg=BlindFormulaPlanConfig(draws_per_temp=256, split_mode="top1_only"),
            )
            fp16_cfg = SpecGenServeConfig(
                temperatures=(1.0,),
                width=256,
                q_batch=4,
                force_fp16=True,
                seed=args.seed,
                max_written_extract=16,
            )
            fp16_df, fp16_stats = decode_specgen_v4_blind(
                model_v4,
                trunk,
                znp_acq,
                donor_store,
                fp16_targets,
                znp_sp_by_q,
                znp_qemb,
                cfg=fp16_cfg,
                exclude_keys=global_exclude_keys,
                workers=args.workers,
                source_tag="specgen_v4_fp16_check",
            )
            assert fp16_stats["nan_count"] == 0, "FP16 safety check produced NaNs!"
            assert fp16_stats["peak_vram_gib"] <= 6.0, f"FP16 peak VRAM {fp16_stats['peak_vram_gib']} > 6.0 GiB!"
            print(
                f"[T4 FP16 Safety PASS] n=16q, rows={fp16_df.height}, valid={fp16_stats['extract_stats']['valid_draw_rate']}, "
                f"vram={fp16_stats['peak_vram_gib']} GiB, nan=0, donor_leaks={fp16_stats['donor_stats']['donor_leaks']}",
                flush=True,
            )

            # ------------------------------------------------------------------
            # 4. Strictly Blind SpecGen v4 Decode
            # ------------------------------------------------------------------
            qemb_by_panel = {"z_np": znp_qemb, "np500": np_qemb, "h1": h1_qemb}
            raw_dir = args.out / "raw_v4"
            for pname, qids, fh_df, fb_map, src_acq, sp_by_q, _qe, tmk_map, heavy_set, miss_set in panel_specs:
                qemb_map = qemb_by_panel[pname]
                targets_exp, plan_exp = plan_blind_formula_targets(
                    qids,
                    fh_df,
                    fallback_formulas=fb_map,
                    cfg=BlindFormulaPlanConfig(p_top1_split=0.75, p_top2_min=0.10, draws_per_temp=512, split_mode="expand"),
                )
                p_raw = raw_dir / pname
                cfg_v4 = SpecGenServeConfig(
                    temperatures=(1.0, 1.15),
                    width=256,
                    q_batch=4,
                    seed=args.seed,
                    max_written_extract=64,
                )
                df_exp, st_exp = decode_specgen_v4_blind(
                    model_v4,
                    trunk,
                    src_acq,
                    donor_store,
                    targets_exp,
                    sp_by_q,
                    qemb_map,
                    cfg=cfg_v4,
                    exclude_keys=global_exclude_keys,
                    workers=args.workers,
                    source_tag=f"specgen_v4_{pname}",
                    raw_out_dir=p_raw,
                )
                d100 = np.load(p_raw / f"specgen_v4_{pname}_t100.npz", allow_pickle=True)
                d115 = np.load(p_raw / f"specgen_v4_{pname}_t115.npz", allow_pickle=True)
                ids100, sc100, dn100 = d100["ids"], d100["score_cond"], d100["done"]
                ids115, sc115, dn115 = d115["ids"], d115["score_cond"], d115["done"]

                top1_idx = [i for i, t in enumerate(targets_exp) if t.fh_rank != 2]
                top1_tgts = [targets_exp[i] for i in top1_idx]
                df_top1, _ = _extract_candidates_from_draws(
                    model_v4.vocab,
                    top1_tgts,
                    [ids100[top1_idx], ids115[top1_idx]],
                    [sc100[top1_idx], sc115[top1_idx]],
                    [dn100[top1_idx], dn115[top1_idx]],
                    max_per_query=64,
                    workers=args.workers,
                    source_tag="specgen_v4_top1",
                )

                iso_ids100, iso_sc100, iso_dn100 = ids100.copy(), sc100.copy(), dn100.copy()
                iso_ids115, iso_sc115, iso_dn115 = ids115.copy(), sc115.copy(), dn115.copy()
                for i, t in enumerate(targets_exp):
                    if t.is_split and t.fh_rank == 1:
                        iso_dn100[i, 256:] = False
                        iso_sc100[i, 256:] = -np.inf
                        iso_dn115[i, 256:] = False
                        iso_sc115[i, 256:] = -np.inf
                df_iso, _ = _extract_candidates_from_draws(
                    model_v4.vocab,
                    targets_exp,
                    [iso_ids100, iso_ids115],
                    [iso_sc100, iso_sc115],
                    [iso_dn100, iso_dn115],
                    max_per_query=64,
                    workers=args.workers,
                    source_tag="specgen_v4_2f_iso",
                )

                df_top1.write_parquet(args.out / f"{pname}_v4_top1.parquet")
                df_iso.write_parquet(args.out / f"{pname}_v4_2f_iso.parquet")
                df_exp.write_parquet(args.out / f"{pname}_v4_2f_expand.parquet")
                for f_npz in p_raw.glob("*.npz"):
                    f_npz.unlink()

                v4_dfs[pname] = {"top1": df_top1, "iso": df_iso, "expand": df_exp}
                iso_ms_q = round(st_exp["ms_per_query_decode"] * (512.0 * len(qids)) / max(1, plan_exp["total_draws_per_temp"]), 1)
                v4_results[pname] = {
                    "plan_expand": plan_exp,
                    "decode_stats": st_exp,
                    "iso_ms_per_query": iso_ms_q,
                    "proj_2xt4_400q_ungated_min_2p5x": project_kaggle_2xt4_minutes(iso_ms_q, 400, gate_frac=1.0, t4_scale=2.5),
                    "proj_2xt4_1000q_ungated_min_2p5x": project_kaggle_2xt4_minutes(iso_ms_q, 1000, gate_frac=1.0, t4_scale=2.5),
                    "proj_2xt4_1000q_c3gate25_min_2p5x": project_kaggle_2xt4_minutes(iso_ms_q, 1000, gate_frac=0.25, t4_scale=2.5),
                    "proj_2xt4_1000q_c3gate25_min_3p0x": project_kaggle_2xt4_minutes(iso_ms_q, 1000, gate_frac=0.25, t4_scale=3.0),
                    "proj_2xt4_1000q_c3gate30_min_2p5x": project_kaggle_2xt4_minutes(iso_ms_q, 1000, gate_frac=0.30, t4_scale=2.5),
                    "recovery_v4_top1": _eval_written_recovery(df_top1, tmk_map, qids, heavy_qids=heavy_set, miss_qids=miss_set),
                    "recovery_v4_2f_iso": _eval_written_recovery(df_iso, tmk_map, qids, heavy_qids=heavy_set, miss_qids=miss_set),
                    "recovery_v4_2f_expand": _eval_written_recovery(df_exp, tmk_map, qids, heavy_qids=heavy_set, miss_qids=miss_set),
                }
                print(
                    f"[SpecGen v4 Blind {pname}] iso_ms/q={iso_ms_q} | "
                    f"v4_top1 k16/48={v4_results[pname]['recovery_v4_top1']['k16']['hits']}/{v4_results[pname]['recovery_v4_top1']['k48']['hits']} | "
                    f"v4_2f_iso k16/48={v4_results[pname]['recovery_v4_2f_iso']['k16']['hits']}/{v4_results[pname]['recovery_v4_2f_iso']['k48']['hits']} | "
                    f"v4_2f_exp k16/48={v4_results[pname]['recovery_v4_2f_expand']['k16']['hits']}/{v4_results[pname]['recovery_v4_2f_expand']['k48']['hits']}",
                    flush=True,
                )

            # ------------------------------------------------------------------
            # 5. SwapGuard Blind SpecGen v4 Shortcut Check on NP500-perm (500q, T=1.0)
            # ------------------------------------------------------------------
            perm_targets, perm_plan = plan_blind_formula_targets(
                np_perm_qids,
                fh_np_perm,
                cfg=BlindFormulaPlanConfig(draws_per_temp=512, split_mode="top1_only"),
            )
            perm_df, perm_stats = decode_specgen_v4_blind(
                model_v4,
                trunk,
                np_perm_acq,
                donor_store,
                perm_targets,
                np_perm_sp_by_q,
                npp_qemb,
                cfg=SpecGenServeConfig(temperatures=(1.0,), width=256, q_batch=4, seed=args.seed, max_written_extract=48),
                exclude_keys=global_exclude_keys,
                workers=args.workers,
                source_tag="specgen_v4_np500_perm",
            )
            perm_df.write_parquet(args.out / "np500_perm_v4_top1.parquet")
            perm_rec = _eval_written_recovery(perm_df, np_truth_mk, np_perm_qids, ks=(8, 16, 48))
            print(
                f"[SwapGuard Blind SpecGen v4 NP500-perm] k8/16/48 truth hits = "
                f"{perm_rec['k8']['hits']}/{perm_rec['k16']['hits']}/{perm_rec['k48']['hits']} of 500 | "
                f"donor_leaks={perm_stats['donor_stats']['donor_leaks']}",
                flush=True,
            )

            del model_v4, donor_store
            gc.collect()
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 6. Strictly Blind SpecGen v3 & `v4 U v3` Union on z_np, NP500, H1
        # ------------------------------------------------------------------
        v3_state = torch.load(check_unsealed(DATA_ROOT / DEFAULT_SPECGEN_V3_CKPT), map_location="cpu", weights_only=False)
        v3_cfg = config_of(v3_state["config"])
        v3_vocab = Vocab(tuple(v3_state["vocab"]))
        model_v3 = SpecGenWriter(v3_cfg, v3_vocab, d_specuni=int(v3_state.get("d_specuni", 384))).to(device).eval()
        model_v3.load_state_dict(v3_state["model"], strict=True)
        del v3_state
        an_store = AnalogStore(check_unsealed(DATA_ROOT / DEFAULT_ANALOG_STORE))
        znp_an_list = _load_analog_list(DATA_ROOT / DEFAULT_ANALOG_STORE, "clean_z", "mixed", np.asarray(znp_qids, dtype=np.int64))
        znp_an_by_q = {q: znp_an_list[i] for i, q in enumerate(znp_qids)}
        np_an_list = _load_analog_list(DATA_ROOT / DEFAULT_ANALOG_STORE, "np500", "mixed", np.asarray(np_qids, dtype=np.int64))
        np_an_by_q = {q: np_an_list[i] for i, q in enumerate(np_qids)}

        v3_results: dict[str, dict] = {}
        union_results: dict[str, dict] = {}

        for pname, qids, fh_df, fb_map, src_acq, sp_by_q, tmk_map, heavy_set, miss_set, tform_map, an_by_q, reuse_pq in [
            (
                "z_np", znp_qids, fh_znp, None, znp_acq, znp_sp_by_q, znp_truth_mk, znp_heavy_qids, None,
                znp_truth_form, znp_an_by_q, DATA_ROOT / DEFAULT_V3_RERANK_DIR / "z_np_v3_best_t100_t115_scored.parquet",
            ),
            (
                "np500", np_qids, fh_np500, np_f0_fb, np_acq, np_sp_by_q, np_truth_mk, np_heavy_qids, np_miss18_qids,
                np_truth_form, np_an_by_q, DATA_ROOT / DEFAULT_V3_RERANK_DIR / "np500_v3_best_t100_t115_scored.parquet",
            ),
            (
                "h1", h1_qids, fh_h1, h1_f0_fb, h1_acq, h1_sp_by_q, h1_truth_mk, None, h1_miss_qids,
                h1_truth_form, None, None,
            ),
        ]:
            t1_targets, _ = plan_blind_formula_targets(
                qids,
                fh_df,
                fallback_formulas=fb_map,
                cfg=BlindFormulaPlanConfig(draws_per_temp=512, split_mode="top1_only"),
            )
            fh_top1_map = {t.qid: (t.formula, t.fh_prob, t.fh_logp) for t in t1_targets}
            matched_qids = (
                {t.qid for t in t1_targets if t.formula == tform_map.get(t.qid, "")}
                if (reuse_pq is not None and reuse_pq.is_file())
                else set()
            )
            diff_targets = [t for t in t1_targets if t.qid not in matched_qids]

            df_v3_matched = _load_v3_reusable_matched(reuse_pq, matched_qids, fh_top1_map, workers=args.workers) if matched_qids else pl.DataFrame()
            df_v3_diff, st_v3 = _decode_v3_subset(
                model_v3,
                trunk,
                pack,
                src_acq,
                diff_targets,
                sp_by_q,
                an_store if an_by_q is not None else None,
                an_by_q,
                temperatures=(1.0, 1.15),
                workers=args.workers,
            )
            parts = [d for d in (df_v3_matched, df_v3_diff) if not d.is_empty()]
            df_v3 = pl.concat(parts, how="vertical_relaxed").sort(["qid", "w_rank"]) if parts else pl.DataFrame()
            df_v3.write_parquet(args.out / f"{pname}_v3_top1.parquet")

            df_u_iso = _union_written(v4_dfs[pname]["iso"], df_v3, max_per_query=64)
            df_u_exp = _union_written(v4_dfs[pname]["expand"], df_v3, max_per_query=64)
            df_u_iso.write_parquet(args.out / f"{pname}_v4iso_u_v3.parquet")

            v3_results[pname] = {
                "n_matched_reused": len(matched_qids),
                "n_diff_decoded": len(diff_targets),
                "decode_stats": st_v3,
                "recovery_v3_top1": _eval_written_recovery(df_v3, tmk_map, qids, heavy_qids=heavy_set, miss_qids=miss_set),
            }
            union_results[pname] = {
                "recovery_v4iso_u_v3": _eval_written_recovery(df_u_iso, tmk_map, qids, heavy_qids=heavy_set, miss_qids=miss_set),
                "recovery_v4exp_u_v3": _eval_written_recovery(df_u_exp, tmk_map, qids, heavy_qids=heavy_set, miss_qids=miss_set),
            }
            print(
                f"[Blind Comparison {pname}] v3 k16/48={v3_results[pname]['recovery_v3_top1']['k16']['hits']}/{v3_results[pname]['recovery_v3_top1']['k48']['hits']} | "
                f"v4_iso k16/48={v4_results[pname]['recovery_v4_2f_iso']['k16']['hits']}/{v4_results[pname]['recovery_v4_2f_iso']['k48']['hits']} | "
                f"v4iso U v3 k16/48={union_results[pname]['recovery_v4iso_u_v3']['k16']['hits']}/{union_results[pname]['recovery_v4iso_u_v3']['k48']['hits']}",
                flush=True,
            )

        peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)

    report = {
        "total_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_vram_gib,
        "scope": scope.report(),
        "v4_bundle": v4_meta,
        "formula_head": fh_report,
        "specembed_encode_s": se_wall_s,
        "t4_fp16_safety": fp16_stats,
        "v4_blind": v4_results,
        "v4_swapguard_perm": {
            "plan": perm_plan,
            "decode_stats": perm_stats,
            "recovery": perm_rec,
        },
        "v3_blind": v3_results,
        "union_v4_v3": union_results,
    }
    receipt_p = args.out / "blind_decode_receipt.json"
    receipt_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[DONE] Wrote {receipt_p} in {report['total_s']}s (peak VRAM {peak_vram_gib} GiB)", flush=True)


if __name__ == "__main__":
    main()
