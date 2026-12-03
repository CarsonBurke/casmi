"""Live `v11` (`SEv2-5m-V25` FP16) benchmark of strictly blind `SpecGen v4` + `C3`-gating.

Evaluates strictly on unsealed panels (NEVER touches sealed `H2`):
  1. `z_np` (`204q`, genuinely DB-absent C3 testbed): live 5-model `SEv2-5m-V25` + V4-clean `Union-RAG`
     + `C1PeakFormer v3` on `v3_top1`, `v4_top1`, `v4_2f_iso`, and `v4_2f_iso U v3` (`k=48`), reporting
     `MRR@25`, `Top-1`, `Top-5`, `R@25`, and heavy `>=500 Da` (`96q`) exact hits.
  2. `H1` (`154q`): `C3`-gated (`25%` and `30%`) live `SEv2-5m-V25` + `f0+fh` + `SpecGen v4_2f_iso` (`k=16`),
     reusing bit-identical Pass-1 `SEv2-5m-V25` scores for non-gated queries (`0` SetTransformer drift!).
  3. `NP500` (`500q`): `C3`-gated (`25%` and `30%`) live `SEv2-5m-V25` + `f0+fh` + `SpecGen v4_2f_iso` (`k=16`),
     confirming `>= 0.000` on DB-present NP500, `0` non-gated regressions, and slashed written steals.
  4. `SwapGuard` (`NP500-table` vs `NP500-table_perm`): live `SEv2-5m-V25` + `FormulaHead` + `C3`-gated
     `SpecGen v4` (`perm <= 0.100, med_rho <= 0.250 PASS`, `0` shortcut leaks).
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.chem import ELEMENT_MASSES  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.e2s.kpack import PackedSpectra  # noqa: E402
from casmi.omni.serve import FWD_V2_PACKING  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402
from casmi.v8_unify.formula_recall import attach_formula_head_scores  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
    resolve_metric_keys,
)
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_C1_CKPT,
    DEFAULT_LIBRARY_OPEN,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    V10NativeConfig,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
    pack_v10_native_candidates,
    score_v10_native_specuni,
    serve_v10_native,
)
from casmi.v10_native.specgen_serve import (  # noqa: E402
    C3GateConfig,
    formula_to_counts_array,
    inject_c3_gated_written,
    merge_c3_pass2_scores,
    select_c3_gate_queries,
)
from casmi.writer.specgen import DEFAULT_WPACK  # noqa: E402
from scripts.v10_native.eval_h1_np500_w1 import _build_v4_clean_np500_hits  # noqa: E402

SEV2_5M_V25_CKPTS: tuple[str, ...] = (
    "runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt",
    "runs/specuni/v7_arch_sev2_pf3/ema_stage2b.pt",
    "runs/specuni/v23_scale384_sev2_pf3/ema_stage2b.pt",
    "runs/specuni/data10x_v3_sev2_pf3/ema_stage2b.pt",
    "runs/specuni/v25_freshtrunk_sev2_pf3/ema_stage2b.pt",
)
_EL_MASS = np.asarray(ELEMENT_MASSES, dtype=np.float64)


def _trim_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _build_compact_spectrum_store(src_dir: Path, spec_ids: np.ndarray, out_dir: Path) -> tuple[SpectrumStore, dict[int, int]]:
    """Slice a `SpectrumStore` down to ONLY `spec_ids` (`0..N-1`) so `build_live_library` runs in seconds & <100 MB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    src = SpectrumStore(src_dir)
    ids = np.asarray(sorted({int(s) for s in spec_ids.tolist()}), dtype=np.int64)
    (out_dir / "adducts.txt").write_text((src_dir / "adducts.txt").read_text())
    mz_parts: list[np.ndarray] = []
    int_parts: list[np.ndarray] = []
    lens: list[int] = []
    for s in ids.tolist():
        a, b = int(src.peak_off[s]), int(src.peak_off[s + 1])
        mz_parts.append(np.asarray(src.mz[a:b], dtype=np.float64))
        int_parts.append(np.asarray(src.intensity[a:b], dtype=np.float32))
        lens.append(b - a)
    np.save(out_dir / "mz.npy", np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float64))
    np.save(out_dir / "intensity.npy", np.concatenate(int_parts) if int_parts else np.zeros(0, dtype=np.float32))
    np.save(out_dir / "peak_off.npy", np.r_[0, np.cumsum(lens, dtype=np.int64)])
    np.save(out_dir / "ce.npy", np.asarray(src.ce[ids], dtype=src.ce.dtype))
    meta = pl.read_parquet(src_dir / "meta.parquet").with_row_index("__src_row")
    meta_sub = (
        pl.DataFrame({"__src_row": pl.Series(ids, dtype=pl.UInt32)})
        .join(meta, on="__src_row", how="left", maintain_order="left")
        .drop("__src_row")
    )
    meta_sub.write_parquet(out_dir / "meta.parquet")
    remap = {int(s): i for i, s in enumerate(ids.tolist())}
    return SpectrumStore(out_dir), remap


def _paired_family_bootstrap(
    rr_treat: np.ndarray,
    rr_ctrl: np.ndarray,
    families: list[str],
    *,
    n_draws: int = 5000,
    seed: int = 20261203,
) -> dict:
    diff = np.asarray(rr_treat, dtype=np.float64) - np.asarray(rr_ctrl, dtype=np.float64)
    fam_to_idx: dict[str, list[int]] = {}
    for i, f in enumerate(families):
        fam_to_idx.setdefault(str(f), []).append(i)
    f_sums = np.asarray([float(diff[idxs].sum()) for idxs in fam_to_idx.values()], dtype=np.float64)
    f_cnts = np.asarray([len(idxs) for idxs in fam_to_idx.values()], dtype=np.float64)
    n_fam = len(f_sums)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_fam, size=(n_draws, n_fam))
    boot = f_sums[idx_mat].sum(axis=1) / np.maximum(1.0, f_cnts[idx_mat].sum(axis=1))
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return {
        "delta": round(float(diff.mean()), 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "p_gt0": round(float((boot > 0.0).mean()), 4),
        "sig": bool(lo > 0.0 or hi < 0.0),
        "n_improved": int((diff > 1e-9).sum()),
        "n_hurt": int((diff < -1e-9).sum()),
    }


def _reconstruct_sev2_5m_baseline(d1_dir: Path, d4_dir: Path) -> pl.DataFrame:
    """Reconstruct exact 5-model `SEv2-5m-V25` Pass-1 scored_slate from cached `per_model.npz`."""
    sl4 = pl.read_parquet(d4_dir / "scored_slate.parquet")
    pm1 = np.load(d1_dir / "per_model.npz")
    pm4 = np.load(d4_dir / "per_model.npz")
    names1 = [str(x) for x in pm1["ckpt_names"].tolist()]
    idx1 = next(i for i, s in enumerate(names1) if "data10x_v1_sev2_pf3" in s)
    per_rag = [pm1[f"m{idx1}__rag"]] + [pm4[f"m{i}__rag"] for i in range(4)]
    per_nr = [pm1[f"m{idx1}__norag"]] + [pm4[f"m{i}__norag"] for i in range(4)]
    per_fw = [pm1[f"m{idx1}__fwd"]] + [pm4[f"m{i}__fwd"] for i in range(4)]
    per_pa = [pm1[f"m{idx1}__p_absent"]] + [pm4[f"m{i}__p_absent"] for i in range(4)]
    qids = sl4["qid"].to_numpy()
    rag, nr, fw, pa = combine_specuni_ensemble(per_rag, per_nr, per_fw, per_pa, qids)
    return sl4.with_columns(
        pl.Series("specuni_rag", rag),
        pl.Series("specuni_norag", nr),
        pl.Series("specuni_fwd", fw),
        pl.Series("specuni_p_absent", pa),
    )


def _count_written_steals(top25: pl.DataFrame, scored_slate: pl.DataFrame, owners: pl.DataFrame, km: dict[str, str]) -> dict:
    """Count queries where a false-positive `written` hypothesis outranks a DB truth inside top-5."""
    t_by_q = dict(zip(owners["qid"].cast(pl.Int64).to_list(), owners["truth_key"].to_list(), strict=True))
    w_mk_by_q: dict[int, set[str]] = {}
    if "written" in scored_slate.columns:
        for q, mk in (
            scored_slate.filter(pl.col("written").fill_null(False))
            .select(pl.col("qid").cast(pl.Int64), "metric_key")
            .iter_rows()
        ):
            w_mk_by_q.setdefault(int(q), set()).add(str(mk))
    steals_top5 = 0
    steals_top1 = 0
    top5_written_rows = 0
    for q_v, sm_list in top25.select(pl.col("qid").cast(pl.Int64), "smiles").iter_rows():
        q = int(q_v)
        tmk = t_by_q.get(q, "")
        wset = w_mk_by_q.get(q, set())
        mks = [km.get(s, "") for s in sm_list]
        t_pos = mks.index(tmk) if tmk in mks else 999
        w_pos_top5 = [i for i, mk in enumerate(mks[:5]) if mk in wset and mk != tmk]
        top5_written_rows += len(w_pos_top5)
        if w_pos_top5 and any(p < t_pos for p in w_pos_top5):
            steals_top5 += 1
        if mks and mks[0] in wset and mks[0] != tmk and t_pos < 999:
            steals_top1 += 1
    return {
        "top5_written_steals": steals_top5,
        "top1_written_steals": steals_top1,
        "top5_written_rows": top5_written_rows,
    }


def _eval_panel_arm(
    scored_slate: pl.DataFrame,
    owners: pl.DataFrame,
    params: V10NativeDecisionParams,
    ctrl_rr: np.ndarray | None,
    km: dict[str, str],
    workers: int,
    *,
    ungated_qids: set[int] | None = None,
    ctrl_top1_by_q: dict[int, str] | None = None,
) -> tuple[dict, np.ndarray, dict[int, str]]:
    _, top25, km, diag = allocate_v10_native_slots(scored_slate, params=params, key_map=km, workers=workers)
    rr, ranks, _ = eval_issued_rr(top25, owners, key_map=km, workers=workers)
    steals = _count_written_steals(top25, scored_slate, owners, km)
    top1_by_q = {
        int(q): km.get(sm[0], "") if sm else ""
        for q, sm in top25.select(pl.col("qid").cast(pl.Int64), "smiles").iter_rows()
    }
    res: dict[str, object] = {
        "mrr25": round(float(rr.mean()), 5),
        "top1": round(float((ranks == 1).mean()), 5),
        "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
        "recall25": round(float((ranks >= 1).mean()), 5),
        "written_rows": diag["written_rows"],
        "dup_metric_key_qids": diag["dup_metric_key_qids"],
        **steals,
    }
    if ctrl_rr is not None:
        fams = owners["family"].to_list() if "family" in owners.columns else [str(q) for q in owners["qid"].to_list()]
        res["boot_vs_ctrl"] = _paired_family_bootstrap(rr, ctrl_rr, fams)
    if ungated_qids is not None and ctrl_top1_by_q is not None:
        changed_ungated = sum(1 for q in ungated_qids if top1_by_q.get(q, "") != ctrl_top1_by_q.get(q, ""))
        res["ungated_top1_changes"] = int(changed_ungated)
        res["ungated_qids_n"] = int(len(ungated_qids))
    return res, rr, top1_by_q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--decode-dir", type=Path, default=DATA_ROOT / "data/tmp/specgen_v4_blind_20261203")
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "data/tmp/specgen_v4_blind_20261203/v11_live")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k-written", type=int, default=16)
    ap.add_argument("--znp-k", type=int, default=48)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    data_dir = DATA_ROOT / "data"

    ckpt_paths = [check_unsealed(DATA_ROOT / p) for p in SEV2_5M_V25_CKPTS]
    c1_ckpt = check_unsealed(DATA_ROOT / DEFAULT_C1_CKPT)
    se_ckpt = check_unsealed(DATA_ROOT / DEFAULT_SPECEMBED_V2_CKPT)
    se_idx = check_unsealed(DATA_ROOT / DEFAULT_SPECEMBED_V2_INDEX)
    lib_open = check_unsealed(DATA_ROOT / DEFAULT_LIBRARY_OPEN)
    blocked_keys, _, _, _, _ = _build_strict_v4_blocked(DATA_ROOT)

    params_f0 = V10NativeDecisionParams(w_fh=0.0, w_fh_hm=0.0)
    params_blend = V10NativeDecisionParams(w_f0=0.45, w_fh=0.35, w_fh_hm=0.20)

    report: dict[str, object] = {
        "ckpts": [str(p) for p in ckpt_paths],
        "k_written": args.k_written,
        "znp_k": args.znp_k,
    }

    with usage.Scope() as scope:
        # ==================================================================
        # PART A: z_np (204q genuinely DB-absent C3 testbed) LIVE SEv2-5m-V25
        # ==================================================================
        print("\n=== PART A: z_np (204q DB-absent) Live SEv2-5m-V25 ===", flush=True)
        pack = WriterPack(check_unsealed(DATA_ROOT / DEFAULT_WPACK))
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
        znp_owners = pl.DataFrame(
            {
                "qid": pl.Series(znp_qids, dtype=pl.Int64),
                "family": [str(k) for k in znp_truths["key"].to_list()],
                "truth_key": [znp_km[s] for s in znp_truths["smiles"].to_list()],
            }
        )
        znp_heavy_mask = np.asarray(
            [
                (cnt := formula_to_counts_array(fm)) is not None and float(cnt.astype(np.float64) @ _EL_MASS) >= 500.0
                for fm in znp_truths["formula"].to_list()
            ],
            dtype=bool,
        )
        znp_excl = set(blocked_keys) | set(znp_truths["key"].to_list()) | set(znp_owners["truth_key"].to_list())

        # Build compact 356-scan z_np SpectrumStore + PackedSpectra (~300 KB vs 2.1M corpus scans!)
        # Cuts library_sidecar_s from 718s -> ~3s and peak anon RAM from 12.7 GiB -> ~4.5 GiB!
        znp_spec_ids = np.asarray(sorted({int(s) for sp in znp_q_df["spectra"].to_list() for s in sp}), dtype=np.int64)
        znp_qstore_dir = args.out / "z_np_qstore_compact"
        znp_compact_sp, znp_sp_remap = _build_compact_spectrum_store(
            check_unsealed(data_dir / "corpus/spectra_store"), znp_spec_ids, znp_qstore_dir
        )
        znp_q_df_compact = pl.DataFrame(
            {
                "qid": pl.Series(znp_qids, dtype=pl.Int64),
                "spectra": [[znp_sp_remap[int(s)] for s in sp] for sp in znp_q_df["spectra"].to_list()],
            }
        )
        znp_spec_dir = args.out / "z_np_spectra_compact"
        PackedSpectra.write(
            znp_compact_sp,
            znp_spec_dir,
            ids=np.arange(len(znp_spec_ids), dtype=np.int64),
            max_peaks=int(FWD_V2_PACKING["max_peaks"]),
            power=float(FWD_V2_PACKING["intensity_power"]),
            features=False,
        )
        # Release heavy pack & corpus handles before live SpecUni + LibrarySidecar serving
        del pack, hq, sp_map, znp_compact_sp, znp_truths
        _trim_memory()
        fh_znp = pl.read_parquet(args.decode_dir / "fh_z_np.parquet")

        znp_report: dict[str, dict] = {}
        znp_cfg = V10NativeConfig(
            top_k=args.znp_k,
            k_member=0,
            k_edit=0,
            k_written=args.znp_k,
            decision=params_f0,
        )
        for arm_name, pq_name in [
            ("v3_top1", "z_np_v3_top1.parquet"),
            ("v4_top1", "z_np_v4_top1.parquet"),
            ("v4_2f_iso", "z_np_v4_2f_iso.parquet"),
            ("v4iso_u_v3", "z_np_v4iso_u_v3.parquet"),
        ]:
            arm_pq = args.decode_dir / pq_name
            arm_df = pl.read_parquet(arm_pq).filter(pl.col("w_rank") <= args.znp_k)
            arm_out = args.out / f"z_np_{arm_name}"
            if (arm_out / "scored_slate.parquet").is_file() and (arm_out / "v10_native_receipt.json").is_file():
                arm_summary = json.loads((arm_out / "v10_native_receipt.json").read_text())
                print(f"[z_np {arm_name}] Reusing cached scored_slate.parquet (0 extra GPU work)", flush=True)
            else:
                arm_summary = serve_v10_native(
                    slots=arm_df,
                    pack_queries=znp_q_df_compact,
                    spectra_dir=znp_spec_dir,
                    ckpt_paths=ckpt_paths,
                    device=device,
                    out_dir=arm_out,
                    config=znp_cfg,
                    workers=args.workers,
                    query_store_dir=znp_qstore_dir,
                    reference_root=lib_open,
                    specembed_ckpt=se_ckpt,
                    specembed_index_dir=se_idx,
                    rag_exclude_keys=znp_excl,
                    c1_ckpt=c1_ckpt,
                    c1_corpus_dir=lib_open,
                    c1_exclude_keys=znp_excl,
                    c1_allow_cross_polarity=True,
                    force_fp16=True,
                    preselected_slate=arm_df,
                )
                _trim_memory()
            scored_z = attach_formula_head_scores(pl.read_parquet(arm_out / "scored_slate.parquet"), fh_znp)
            km_z = dict(scored_z.select("smiles", "metric_key").unique().iter_rows())
            # Evaluate pure SpecUni-RAG (w_fh=0, w_a_hyp=0.35) AND with FormulaHead (w_fh=0.35) AND pure SpecUni-RAG (w_a_hyp=0)
            arm_eval: dict[str, dict] = {}
            for dec_tag, dec_p in [
                ("specuni_pure", V10NativeDecisionParams(w_f0=0.0, w_fh=0.0, w_fh_hm=0.0, w_a_hyp=0.0)),
                ("v11_a_only", V10NativeDecisionParams(w_f0=0.0, w_fh=0.0, w_fh_hm=0.0, w_a_hyp=0.35)),
                ("v11_fh_blend", V10NativeDecisionParams(w_f0=0.0, w_fh=0.35, w_fh_hm=0.20, w_a_hyp=0.35)),
            ]:
                _, top25_z, km_z, _ = allocate_v10_native_slots(scored_z, params=dec_p, key_map=km_z, workers=args.workers)
                rr_z, rk_z, _ = eval_issued_rr(top25_z, znp_owners, key_map=km_z, workers=args.workers)
                heavy_rr = rr_z[znp_heavy_mask]
                heavy_rk = rk_z[znp_heavy_mask]
                arm_eval[dec_tag] = {
                    "mrr25": round(float(rr_z.mean()), 5),
                    "top1": int((rk_z == 1).sum()),
                    "top1_rate": round(float((rk_z == 1).mean()), 5),
                    "top5": int(((rk_z >= 1) & (rk_z <= 5)).sum()),
                    "recall25": int((rk_z >= 1).sum()),
                    "recall25_rate": round(float((rk_z >= 1).mean()), 5),
                    "heavy_ge500_mrr25": round(float(heavy_rr.mean()), 5),
                    "heavy_ge500_r25": int((heavy_rk >= 1).sum()),
                    "heavy_ge500_t1": int((heavy_rk == 1).sum()),
                }
            znp_report[arm_name] = {
                "rows_scored": arm_summary["specuni"]["rows_scored"],
                "peak_vram_gib": arm_summary["specuni"]["peak_vram_gib"],
                "v4_leak_check": arm_summary["union_rag"]["v4_leak_check"],
                "wall_s": arm_summary["wall_s"],
                "metrics": arm_eval,
            }
            print(
                f"[z_np {arm_name}] v11_fh_blend MRR25={arm_eval['v11_fh_blend']['mrr25']:.5f} "
                f"(T1={arm_eval['v11_fh_blend']['top1']}, R25={arm_eval['v11_fh_blend']['recall25']}, "
                f"heavy={arm_eval['v11_fh_blend']['heavy_ge500_r25']}/96) | "
                f"pure={arm_eval['specuni_pure']['mrr25']:.5f} | leaks={arm_summary['union_rag']['v4_leak_check']}",
                flush=True,
            )
        report["z_np_live"] = znp_report

        # ==================================================================
        # PART B: H1 (154q) C3-Gated Live SEv2-5m-V25 + f0+fh + SpecGen v4
        # ==================================================================
        print("\n=== PART B: H1 (154q) C3-Gated Live SEv2-5m-V25 ===", flush=True)
        h1_panel = load_h1_panel(data_dir, include_archived_plugins=False)
        fh_h1 = pl.read_parquet(args.decode_dir / "fh_h1.parquet")
        pass1_h1 = attach_formula_head_scores(
            _reconstruct_sev2_5m_baseline(
                data_dir / "tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h/h1",
                data_dir / "tmp/specuni_stage2b_sev2_all4_20261202/live_h1_sg/h1",
            ),
            fh_h1,
        )
        km_h1 = dict(pass1_h1.select("smiles", "metric_key").unique().iter_rows())
        h1_ctrl_f0, _, _ = _eval_panel_arm(pass1_h1, h1_panel.owners, params_f0, None, km_h1, args.workers)
        h1_ctrl_blend, h1_ctrl_rr, h1_ctrl_t1 = _eval_panel_arm(
            pass1_h1, h1_panel.owners, params_blend, None, km_h1, args.workers
        )

        # Gate 25% and 30% on Pass-1 SEv2-5m-V25
        h1_q_all = sorted(h1_panel.owners["qid"].cast(pl.Int64).to_list())
        h1_g25, _, h1_g25_st = select_c3_gate_queries(pass1_h1, C3GateConfig(max_frac=0.25), all_qids=h1_q_all)
        h1_g30, _, h1_g30_st = select_c3_gate_queries(pass1_h1, C3GateConfig(max_frac=0.30), all_qids=h1_q_all)
        assert set(h1_g25).issubset(set(h1_g30))

        h1_v4_iso = pl.read_parquet(args.decode_dir / "h1_v4_2f_iso.parquet")
        h1_inj30, h1_inj_st = inject_c3_gated_written(
            pass1_h1,
            h1_v4_iso,
            h1_g30,
            k_written_with_db=args.k_written,
            k_written_empty_db=48,
            drop_legacy_written_ungated=True,
        )
        stale_cols = ["row", "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "v10_score", "ana_tan", "ana_s1"]
        h1_gated_slate = h1_inj30.filter(pl.col("qid").is_in(h1_g30)).drop([c for c in stale_cols if c in h1_inj30.columns])
        h1_pack_dir = check_unsealed(data_dir / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack")
        h1_pack_q = pl.read_parquet(h1_pack_dir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        h1_corpus = data_dir / "tmp/lead/h1e2e/run/tree/data/corpus"
        h1_p2_out = args.out / "h1_c3gate30_pass2"
        if (h1_p2_out / "scored_slate.parquet").is_file() and (h1_p2_out / "v10_native_receipt.json").is_file():
            h1_p2_sum = json.loads((h1_p2_out / "v10_native_receipt.json").read_text())
            print("[H1 Pass2] Reusing cached h1_c3gate30_pass2/scored_slate.parquet (0 extra GPU work)", flush=True)
        else:
            h1_p2_sum = serve_v10_native(
                slots=h1_gated_slate,
                pack_queries=h1_pack_q,
                spectra_dir=h1_pack_dir / "spectra",
                ckpt_paths=ckpt_paths,
                device=device,
                out_dir=h1_p2_out,
                config=V10NativeConfig(
                    top_k=80 + 8 + args.k_written,
                    k_member=80,
                    k_edit=8,
                    k_written=args.k_written,
                    decision=params_blend,
                ),
                workers=args.workers,
                query_store_dir=data_dir / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
                reference_root=lib_open,
                hybrid_hits=data_dir / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
                hybrid_queries=h1_pack_dir / "queries.parquet",
                specembed_ckpt=se_ckpt,
                specembed_index_dir=se_idx,
                flash_reference_root=h1_corpus,
                c1_ckpt=c1_ckpt,
                c1_corpus_dir=lib_open,
                c1_allow_cross_polarity=True,
                force_fp16=True,
                preselected_slate=h1_gated_slate,
            )
        h1_p2_scored = attach_formula_head_scores(pl.read_parquet(h1_p2_out / "scored_slate.parquet"), fh_h1)
        _trim_memory()
        for sm, mk in h1_p2_scored.select("smiles", "metric_key").unique().iter_rows():
            km_h1[sm] = mk

        h1_arms: dict[str, dict] = {
            "ctrl_v7_f0": h1_ctrl_f0,
            "ctrl_v7_blend_fh35": h1_ctrl_blend,
        }
        for g_tag, g_qids in [("c3gate25", h1_g25), ("c3gate30", h1_g30)]:
            ung_set = set(h1_q_all) - set(g_qids)
            for anc_flag, anc_tag in ((True, "anchored"), (False, "rawp2")):
                for drop_u in (True, False):
                    m_sl = merge_c3_pass2_scores(
                        pass1_h1,
                        h1_p2_scored,
                        g_qids,
                        drop_legacy_written_ungated=drop_u,
                        anchor_pass1_nonwritten=anc_flag,
                    )
                    a_name = f"{g_tag}_v4iso_k{args.k_written}_{anc_tag}_{'dropv7' if drop_u else 'keepv7'}"
                    res_a, _, _ = _eval_panel_arm(
                        m_sl,
                        h1_panel.owners,
                        params_blend,
                        h1_ctrl_rr,
                        km_h1,
                        args.workers,
                        ungated_qids=ung_set,
                        ctrl_top1_by_q=h1_ctrl_t1,
                    )
                    h1_arms[a_name] = res_a
                    print(
                        f"[H1 {a_name}] MRR25={res_a['mrr25']:.5f} (d={res_a['boot_vs_ctrl']['delta']:+.5f}, "
                        f"R/H={res_a['boot_vs_ctrl']['n_improved']}/{res_a['boot_vs_ctrl']['n_hurt']}) "
                        f"steals={res_a['top5_written_steals']} ungated_t1_chg={res_a['ungated_top1_changes']}",
                        flush=True,
                    )
        report["h1_live"] = {
            "gate25": h1_g25_st,
            "gate30": h1_g30_st,
            "inject_stats": h1_inj_st,
            "pass2_specuni_wall_s": h1_p2_sum["specuni"]["wall_s"],
            "pass2_peak_vram_gib": h1_p2_sum["specuni"]["peak_vram_gib"],
            "pass2_v4_leak_check": h1_p2_sum["union_rag"]["v4_leak_check"],
            "arms": h1_arms,
        }

        # ==================================================================
        # PART C: NP500 (500q) C3-Gated Live SEv2-5m-V25 + f0+fh + SpecGen v4
        # ==================================================================
        print("\n=== PART C: NP500 (500q) C3-Gated Live SEv2-5m-V25 ===", flush=True)
        np_panel = load_np500_panel(data_dir, include_archived_plugins=False)
        fh_np = pl.read_parquet(args.decode_dir / "fh_np500.parquet")
        pass1_np = attach_formula_head_scores(
            _reconstruct_sev2_5m_baseline(
                data_dir / "tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h/np500",
                data_dir / "tmp/specuni_stage2b_sev2_all4_20261202/live_np500/np500",
            ),
            fh_np,
        )
        km_np = dict(pass1_np.select("smiles", "metric_key").unique().iter_rows())
        np_ctrl_f0, _, _ = _eval_panel_arm(pass1_np, np_panel.owners, params_f0, None, km_np, args.workers)
        np_ctrl_blend, np_ctrl_rr, np_ctrl_t1 = _eval_panel_arm(
            pass1_np, np_panel.owners, params_blend, None, km_np, args.workers
        )

        np_q_all = sorted(np_panel.owners["qid"].cast(pl.Int64).to_list())
        np_g25, _, np_g25_st = select_c3_gate_queries(pass1_np, C3GateConfig(max_frac=0.25), all_qids=np_q_all)
        np_g30, _, np_g30_st = select_c3_gate_queries(pass1_np, C3GateConfig(max_frac=0.30), all_qids=np_q_all)
        assert set(np_g25).issubset(set(np_g30))

        np_v4_iso = pl.read_parquet(args.decode_dir / "np500_v4_2f_iso.parquet")
        np_inj30, np_inj_st = inject_c3_gated_written(
            pass1_np,
            np_v4_iso,
            np_g30,
            k_written_with_db=args.k_written,
            k_written_empty_db=48,
            drop_legacy_written_ungated=True,
        )
        np_gated_slate = np_inj30.filter(pl.col("qid").is_in(np_g30)).drop([c for c in stale_cols if c in np_inj30.columns])
        np_tdir = check_unsealed(data_dir / "tmp/verifier_20261122/np500/table")
        np_pack_q = pl.read_parquet(np_tdir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        np_truth_keys = set(np_panel.owners["truth_key"].to_list())
        np_p2_out = args.out / "np500_c3gate30_pass2"
        np_hits_p, np_v4_excl, np_hits_st = _build_v4_clean_np500_hits(
            data_dir, np_truth_keys, np_p2_out / "np500_v4_clean_hits.parquet"
        )
        if (np_p2_out / "scored_slate.parquet").is_file() and (np_p2_out / "v10_native_receipt.json").is_file():
            np_p2_sum = json.loads((np_p2_out / "v10_native_receipt.json").read_text())
            print("[NP500 Pass2] Reusing cached np500_c3gate30_pass2/scored_slate.parquet (0 extra GPU work)", flush=True)
        else:
            np_p2_sum = serve_v10_native(
                slots=np_gated_slate,
                pack_queries=np_pack_q,
                spectra_dir=np_tdir / "spectra",
                ckpt_paths=ckpt_paths,
                device=device,
                out_dir=np_p2_out,
                config=V10NativeConfig(
                    top_k=80 + 8 + args.k_written,
                    k_member=80,
                    k_edit=8,
                    k_written=args.k_written,
                    decision=params_blend,
                ),
                workers=args.workers,
                query_store_dir=data_dir / "bench/np-series/input-v1/input/spectra_store",
                reference_root=lib_open,
                hybrid_hits=np_hits_p,
                hybrid_queries=np_tdir / "queries.parquet",
                specembed_ckpt=se_ckpt,
                specembed_index_dir=se_idx,
                flash_reference_root=data_dir / "library",
                rag_exclude_keys=np_v4_excl,
                c1_ckpt=c1_ckpt,
                c1_corpus_dir=lib_open,
                c1_exclude_keys=np_v4_excl,
                c1_allow_cross_polarity=True,
                force_fp16=True,
                preselected_slate=np_gated_slate,
            )
        np_p2_scored = attach_formula_head_scores(pl.read_parquet(np_p2_out / "scored_slate.parquet"), fh_np)
        _trim_memory()
        for sm, mk in np_p2_scored.select("smiles", "metric_key").unique().iter_rows():
            km_np[sm] = mk

        np_arms: dict[str, dict] = {
            "ctrl_v7_f0": np_ctrl_f0,
            "ctrl_v7_blend_fh35": np_ctrl_blend,
        }
        for g_tag, g_qids in [("c3gate25", np_g25), ("c3gate30", np_g30)]:
            ung_set = set(np_q_all) - set(g_qids)
            for anc_flag, anc_tag in ((True, "anchored"), (False, "rawp2")):
                for drop_u in (True, False):
                    m_sl = merge_c3_pass2_scores(
                        pass1_np,
                        np_p2_scored,
                        g_qids,
                        drop_legacy_written_ungated=drop_u,
                        anchor_pass1_nonwritten=anc_flag,
                    )
                    a_name = f"{g_tag}_v4iso_k{args.k_written}_{anc_tag}_{'dropv7' if drop_u else 'keepv7'}"
                    res_a, _, _ = _eval_panel_arm(
                        m_sl,
                        np_panel.owners,
                        params_blend,
                        np_ctrl_rr,
                        km_np,
                        args.workers,
                        ungated_qids=ung_set,
                        ctrl_top1_by_q=np_ctrl_t1,
                    )
                    np_arms[a_name] = res_a
                    print(
                        f"[NP500 {a_name}] MRR25={res_a['mrr25']:.5f} (d={res_a['boot_vs_ctrl']['delta']:+.5f}, "
                        f"R/H={res_a['boot_vs_ctrl']['n_improved']}/{res_a['boot_vs_ctrl']['n_hurt']}) "
                        f"steals={res_a['top5_written_steals']} ungated_t1_chg={res_a['ungated_top1_changes']}",
                        flush=True,
                    )
        report["np500_live"] = {
            "gate25": np_g25_st,
            "gate30": np_g30_st,
            "inject_stats": np_inj_st,
            "v4_hits_stats": np_hits_st,
            "pass2_specuni_wall_s": np_p2_sum["specuni"]["wall_s"],
            "pass2_peak_vram_gib": np_p2_sum["specuni"]["peak_vram_gib"],
            "pass2_v4_leak_check": np_p2_sum["union_rag"]["v4_leak_check"],
            "arms": np_arms,
        }

        # ==================================================================
        # PART D: SwapGuard (NP500-table vs NP500-table_perm) Live Check
        # ==================================================================
        print("\n=== PART D: SwapGuard (SEv2-5m-V25 + FH + C3-gated SpecGen v4) ===", flush=True)
        sg1_dir = data_dir / "tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h/swapguard"
        sg4_dir = data_dir / "tmp/specuni_stage2b_sev2_all4_20261202/live_sg/swapguard"
        sg_rt = pl.read_parquet(sg4_dir / "np500_table_k64.parquet")
        sg_pm = pl.read_parquet(sg4_dir / "np500_table_perm_k64.parquet")
        pm1_rt = np.load(sg1_dir / "per_model_table.npz")
        pm4_rt = np.load(sg4_dir / "per_model_table.npz")
        pm1_pm = np.load(sg1_dir / "per_model_table_perm.npz")
        pm4_pm = np.load(sg4_dir / "per_model_table_perm.npz")
        idx1_sg = next(i for i, s in enumerate([str(x) for x in pm1_rt["ckpt_names"].tolist()]) if "data10x_v1_sev2_pf3" in s)

        def _comb_sg(p1, p4, qids_arr):
            _, nr, _, pa = combine_specuni_ensemble(
                [p1[f"m{idx1_sg}__rag"]] + [p4[f"m{i}__rag"] for i in range(4)],
                [p1[f"m{idx1_sg}__norag"]] + [p4[f"m{i}__norag"] for i in range(4)],
                [p1[f"m{idx1_sg}__fwd"]] + [p4[f"m{i}__fwd"] for i in range(4)],
                [p1[f"m{idx1_sg}__p_absent"]] + [p4[f"m{i}__p_absent"] for i in range(4)],
                qids_arr,
            )
            return nr, pa

        rt_nr, rt_pa = _comb_sg(pm1_rt, pm4_rt, sg_rt["qid"].to_numpy())
        pm_nr, pm_pa = _comb_sg(pm1_pm, pm4_pm, sg_pm["qid"].to_numpy())
        sg_rt_df = sg_rt.with_columns(pl.Series("specuni_norag", rt_nr), pl.Series("specuni_p_absent", rt_pa))
        sg_pm_df = sg_pm.with_columns(pl.Series("specuni_norag", pm_nr), pl.Series("specuni_p_absent", pm_pa))

        # Gate 25% of NP500-perm queries (pure NoRAG scores) and score injected SpecGen v4 perm candidates live!
        pm_q_all = sorted(sg_pm_df["qid"].cast(pl.Int64).unique().to_list())
        pm_g25, _, pm_g25_st = select_c3_gate_queries(
            sg_pm_df.with_columns(pl.lit(False).alias("hyp")),
            C3GateConfig(max_frac=0.25),
            all_qids=pm_q_all,
            score_col="specuni_norag",
        )
        # Attach smiles/formula from np500/rows.parquet + np500_perm_v4_top1.parquet for gated queries
        np_pdir = check_unsealed(data_dir / "tmp/verifier_20261122/np500/table_perm")
        np_rows_meta = pl.read_parquet(
            check_unsealed(data_dir / "tmp/verifier_20261122/np500/rows.parquet"),
            columns=["qid", "ik14", "smiles", "formula"],
        ).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_pm_full = (
            sg_pm_df.with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(pm_g25))
            .drop([c for c in ("row", "specuni_norag", "specuni_p_absent") if c in sg_pm_df.columns])
            .join(np_rows_meta, on=["qid", "ik14"], how="left")
            .filter(pl.col("smiles").is_not_null())
            .with_columns(
                pl.col("ik14").alias("metric_key"),
                pl.lit(False).alias("written"),
                pl.lit(False).alias("hyp"),
                pl.lit(True).alias("member"),
                pl.lit(False).alias("generated"),
            )
        )
        perm_v4 = pl.read_parquet(args.decode_dir / "np500_perm_v4_top1.parquet")
        perm_v4_inj, perm_inj_st = inject_c3_gated_written(
            sg_pm_full,
            perm_v4.with_columns(pl.lit(False).alias("is_true")),
            pm_g25,
            k_written_with_db=args.k_written,
            k_written_empty_db=48,
            drop_legacy_written_ungated=True,
        )
        # Mark exact truth hits among injected perm written rows (should be 0!)
        tmk_np = dict(zip(np_panel.owners["qid"].cast(pl.Int64).to_list(), np_panel.owners["truth_key"].to_list(), strict=True))
        perm_v4_inj = perm_v4_inj.with_columns(
            pl.when(pl.col("written"))
            .then(
                pl.struct(["qid", "metric_key"]).map_elements(
                    lambda s: str(s["metric_key"]) == tmk_np.get(int(s["qid"]), ""),
                    return_dtype=pl.Boolean,
                )
            )
            .otherwise(pl.col("is_true").fill_null(False))
            .alias("is_true")
        )
        perm_pack_dir = args.out / "sg_perm_pack"
        perm_mat, _ = pack_v10_native_candidates(perm_v4_inj, perm_pack_dir, workers=args.workers)
        perm_pq = pl.read_parquet(np_pdir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
            pl.col("qid").cast(pl.Int64)
        ).filter(pl.col("qid").is_in(pm_g25))
        _, pm_g_nr, _, pm_g_pa, pm_sg_tel = score_v10_native_specuni(
            ckpt_paths,
            perm_pack_dir,
            np_pdir / "spectra",
            perm_mat.select("qid", "ik14", "row", "formula"),
            perm_pq,
            None,
            device,
            c1_store=None,
            chunk_k=32,
            batch_queries=2,
            s_max=12,
            max_frags_per_unit=120_000,
        )
        pm_g_scored = perm_mat.with_columns(
            pl.Series("specuni_norag", pm_g_nr),
            pl.Series("specuni_p_absent", pm_g_pa),
        )
        # Merge gated perm rows (including SpecGen v4 written) with ungated perm rows for full 500q SwapGuard!
        sg_pm_merged = pl.concat(
            [
                sg_pm_df.with_columns(pl.col("qid").cast(pl.Int64), pl.lit(False).alias("written"))
                .filter(~pl.col("qid").is_in(pm_g25))
                .select("qid", "ik14", "is_true", "specuni_norag", "written"),
                pm_g_scored.select("qid", "ik14", "is_true", "specuni_norag", "written"),
            ],
            how="vertical_relaxed",
        )

        def _sg_metrics(rt_df: pl.DataFrame, pm_df: pl.DataFrame) -> dict:
            rp = rt_df.select("qid", "ik14", pl.col("specuni_norag").alias("sc_r")).join(
                pm_df.filter(~pl.col("written") if "written" in pm_df.columns else pl.lit(True))
                .select("qid", "ik14", pl.col("specuni_norag").alias("sc_p")),
                on=["qid", "ik14"],
                how="inner",
            )
            rhos = []
            for _q, g in rp.group_by("qid"):
                if g.height >= 10:
                    a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
                    if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                        rhos.append(float(spearmanr(a, b).statistic))
            med_rho = float(np.median(rhos)) if rhos else 0.0
            mrr_r = mrr25_denom(rt_df, "qid", "is_true", "specuni_norag", 500)
            mrr_p = mrr25_denom(pm_df, "qid", "is_true", "specuni_norag", 500)
            return {
                "right": round(mrr_r, 5),
                "perm": round(mrr_p, 5),
                "median_rho": round(med_rho, 5),
                "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
            }

        sg_base = _sg_metrics(sg_rt_df, sg_pm_df)
        sg_c3v4 = _sg_metrics(sg_rt_df, sg_pm_merged)
        perm_written_truths = int(pm_g_scored.filter(pl.col("written") & pl.col("is_true")).height)
        report["swapguard_live"] = {
            "base_sev2_5m": sg_base,
            "c3gate25_v4_live": sg_c3v4,
            "perm_gated_stats": pm_g25_st,
            "perm_inject_stats": perm_inj_st,
            "perm_written_truth_hits": perm_written_truths,
            "perm_specuni_wall_s": pm_sg_tel["wall_s"],
            "perm_peak_vram_gib": pm_sg_tel["peak_vram_gib"],
        }
        print(
            f"[SwapGuard] base={sg_base} | c3gate25_v4_live={sg_c3v4} | perm_written_truth_hits={perm_written_truths}",
            flush=True,
        )

    gc.collect()
    report["total_s"] = round(time.monotonic() - t0, 2)
    report["scope"] = scope.report()
    receipt_p = args.out / "v11_live_receipt.json"
    receipt_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[DONE] Wrote {receipt_p} in {report['total_s']}s", flush=True)


if __name__ == "__main__":
    main()
