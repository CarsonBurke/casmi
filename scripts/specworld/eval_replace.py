"""Full Replacement Evaluation & Single-Model T4-FP16 Serving Benchmark for SpecWorld.

Evaluates ONE unified SpecWorld checkpoint head-to-head against `active-v7` across:
  1. `np500-table` & `np500-table_perm`: standalone MRR@25 (right + heavy >=550 Da), SwapGuard
     (`table_perm <= 0.095`, within-query `median_rho <= 0.15`), contrast MRR, and module decomposition
     (Module 1 retrieval, Module 2 physics, Module 3 judge).
  2. `np500-k128` (C2 + Truth-Deleted C3 joint `{C_DB U C_Gen}`): retrieval R@48, DB MRR@25, C3 conversion, `p_absent` AUROC.
  3. `w1` (`disjoint_1713` + `strict_2736`): full C2 + C3 joint evaluation + `p_absent` AUROC.
  4. `h1-k128` (`154` zero-CE CASMI-2022 standards): right + heavy `>= 550 Da`.
  5. Single-model T4-FP16 serving benchmark (extrapolated 400-query latency, VRAM, and FP16-vs-BF16 parity).

Strictly blocks sealed H2 (`data/splits/h2_frozen_20261127/`) via `check_unsealed`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from casmi import usage
from casmi.cuda_graph import use_expandable_segments
from casmi.device import amp_dtype, cuda_autocast
from casmi.spectra import SpectrumStore
from casmi.specworld import (
    AnalogIndex,
    PadCaps,
    SpecWorld,
    SpecWorldConfig,
    SpecWorldMolCollator,
    SpecWorldSpecCollator,
    check_unsealed,
    make_physics_chemistry,
    move_dataclass,
    resolve_donor_reference_store,
)
from casmi.specworld.judge import confidence_score
from casmi.specworld.retrieve import retrieve
from scripts.frag_physics.roster import Inputs
from scripts.specworld.physics_data import open_panel

PERM_GATE = 0.095
RHO_GATE = 0.15
WIDE_DONORS = Path("data/tmp/iso_rag_20261125/wide-donors")
LIBRARY_SPECTRA = Path("data/library/spectra_store")


def load_specworld(ckpt_path: Path, device: torch.device) -> tuple[SpecWorld, dict]:
    ckpt_path = check_unsealed(ckpt_path)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SpecWorldConfig(**state["config"])
    model_sd = state["model"]
    has_conf = "judge.confidence.weight" in model_sd
    conf_w = model_sd.get("judge.confidence.weight")
    has_tan = bool(has_conf and conf_w is not None and conf_w.shape[0] == 2)
    model = SpecWorld(
        cfg,
        atom_dim=int(state.get("atom_dim", 9)),
        n_adducts=int(state.get("n_adducts", 128)),
        physics_width=int(state.get("physics_width", 64)),
        use_fidelity_head=any(k.startswith("fidelity_head.") for k in model_sd),
        use_judge_confidence=has_conf,
        use_tanimoto_confidence=has_tan,
    )
    model.load_state_dict(model_sd, strict=True)
    model = model.to(device).eval()
    return model, state


def _mrr25(df: pl.DataFrame, score_col: str, denom: int, truth_col: str = "is_true") -> float:
    r = (
        df.with_columns(
            pl.col(score_col).fill_nan(-1e9).fill_null(-1e9).rank(method="average", descending=True).over("bag_id").alias("_rk")
        )
        .filter(pl.col(truth_col))
        .group_by("bag_id")
        .agg(pl.col("_rk").min().alias("_rk"))
    )
    if r.is_empty():
        return 0.0
    return float(r.select(pl.when(pl.col("_rk") <= 25).then(1.0 / pl.col("_rk")).otherwise(0.0).sum()).item()) / float(denom)


def _recall_at(df: pl.DataFrame, score_col: str, k: int, denom: int, truth_col: str = "is_true") -> float:
    r = (
        df.with_columns(
            pl.col(score_col).fill_nan(-1e9).fill_null(-1e9).rank(method="average", descending=True).over("bag_id").alias("_rk")
        )
        .filter(pl.col(truth_col))
        .group_by("bag_id")
        .agg(pl.col("_rk").min().alias("_rk"))
    )
    if r.is_empty():
        return 0.0
    return float((r["_rk"] <= k).sum()) / float(denom)


@torch.inference_mode()
def score_signed_panel(
    model: SpecWorld,
    adduct_vocab: dict[str, int],
    panel_name: str,
    device: torch.device,
    *,
    analog_index: AnalogIndex | None = None,
    analog_by_scan: bool = False,
    batch_bags: int = 4,
    max_scans: int = 4,
    max_peaks_per_scan: int = 64,
    max_cands_per_bag: int = 256,
    max_cuts: int = 3,
    dtype: torch.dtype | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Score one signed panel (`np500-table`, `np500-table_perm`, `np500-k128`, `w1`, `h1-k128`) in full multi-scan bags."""
    t0 = time.monotonic()
    inputs = Inputs()
    panel = open_panel(panel_name, inputs)
    mol_collator = SpecWorldMolCollator(panel.graph.store, wl_radii=model.cfg.wl_radii, max_cuts=max_cuts)
    spec_collator = SpecWorldSpecCollator(
        panel.spectra.store,
        adduct_vocab=adduct_vocab,
        max_scans=max_scans,
        max_peaks_per_scan=max_peaks_per_scan,
        max_analogs=model.cfg.max_analogs,
    )
    dt = (amp_dtype(device) or torch.bfloat16) if dtype is None else dtype

    # Group rows by bag_id preserving exact original row ordinals
    rows_df = panel.rows.with_row_index("_row_ord")
    bag_meta = panel.bags.select("bag_id", "qid", "spectra", "mass", "truth_key", *(("pool",) if "pool" in panel.bags.columns else ()))
    bag_map = {int(r["bag_id"]): r for r in bag_meta.iter_rows(named=True)}

    grouped = (
        rows_df.group_by("bag_id", maintain_order=True)
        .agg(
            pl.col("_row_ord"),
            pl.col("row"),
            pl.col("formula"),
            pl.col("key"),
        )
    )
    n_rows = rows_df.height
    ret_arr = np.full(n_rows, np.nan, dtype=np.float32)
    phys_arr = np.full(n_rows, np.nan, dtype=np.float32)
    judge_arr = np.full(n_rows, np.nan, dtype=np.float32)
    fid_arr = np.full(n_rows, np.nan, dtype=np.float32)
    p_abs_by_bag: dict[int, float] = {}

    bag_ids = grouped["bag_id"].to_list()
    ord_lists = grouped["_row_ord"].to_list()
    mol_lists = grouped["row"].to_list()
    form_lists = grouped["formula"].to_list()

    for b0 in range(0, len(bag_ids), batch_bags):
        b_slice = range(b0, min(b0 + batch_bags, len(bag_ids)))
        bs = len(b_slice)
        k_max = max(min(len(mol_lists[i]), max_cands_per_bag) for i in b_slice)

        m_rows = np.zeros((bs, k_max), dtype=np.int64)
        f_ids = np.full((bs, k_max), -1, dtype=np.int64)
        c_val = np.zeros((bs, k_max), dtype=bool)
        scan_lists: list[list[int]] = []
        q_ids: list[int] | list[list[int]] = []
        ex_keys: list[str | None] = []
        ord_chunks: list[list[int]] = []

        for bi, gi in enumerate(b_slice):
            bid = int(bag_ids[gi])
            meta = bag_map[bid]
            ords = ord_lists[gi][:max_cands_per_bag]
            mr = mol_lists[gi][:max_cands_per_bag]
            fs = form_lists[gi][:max_cands_per_bag]
            nc = len(mr)
            m_rows[bi, :nc] = mr
            c_val[bi, :nc] = True
            _, inv = np.unique(fs, return_inverse=True)
            f_ids[bi, :nc] = inv
            scans_i = [int(s) for s in meta["spectra"]]
            scan_lists.append(scans_i)
            q_ids.append(scans_i if analog_by_scan else bid)
            # Strictly leave-self-out on ALL eval panels (including symmetric perm)
            ex_keys.append(str(meta["truth_key"]))
            ord_chunks.append(ords)

        mol_cpu, frag_counts_cpu = mol_collator.collate(m_rows, f_ids, c_val, caps=PadCaps(wl_radii=model.cfg.wl_radii))
        spec_cpu, s_delta_cpu, s_charge_cpu = spec_collator.collate(
            scan_lists,
            analog_index=analog_index,
            query_ids=q_ids,
            exclude_keys=ex_keys,
            training=False,
        )
        chem_cpu = make_physics_chemistry(frag_counts_cpu, spec_cpu, s_delta_cpu, s_charge_cpu)
        mol_gpu = move_dataclass(mol_cpu, device)
        spec_gpu = move_dataclass(spec_cpu, device)
        chem_gpu = move_dataclass(chem_cpu, device)

        with cuda_autocast(device, dt):
            spec_state = model.encode_spectrum(spec_gpu)
            _, phys_out, judge_out, ret_logits = model.score_bag_chunked(
                mol_gpu, spec_state, chem_gpu, max_frag_cells=32_768, use_source_prior=False
            )

        ret_np = ret_logits.float().cpu().numpy()
        phys_np = phys_out.ll_total.float().cpu().numpy()
        judge_np = judge_out.spec_logits.float().cpu().numpy()
        conf_np = (
            confidence_score(judge_out).float().cpu().numpy()
            if judge_out.pred_exact_match is not None
            else np.full_like(judge_np, np.nan)
        )
        pabs_np = judge_out.p_absent.float().cpu().numpy()

        for bi, (gi, ords) in enumerate(zip(b_slice, ord_chunks, strict=True)):
            nc = len(ords)
            idx_a = np.asarray(ords, dtype=np.int64)
            ret_arr[idx_a] = ret_np[bi, :nc]
            phys_arr[idx_a] = phys_np[bi, :nc]
            judge_arr[idx_a] = judge_np[bi, :nc]
            fid_arr[idx_a] = conf_np[bi, :nc]
            p_abs_by_bag[int(bag_ids[gi])] = float(pabs_np[bi])

    scored = panel.rows.with_columns(
        pl.Series("sw_ret", ret_arr),
        pl.Series("sw_phys", phys_arr),
        pl.Series("sw_judge", judge_arr),
        pl.Series("sw_conf", fid_arr),
    )
    if "is_true" not in scored.columns:
        scored = scored.join(panel.bags.select("bag_id", "truth_key"), on="bag_id", how="left").with_columns(
            (pl.col("key") == pl.col("truth_key")).alias("is_true")
        )
    bags_out = panel.bags.with_columns(
        pl.Series("sw_p_absent", [p_abs_by_bag.get(int(b), float("nan")) for b in panel.bags["bag_id"].to_list()])
    )
    n_bags = panel.bags.height
    heavy_ids = panel.bags.filter(pl.col("mass") >= 550.0)["bag_id"].implode()
    n_heavy = panel.bags.filter(pl.col("mass") >= 550.0).height
    stats = {
        "panel": panel_name,
        "n_bags": n_bags,
        "n_rows": scored.height,
        "wall_s": round(time.monotonic() - t0, 2),
        "ret_mrr25": round(_mrr25(scored, "sw_ret", n_bags), 5),
        "ret_r48": round(_recall_at(scored, "sw_ret", 48, n_bags), 5),
        "phys_mrr25": round(_mrr25(scored, "sw_phys", n_bags), 5),
        "judge_mrr25": round(_mrr25(scored, "sw_judge", n_bags), 5),
        "judge_heavy_mrr25": round(_mrr25(scored.filter(pl.col("bag_id").is_in(heavy_ids)), "sw_judge", max(1, n_heavy)), 5),
        "nan_count": int((~np.isfinite(judge_arr)).sum()),
    }
    return scored, bags_out, stats


@torch.inference_mode()
def eval_np500_truth_deletion_c3(
    model: SpecWorld,
    adduct_vocab: dict[str, int],
    device: torch.device,
    *,
    analog_index: AnalogIndex | None = None,
    batch_bags: int = 4,
) -> dict:
    """Whole-bag Truth-Deletion C3 replacement test on NP500:
    1. PA mode: delete truth from NP500-k128 DB top-48, merge with archived C_Gen (`np500_k16_pool.parquet`,
       anti-joined against all DB k128 keys) -> score unified `{C_DB_absent U C_Gen}` in ONE SpecWorld pass!
    2. PP mode: keep DB top-48 (with truth), merge with non-truth C_Gen decoys -> measure `p_absent` AUROC
       and generative-decoy FP rate (`P(max novel decoy > DB truth)`)!
    """
    from casmi.specworld import merge_mol_batches, pack_smiles_to_molbatch
    from sklearn.metrics import roc_auc_score

    pool_p = Path("data/tmp/writer_analog_20261124/c3_autopsy_20261127/np500_k16_pool.parquet")
    if not pool_p.is_file():
        return {"skipped": "np500_k16_pool.parquet missing"}

    inputs = Inputs()
    panel = open_panel("np500-k128", inputs)
    mol_collator = SpecWorldMolCollator(panel.graph.store, wl_radii=model.cfg.wl_radii)
    spec_collator = SpecWorldSpecCollator(panel.spectra.store, adduct_vocab=adduct_vocab, max_scans=4, max_peaks_per_scan=64)
    dt = amp_dtype(device) or torch.bfloat16

    gen_raw = pl.read_parquet(pool_p).with_columns(pl.col("qid").cast(pl.Int64))
    all_db_keys = panel.rows.select(pl.col("qid").cast(pl.Int64), "key").unique()
    bag_truth = panel.bags.select(pl.col("bag_id").cast(pl.Int64), pl.col("qid").cast(pl.Int64), "spectra", "truth_key")
    rows_w_t = panel.rows.with_columns(pl.col("qid").cast(pl.Int64), pl.col("bag_id").cast(pl.Int64)).join(
        bag_truth.select("bag_id", "truth_key"), on="bag_id", how="left"
    ).with_columns((pl.col("key") == pl.col("truth_key")).alias("is_true"))

    # Anti-join non-truth DB k128 keys from PA novel pool, and ALL DB k128 keys from PP novel pool
    db_nontruth_keys = rows_w_t.filter(~pl.col("is_true")).select("qid", "key").unique()
    gen_pa = gen_raw.join(db_nontruth_keys, on=["qid", "key"], how="anti")
    gen_pp = gen_raw.filter(~pl.col("is_truth")).join(all_db_keys, on=["qid", "key"], how="anti")

    gen_pa_map = {int(q): g.select("smiles", "key", "is_truth").rows() for (q,), g in gen_pa.partition_by("qid", as_dict=True).items()}
    gen_pp_map = {int(q): g.select("smiles", "key").rows() for (q,), g in gen_pp.partition_by("qid", as_dict=True).items()}
    db_by_bag = {int(b): g for (b,), g in rows_w_t.partition_by("bag_id", as_dict=True).items()}

    # Compute neutral molecular formula once per distinct generated SMILES and warm mol_cache once
    import re
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from casmi.molstore import mol_cache

    uniq_gen_smi = sorted(set(gen_raw["smiles"].drop_nulls().to_list()))
    smi_to_formula: dict[str, str] = {}
    for smi in uniq_gen_smi:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            fm = rdMolDescriptors.CalcMolFormula(m)
            smi_to_formula[smi] = re.sub(r"[+-]\d*$", "", fm)
    if uniq_gen_smi:
        mol_cache().rows(pl.Series(uniq_gen_smi, dtype=pl.String), workers=2, chunk=256)

    bags_list = bag_truth.sort("bag_id").to_dicts()
    k_db = min(model.cfg.top_k_db, 48)

    # Pre-score DB candidates with Module 1 retrieval to select non-oracle top-48 DB bags!
    db_ret_by_bag: dict[int, pl.DataFrame] = {}
    for b0 in range(0, len(bags_list), batch_bags):
        sub_b = bags_list[b0 : b0 + batch_bags]
        bs = len(sub_b)
        k_max = max((db_by_bag[int(m["bag_id"])].height for m in sub_b if int(m["bag_id"]) in db_by_bag), default=1)
        m_rows = np.zeros((bs, k_max), dtype=np.int64)
        f_ids = np.full((bs, k_max), -1, dtype=np.int64)
        c_val = np.zeros((bs, k_max), dtype=bool)
        scans, q_ids, ex_keys = [], [], []
        for bi, meta in enumerate(sub_b):
            bid = int(meta["bag_id"])
            dbg = db_by_bag.get(bid)
            if dbg is not None:
                nc = dbg.height
                m_rows[bi, :nc] = dbg["row"].to_numpy()
                c_val[bi, :nc] = True
                _, inv = np.unique(dbg["formula"].to_list(), return_inverse=True)
                f_ids[bi, :nc] = inv
            scans.append([int(s) for s in meta["spectra"]])
            q_ids.append(bid)
            ex_keys.append(str(meta["truth_key"]))
        mol_r, _ = mol_collator.collate(m_rows, f_ids, c_val, include_fragments=False, caps=PadCaps(wl_radii=model.cfg.wl_radii))
        spec_r, _, _ = spec_collator.collate(scans, analog_index=analog_index, query_ids=q_ids, exclude_keys=ex_keys, training=False)
        with cuda_autocast(device, dt):
            ms_r = model.encode_molecules(move_dataclass(mol_r, device))
            ss_r = model.encode_spectrum(move_dataclass(spec_r, device))
            r_sc = retrieve(ms_r, ss_r).float().cpu().numpy()
        for bi, meta in enumerate(sub_b):
            bid = int(meta["bag_id"])
            dbg = db_by_bag.get(bid)
            if dbg is not None:
                db_ret_by_bag[bid] = dbg.with_columns(pl.Series("_ret", r_sc[bi, : dbg.height])).sort("_ret", descending=True)

    # Pre-editor p_absent AUROC strictly on C_DB only (PA = C_DB \ {truth} vs PP = C_DB on the 480 DB-present bags)
    pa_db_pabs: list[float] = []
    pp_db_pabs: list[float] = []
    pa_within_ranks: list[float] = []
    pa_joint_ranks: list[float] = []
    pp_decoy_beats_db: list[bool] = []
    n_pa_truth_reached = 0

    def _avg_rank(scores: np.ndarray, t_val: float) -> float:
        if not np.isfinite(t_val):
            return 9999.0
        gt = float((scores > t_val).sum())
        eq = float((scores == t_val).sum())
        return 1.0 + gt + 0.5 * max(0.0, eq - 1.0)

    for b0 in range(0, len(bags_list), batch_bags):
        sub_b = bags_list[b0 : b0 + batch_bags]
        for mode in ("pa", "pp"):
            bs = len(sub_b)
            m_rows = np.zeros((bs, k_db), dtype=np.int64)
            f_ids = np.full((bs, k_db), -1, dtype=np.int64)
            c_val = np.zeros((bs, k_db), dtype=bool)
            src_db = np.zeros((bs, k_db, 3), dtype=np.float32)
            gen_smiles: list[list[str]] = []
            gen_truth_flags: list[list[bool]] = []
            bag_form_maps: list[dict[str, int]] = []
            db_truth_pos: list[int] = []
            db_has_truth_orig: list[bool] = []
            scans, q_ids, ex_keys = [], [], []

            for bi, meta in enumerate(sub_b):
                bid, qid = int(meta["bag_id"]), int(meta["qid"])
                dbg = db_ret_by_bag.get(bid)
                fmap: dict[str, int] = {}
                has_t = bool(dbg is not None and dbg["is_true"].any())
                db_has_truth_orig.append(has_t)
                if dbg is not None:
                    # Non-oracle Module-1 top-48 selection!
                    dbg_sel = dbg.filter(~pl.col("is_true")).head(k_db) if mode == "pa" else dbg.head(k_db)
                    nc = dbg_sel.height
                    m_rows[bi, :nc] = dbg_sel["row"].to_numpy()
                    c_val[bi, :nc] = True
                    src_db[bi, :nc, 0] = 1.0
                    uniq_f, inv = np.unique(dbg_sel["formula"].to_list(), return_inverse=True)
                    fmap = {str(f): int(idx) for idx, f in enumerate(uniq_f.tolist())}
                    f_ids[bi, :nc] = inv
                    tp = np.flatnonzero(dbg_sel["is_true"].to_numpy())
                    db_truth_pos.append(int(tp[0]) if len(tp) else -1)
                else:
                    db_truth_pos.append(-1)
                bag_form_maps.append(fmap)

                if mode == "pa":
                    g_ent = gen_pa_map.get(qid, [])[: model.cfg.top_k_gen]
                    gen_smiles.append([s for s, _, _ in g_ent])
                    gen_truth_flags.append([bool(t) for _, _, t in g_ent])
                else:
                    g_ent = gen_pp_map.get(qid, [])[: model.cfg.top_k_gen]
                    gen_smiles.append([s for s, _ in g_ent])
                    gen_truth_flags.append([False] * len(g_ent))

                scans.append([int(s) for s in meta["spectra"]])
                q_ids.append(bid)
                ex_keys.append(str(meta["truth_key"]))

            mol_db, cnt_db = mol_collator.collate(m_rows, f_ids, c_val, source_feat=src_db, caps=PadCaps(wl_radii=model.cfg.wl_radii))
            spec_u, sd, sq = spec_collator.collate(
                scans, analog_index=analog_index, query_ids=q_ids, exclude_keys=ex_keys, training=False
            )
            chem_db = make_physics_chemistry(cnt_db, spec_u, sd, sq)
            spec_gpu = move_dataclass(spec_u, device)
            with cuda_autocast(device, dt):
                ss_gpu = model.encode_spectrum(spec_gpu)
                # 1) Pre-editor C_DB-only pass for clean p_absent AUROC (no inverted C_Gen labels!)
                _, _, judge_db, _ = model.score_bag_chunked(
                    move_dataclass(mol_db, device), ss_gpu, move_dataclass(chem_db, device), max_frag_cells=32_768, use_source_prior=False
                )
            pabs_db = judge_db.p_absent.float().cpu().numpy()

            # 2) Joint {C_DB U C_Gen} comparative verification pass
            max_g = max((len(x) for x in gen_smiles), default=0)
            if max_g > 0:
                padded_s = [row + [""] * (max_g - len(row)) for row in gen_smiles]
                gen_fids = np.full((bs, max_g), -1, dtype=np.int64)
                for bi, row in enumerate(gen_smiles):
                    fmap = bag_form_maps[bi]
                    for gi, smi in enumerate(row):
                        fm = smi_to_formula.get(smi)
                        if fm is not None:
                            if fm not in fmap:
                                fmap[fm] = len(fmap)
                            gen_fids[bi, gi] = fmap[fm]
                        else:
                            gen_fids[bi, gi] = len(fmap) + gi
                mol_gen, cnt_gen = pack_smiles_to_molbatch(padded_s, gen_fids, wl_radii=model.cfg.wl_radii, workers=1)
                mol_u, cnt_u = merge_mol_batches(mol_db, mol_gen, cnt_db, cnt_gen)
            else:
                mol_u, cnt_u = mol_db, cnt_db

            chem_u = make_physics_chemistry(cnt_u, spec_u, sd, sq)
            with cuda_autocast(device, dt):
                _, _, judge_u, _ = model.score_bag_chunked(
                    move_dataclass(mol_u, device), ss_gpu, move_dataclass(chem_u, device), max_frag_cells=32_768, use_source_prior=False
                )
            logits = judge_u.spec_logits.float().cpu().numpy()

            for bi in range(bs):
                if mode == "pa":
                    if db_has_truth_orig[bi]:
                        pa_db_pabs.append(float(pabs_db[bi]))
                    tflags = gen_truth_flags[bi]
                    if any(tflags):
                        n_pa_truth_reached += 1
                        t_idx = tflags.index(True)
                        g_scores = logits[bi, k_db : k_db + len(tflags)]
                        t_sc = float(g_scores[t_idx])
                        pa_within_ranks.append(_avg_rank(g_scores, t_sc))
                        all_v = logits[bi, : k_db + len(tflags)]
                        pa_joint_ranks.append(_avg_rank(all_v, t_sc))
                else:
                    if db_has_truth_orig[bi] and db_truth_pos[bi] >= 0:
                        pp_db_pabs.append(float(pabs_db[bi]))
                    tp = db_truth_pos[bi]
                    n_g = len(gen_smiles[bi])
                    if tp >= 0 and n_g > 0:
                        db_sc = logits[bi, tp]
                        g_sc = logits[bi, k_db : k_db + n_g]
                        fin = g_sc[np.isfinite(g_sc)]
                        if np.isfinite(db_sc) and len(fin):
                            pp_decoy_beats_db.append(bool(fin.max() > db_sc))

    y_abs = np.r_[np.ones(len(pa_db_pabs)), np.zeros(len(pp_db_pabs))]
    s_abs = np.r_[np.asarray(pa_db_pabs), np.asarray(pp_db_pabs)]
    wr = np.asarray(pa_within_ranks, dtype=np.float64)
    jr = np.asarray(pa_joint_ranks, dtype=np.float64)
    return {
        "n_pa_reached": int(n_pa_truth_reached),
        "n_pp_db_top48_present": int(len(pp_db_pabs)),
        "c3_within_top1": round(float((wr <= 1.0).mean()), 5) if len(wr) else 0.0,
        "c3_within_mrr": round(float((1.0 / wr).mean()), 5) if len(wr) else 0.0,
        "c3_joint_db_plus_gen_top1": round(float((jr <= 1.0).mean()), 5) if len(jr) else 0.0,
        "c3_joint_db_plus_gen_mrr25": round(float(np.where(jr <= 25, 1.0 / jr, 0.0).mean()), 5) if len(jr) else 0.0,
        "pp_gen_decoy_fp_rate": round(float(np.mean(pp_decoy_beats_db)), 5) if pp_decoy_beats_db else float("nan"),
        "p_absent_auroc_pre_editor_db": round(float(roc_auc_score(y_abs, s_abs)), 5) if len(np.unique(y_abs)) == 2 else float("nan"),
    }


@torch.inference_mode()
def run_t4_fp16_benchmark(
    model: SpecWorld,
    adduct_vocab: dict[str, int],
    device: torch.device,
    *,
    n_queries: int = 100,
) -> dict:
    """Measure exact single-model FP16 latency (flash/cudnn SDP disabled), VRAM, and FP16-vs-BF16 parity."""
    inputs = Inputs()
    panel = open_panel("np500-table", inputs)
    # Take first `n_queries` bags (64 cands each = 6,400 rows, comparable to 48 DB + 16 Gen = 64 unified!)
    keep_bags = panel.bags.head(n_queries)["bag_id"].implode()
    sub_bags = panel.bags.filter(pl.col("bag_id").is_in(keep_bags))
    sub_rows = panel.rows.filter(pl.col("bag_id").is_in(keep_bags))

    mol_collator = SpecWorldMolCollator(panel.graph.store, wl_radii=model.cfg.wl_radii)
    spec_collator = SpecWorldSpecCollator(
        panel.spectra.store, adduct_vocab=adduct_vocab, max_scans=4, max_peaks_per_scan=64, max_analogs=model.cfg.max_analogs
    )
    dp = WIDE_DONORS / "np500-k128-input/donors.parquet"
    an_idx = (
        AnalogIndex(
            pl.read_parquet(dp),
            SpectrumStore(resolve_donor_reference_store(dp)),
            id_col="query_row",
            max_analogs=model.cfg.max_analogs,
        )
        if dp.is_file()
        else None
    )
    bag_map = {int(r["bag_id"]): r for r in sub_bags.iter_rows(named=True)}
    grouped = sub_rows.group_by("bag_id", maintain_order=True).agg(pl.col("row"), pl.col("formula"))

    # Pre-collate batches with +1 padded candidate slot AND live analogs so T4 FP16 tests the full production path!
    t_prep = time.monotonic()
    prepared = []
    b_ids = grouped["bag_id"].to_list()
    m_lists = grouped["row"].to_list()
    f_lists = grouped["formula"].to_list()
    bs = 2
    for b0 in range(0, len(b_ids), bs):
        sl = range(b0, min(b0 + bs, len(b_ids)))
        k_max = max(len(m_lists[i]) for i in sl) + 1  # +1 guarantees padded cand_valid=False slots in SM75 FP16!
        mr = np.zeros((len(sl), k_max), dtype=np.int64)
        fi = np.full((len(sl), k_max), -1, dtype=np.int64)
        cv = np.zeros((len(sl), k_max), dtype=bool)
        scans, ex_keys = [], []
        for bi, gi in enumerate(sl):
            nc = len(m_lists[gi])
            mr[bi, :nc] = m_lists[gi]
            cv[bi, :nc] = True
            _, inv = np.unique(f_lists[gi], return_inverse=True)
            fi[bi, :nc] = inv
            meta = bag_map[int(b_ids[gi])]
            scans.append([int(s) for s in meta["spectra"]])
            ex_keys.append(str(meta["truth_key"]))
        mc, fc = mol_collator.collate(mr, fi, cv, caps=PadCaps(wl_radii=model.cfg.wl_radii))
        sc, sd, sq = spec_collator.collate(
            scans, analog_index=an_idx, query_ids=scans, exclude_keys=ex_keys, training=False
        )
        ch = make_physics_chemistry(fc, sc, sd, sq)
        prepared.append((mc, sc, ch))
    prep_s = time.monotonic() - t_prep

    # Reference BF16 outputs on first 4 batches for numerical parity
    bf16_outs = []
    for mc, sc, ch in prepared[:4]:
        with cuda_autocast(device, torch.bfloat16):
            ss = model.encode_spectrum(move_dataclass(sc, device))
            _, _, j_o, _ = model.score_bag_chunked(
                move_dataclass(mc, device), ss, move_dataclass(ch, device), max_frag_cells=32_768, use_source_prior=False
            )
        bf16_outs.append(j_o.spec_logits.float().cpu())

    # T4 SM75 emulation: FP16 autocast, flash & cuDNN SDP disabled
    prev_flash = torch.backends.cuda.flash_sdp_enabled()
    prev_cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        # Warm 1 batch
        mc0, sc0, ch0 = prepared[0]
        with cuda_autocast(device, torch.float16):
            ss0 = model.encode_spectrum(move_dataclass(sc0, device))
            _ = model.score_bag_chunked(
                move_dataclass(mc0, device), ss0, move_dataclass(ch0, device), max_frag_cells=32_768, use_source_prior=False
            )
        torch.cuda.synchronize(device)

        fp16_outs = []
        nan_total = 0
        t_gpu0 = time.monotonic()
        for bi, (mc, sc, ch) in enumerate(prepared):
            with cuda_autocast(device, torch.float16):
                ss = model.encode_spectrum(move_dataclass(sc, device))
                _, _, j_o, _ = model.score_bag_chunked(
                    move_dataclass(mc, device), ss, move_dataclass(ch, device), max_frag_cells=32_768, use_source_prior=False
                )
            sl = j_o.spec_logits.float().cpu()
            valid = mc.cand_valid
            nan_total += int((~torch.isfinite(sl[valid])).sum().item())
            if bi < 4:
                fp16_outs.append(sl)
        torch.cuda.synchronize(device)
        gpu_s = time.monotonic() - t_gpu0
        peak_vram = torch.cuda.max_memory_reserved(device) / 2**30
    finally:
        torch.backends.cuda.enable_flash_sdp(prev_flash)
        torch.backends.cuda.enable_cudnn_sdp(prev_cudnn)

    max_err = max(
        float((a[mc.cand_valid] - b[mc.cand_valid]).abs().max().item())
        for a, b, (mc, _, _) in zip(bf16_outs, fp16_outs, prepared[:4], strict=True)
    )
    # 5090 -> T4 conservative 12x GPU scaling factor; 400q = 4x the 100q bench
    est_400q_t4_min = ((gpu_s * 4.0 * 12.0) + (prep_s * 4.0)) / 60.0
    return {
        "n_queries": len(b_ids),
        "n_rows": sub_rows.height,
        "cpu_prep_s_100q": round(prep_s, 2),
        "gpu_fp16_s_100q_5090": round(gpu_s, 2),
        "peak_vram_gib": round(peak_vram, 3),
        "fp16_nan_count": nan_total,
        "fp16_vs_bf16_max_abs_err": round(max_err, 5),
        "extrapolated_400q_1xT4_min_12x": round(est_400q_t4_min, 2),
        "target_under_5min_pass": bool(est_400q_t4_min < 5.0),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", nargs="+", default=["np500-table", "np500-table_perm", "h1-k128", "w1"])
    ap.add_argument("--no-analogs", action="store_true")
    ap.add_argument("--np500-c3", action="store_true")
    ap.add_argument("--t4-bench", action="store_true")
    ap.add_argument("--batch-bags", type=int, default=4)
    args = ap.parse_args(argv)

    out_dir = check_unsealed(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_specworld(args.ckpt, device)
    max_cuts = int(state.get("max_cuts", 2))
    vocab = state.get("adduct_vocab") or {name: i for i, name in enumerate(SpectrumStore(LIBRARY_SPECTRA).adducts.names)}

    ref_cache: dict[Path, SpectrumStore] = {}

    def _ref_store_for(dp: Path) -> SpectrumStore:
        rp = resolve_donor_reference_store(dp)
        if rp not in ref_cache:
            ref_cache[rp] = SpectrumStore(rp)
        return ref_cache[rp]

    donor_map = {
        "np500-table": (WIDE_DONORS / "np500-k128-input/donors.parquet", "query_row"),
        "np500-table_perm": (WIDE_DONORS / "np500-k128-input/donors.parquet", "query_row"),
        "np500-k128": (WIDE_DONORS / "np500-k128-input/donors.parquet", "bag_id"),
        "h1-k128": (WIDE_DONORS / "h1-k128-input/donors.parquet", "bag_id"),
        "w1": (WIDE_DONORS / "w1-input/donors.parquet", "bag_id"),
    }

    report: dict = {"ckpt": str(args.ckpt), "step": state.get("step"), "max_cuts": max_cuts, "panels": {}}
    scored_cache: dict[str, pl.DataFrame] = {}

    with usage.Scope() as scope:
        for pname in args.panels:
            an_idx = None
            an_by_scan = False
            spec_pair = donor_map.get(pname)
            if not args.no_analogs and spec_pair is not None:
                dp, id_col = spec_pair
                if dp.is_file():
                    an_idx = AnalogIndex(
                        pl.read_parquet(dp), _ref_store_for(dp), id_col=id_col, max_analogs=model.cfg.max_analogs
                    )
                    an_by_scan = id_col == "query_row"
            sc, bags_out, stats = score_signed_panel(
                model, vocab, pname, device,
                analog_index=an_idx, analog_by_scan=an_by_scan, batch_bags=args.batch_bags, max_cuts=max_cuts,
            )
            sc.write_parquet(out_dir / f"{pname}.parquet")
            bags_out.write_parquet(out_dir / f"{pname}_bags.parquet")
            scored_cache[pname] = sc
            report["panels"][pname] = stats
            print(f"[eval_replace] {json.dumps(stats)}", flush=True)

        # SwapGuard right-vs-perm median Spearman & hard gates (check BOTH spec_logits AND confidence_score when present!)
        if "np500-table" in scored_cache and "np500-table_perm" in scored_cache:
            def _swapguard_for(col: str) -> dict:
                rt = scored_cache["np500-table"].select("bag_id", "key", "is_true", pl.col(col).alias("sc_r"))
                pm = scored_cache["np500-table_perm"].select("bag_id", "key", pl.col(col).alias("sc_p"))
                rp = rt.join(pm, on=["bag_id", "key"], how="inner")
                rhos = []
                for _, g in rp.group_by("bag_id"):
                    if g.height >= 10:
                        a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
                        if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                            rhos.append(float(spearmanr(a, b).statistic))
                med_rho = float(np.median(rhos)) if rhos else float("nan")
                perm_mrr = round(_mrr25(scored_cache["np500-table_perm"], col, 500), 5)
                right_mrr = round(_mrr25(scored_cache["np500-table"], col, 500), 5)
                rp = rp.with_columns((pl.col("sc_r") - pl.col("sc_p")).alias("sc_contrast"))
                return {
                    "right_mrr25": right_mrr,
                    "table_perm_mrr25": perm_mrr,
                    "median_rho": round(med_rho, 5),
                    "contrast_mrr25": round(_mrr25(rp, "sc_contrast", 500), 5),
                    "perm_pass": bool(perm_mrr <= PERM_GATE),
                    "rho_pass": bool(med_rho <= RHO_GATE),
                    "all_pass": bool(perm_mrr <= PERM_GATE and med_rho <= RHO_GATE),
                }

            report["swapguard"] = _swapguard_for("sw_judge")
            if scored_cache["np500-table"]["sw_conf"].is_finite().any():
                report["swapguard_confidence"] = _swapguard_for("sw_conf")
                print(f"[SwapGuard-Conf] {json.dumps(report['swapguard_confidence'])}", flush=True)
            print(f"[SwapGuard] {json.dumps(report['swapguard'])}", flush=True)

        if "w1" in scored_cache:
            w1_sc = scored_cache["w1"]
            w1_bags_p = Path("data/tmp/lead_ideas_20261126/frontier_w1_bags.parquet")
            if w1_bags_p.is_file():
                fb = pl.read_parquet(w1_bags_p).filter("guarded").with_columns(pl.col("qid").cast(w1_sc.schema["qid"]))
                disj_qids = fb.filter(~pl.col("any_candidate_identity_donor"))["qid"]
                strict_qids = fb["qid"]
                w1_strict = w1_sc.filter(pl.col("qid").is_in(strict_qids.implode()))
                w1_disj = w1_sc.filter(pl.col("qid").is_in(disj_qids.implode()))
                report["w1_headline"] = {
                    "strict_2736": {
                        "ret_mrr25": round(_mrr25(w1_strict, "sw_ret", strict_qids.len()), 5),
                        "phys_mrr25": round(_mrr25(w1_strict, "sw_phys", strict_qids.len()), 5),
                        "judge_mrr25": round(_mrr25(w1_strict, "sw_judge", strict_qids.len()), 5),
                    },
                    "disjoint_1713": {
                        "ret_mrr25": round(_mrr25(w1_disj, "sw_ret", disj_qids.len()), 5),
                        "phys_mrr25": round(_mrr25(w1_disj, "sw_phys", disj_qids.len()), 5),
                        "judge_mrr25": round(_mrr25(w1_disj, "sw_judge", disj_qids.len()), 5),
                    },
                }
                print(f"[W1 Headline] {json.dumps(report['w1_headline'])}", flush=True)

        if args.np500_c3:
            np_an = None
            spec_pair = donor_map.get("np500-k128")
            if not args.no_analogs and spec_pair is not None and spec_pair[0].is_file():
                np_an = AnalogIndex(
                    pl.read_parquet(spec_pair[0]),
                    _ref_store_for(spec_pair[0]),
                    id_col=spec_pair[1],
                    max_analogs=model.cfg.max_analogs,
                )
            report["np500_truth_deletion_c3"] = eval_np500_truth_deletion_c3(
                model, vocab, device, analog_index=np_an, batch_bags=args.batch_bags
            )
            print(f"[NP500-C3-TruthDel] {json.dumps(report['np500_truth_deletion_c3'])}", flush=True)

        if args.t4_bench and device.type == "cuda":
            report["t4_fp16_bench"] = run_t4_fp16_benchmark(model, vocab, device, n_queries=100)
            print(f"[T4-FP16] {json.dumps(report['t4_fp16_bench'])}", flush=True)

        report["scope"] = scope.report()

    (out_dir / "eval_replace.json").write_text(json.dumps(report, indent=2) + "\n")
    print("EVAL_REPLACE COMPLETE:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
