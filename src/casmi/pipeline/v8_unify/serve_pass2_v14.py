"""Production FP16 live Pass-2 C3 (`IsoRefine v2 + SpecGen v4 + Modular NP v2`) +
`SpecWorld GraphCompletionDecoder v2` serving adapter for `v14-specworld-clean-issuer`.

Strictly invoked AFTER Pass-1 `score_bundle(..., arm="arm2")` and strictly BEFORE
`apply_top25_displacement_policy(...)` / `issue_top25_from_scores(...)`.

Key contracts:
  1. Gating uses ONLY `compute_clean_c3_gate_features` + `predict_clean_c3_gate` (DB-only,
     RAG-free, C1-confirmed excluded, empty-DB queries always gated, capped at `c3_gate_max_frac`).
  2. Generation runs ONLY on gated queries (<= 40-45% of test queries on DB-present panels) in
     FP16 (`force_fp16=True`, peak <= 4.5 GiB VRAM on T4 SM75) with explicit GPU memory cleanup
     between engines.
  3. Scoring uses strictly pairwise pure-physics Forward models (`Fwd5-LCE + Fwd6b-LCE + Fwd4.5`)
     anchored per-query to Pass-1 DB members (`anchor_pass2_pure_physics`, 0.0 ULP batch-size
     invariant, zero cohort contamination).
  4. ZERO NIST, ZERO `pc_sids`, ZERO sealed H2 access (`check_unsealed`).
"""

from __future__ import annotations

import gc
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.specworld.gc_serve import (
    GraphCompletionServeConfig,
    generate_graph_completion_v2_live,
    retrieve_specembed_cross_donors_live,
)
from casmi.v8_unify.displacement import (
    SRC_GC_V2,
    SRC_PASS2_C3,
    Top25DisplacementConfig,
    compute_clean_c3_gate_features,
    predict_clean_c3_gate,
)
from casmi.v8_unify.pass2_clean import (
    anchor_pass2_pure_physics,
    score_pass2_pure_physics_live,
    score_specuni_norag_smiles_live,
)
from casmi.v8_unify.replay import resolve_metric_keys


@dataclass(frozen=True)
class LivePass2Artifacts:
    """Explicit paths for live Pass-2 C3 + `GraphCompletionDecoder v2` serving."""

    fwd5_ckpt: Path | None = None
    fwd6_ckpt: Path | None = None
    fwd45_ckpt: Path | None = None
    specuni_v29_ckpt: Path | None = None
    fh_writer_ckpt: Path | None = None
    fh_index_dir: Path | None = None
    fh_precomputed_parquet: Path | None = None
    gc_v2_ckpt: Path | None = None
    specembed_v3_ckpt: Path | None = None
    specembed_v3_cache: Path | None = None
    distill_se3_cache: Path | None = None
    lib_open_structures: Path | None = None
    isorefine_v2_ckpt: Path | None = None
    specgen_v4_ckpt: Path | None = None
    specgen_donor_store: Path | None = None
    specuni_trunk_ckpt: Path | None = None
    specembed_v2_ckpt: Path | None = None
    modular_np_ckpt: Path | None = None
    modular_np_bank: Path | None = None
    db_structures: Path | None = None
    data_root: Path | None = None
    gc_k_per_query: int = 24
    gc_k_empty_db: int = 32
    max_3way_per_query: int = 48

    def has_any_generator(self) -> bool:
        return any(
            p is not None
            for p in (self.gc_v2_ckpt, self.isorefine_v2_ckpt, self.specgen_v4_ckpt, self.modular_np_ckpt)
        )


def _fh_top2_from_df(fh_df: pl.DataFrame) -> dict[int, list[tuple[str, float]]]:
    out: dict[int, list[tuple[str, float]]] = {}
    if fh_df.is_empty():
        return out
    for qv, fv, pr in fh_df.sort(["qid", "fh_rank"]).select("qid", "formula", "fh_prob").iter_rows():
        qi = int(qv)
        lst = out.setdefault(qi, [])
        if len(lst) < 2 and fv and all(f != fv for f, _ in lst):
            lst.append((str(fv), float(pr)))
    return out


def _attach_fh_gap(df: pl.DataFrame, fh_df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty() or fh_df.is_empty():
        return df.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("fh_gap"))
    fh = fh_df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("formula").cast(pl.String),
        pl.col("fh_logp").cast(pl.Float64).fill_nan(None),
    )
    top_fh = fh.group_by("qid").agg(pl.col("fh_logp").max().alias("__fh_top"))
    fh_g = (
        fh.join(top_fh, on="qid", how="left")
        .with_columns((pl.col("fh_logp") - pl.col("__fh_top")).clip(-4.0, 0.0).fill_null(-4.0).alias("fh_gap"))
        .group_by(["qid", "formula"])
        .agg(pl.col("fh_gap").max())
    )
    base = df.drop("fh_gap") if "fh_gap" in df.columns else df
    return (
        base.with_columns(pl.col("qid").cast(pl.Int64))
        .join(fh_g, on=["qid", "formula"], how="left", maintain_order="left")
        .with_columns(pl.col("fh_gap").fill_null(-2.0).cast(pl.Float64))
    )


def _score_blind_fh_for_gated(
    gated_pq: pl.DataFrame,
    q_store: SpectrumStore,
    artifacts: LivePass2Artifacts,
    device: torch.device,
) -> pl.DataFrame:
    gated_qids = sorted(int(q) for q in gated_pq["qid"].to_list())
    if artifacts.fh_precomputed_parquet is not None and artifacts.fh_precomputed_parquet.is_file():
        return (
            pl.read_parquet(check_unsealed(artifacts.fh_precomputed_parquet))
            .with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(gated_qids))
        )
    if artifacts.fh_writer_ckpt is None or artifacts.fh_index_dir is None:
        raise ValueError(
            "Live Pass-2 requires either --fh-precomputed-parquet or (--fh-writer-ckpt and --fh-index-dir)"
        )

    from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, Acquired
    from casmi.aligned.serve import query_rows
    from casmi.aligned.writer import Writer, config_of
    from casmi.denovo.tokens import Vocab
    from casmi.v8_unify.formula_recall import load_formula_index, score_formula_head_blind

    state = torch.load(check_unsealed(artifacts.fh_writer_ckpt), map_location="cpu", weights_only=False)
    w_cfg = config_of(state["config"])
    vocab = Vocab(tuple(state["vocab"]))
    model = Writer(w_cfg, vocab).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    del state

    fidx = load_formula_index(check_unsealed(artifacts.fh_index_dir))
    cap = PEAKS_LOSSLESS if w_cfg.lossless else PEAKS
    q_rows, own_map = query_rows(gated_pq, q_store)
    acq = Acquired.from_store(q_store, q_rows, vocab, cap)
    fh_df = score_formula_head_blind(
        model,
        acq,
        own_map,
        fidx,
        tol_ppm=20.0,
        min_da=0.005,
        top_k=10,
        device=device,
    )
    del model, acq
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return fh_df


def run_live_pass2_v14(
    *,
    slots: pl.DataFrame,
    base_scores: np.ndarray,
    u_member_scores: np.ndarray,
    c1_df: pl.DataFrame | None,
    policy: Top25DisplacementConfig,
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    artifacts: LivePass2Artifacts,
    device: torch.device,
    force_fp16: bool = True,
    workers: int = 4,
    key_map: dict[str, str] | None = None,
    exclude_keys_global: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
    active_qids: Sequence[int] | None = None,
    precomputed_gated_qids: Sequence[int] | None = None,
    fwd5_ce_posteriors: Mapping[int, np.ndarray] | None = None,
    fwd6_ce_posteriors: Mapping[int, np.ndarray] | None = None,
    slots_su29_out: list[pl.DataFrame] | None = None,
    slots_anc_out: list[pl.DataFrame] | None = None,
) -> tuple[pl.DataFrame, np.ndarray, dict[str, str], dict]:
    """Run live gated Pass-2 C3 + `GraphCompletionDecoder v2` and pure-physics anchoring.

    Returns ``(pass2_anchored_df, phys_scores_for_slots, updated_key_map, telemetry)``.
    """
    t0 = time.monotonic()
    km = {} if key_map is None else dict(key_map)
    qdf_norm = queries_df.with_columns(pl.col("qid").cast(pl.Int64))
    if active_qids is not None:
        all_qids = sorted({int(q) for q in active_qids})
        qdf_norm = qdf_norm.filter(pl.col("qid").is_in(all_qids))
    else:
        all_qids = sorted(int(q) for q in qdf_norm["qid"].unique().to_list())
    active_set = set(all_qids)
    is_mem = (
        (slots["member"].fill_null(False) & ~slots["written"].fill_null(False)).to_numpy()
        if not slots.is_empty()
        else np.zeros(0, dtype=bool)
    )
    db_df = slots.filter(pl.Series(is_mem)) if not slots.is_empty() else slots

    # Anchor ALL Stage-A rows (DB + any Forward-scored Stage-A writers/edits!) against ALL Stage-A rows
    has_fwd_cols = not slots.is_empty() and any(
        c in slots.columns for c in ("su29_norag", "fwd5_lce_bilat", "fwd6_lce_bilat", "fwd45_tta_ll")
    )
    if has_fwd_cols:
        slots_anc, _ = anchor_pass2_pure_physics(slots, slots.head(0))
        phys_arr = slots_anc["p2_phys_score"].to_numpy()
        db_anc = slots_anc.filter(pl.Series(is_mem))
    else:
        db_anc = db_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("p2_phys_score"))
        phys_arr = np.full(slots.height, np.nan, dtype=np.float64)

    empty_db_qids = active_set - (
        {int(q) for q in db_df["qid"].unique().to_list() if int(q) in active_set}
        if not db_df.is_empty()
        else set()
    )
    if precomputed_gated_qids is not None:
        gated_qids = sorted({int(q) for q in precomputed_gated_qids if int(q) in active_set})
        gate_tel = {
            "n_total": len(all_qids),
            "n_gated": len(gated_qids),
            "n_empty_db": len(empty_db_qids),
            "gate_frac": round(len(gated_qids) / max(1, len(all_qids)), 4),
            "precomputed": True,
        }
    else:
        qdb = compute_clean_c3_gate_features(
            slots,
            base_scores,
            c1_df=c1_df,
            u_member_scores=u_member_scores,
        )
        gated_qids, _gate_probs, gate_tel = predict_clean_c3_gate(qdb, policy, all_qids=all_qids)

    if not gated_qids or not artifacts.has_any_generator():
        if slots_anc_out is not None and has_fwd_cols:
            slots_anc_out.append(slots_anc)
        return (
            pl.DataFrame(),
            phys_arr,
            km,
            {
                "gate": gate_tel,
                "processed_qids": [],
                "skipped": True,
                "reason": "no_gated_or_no_generators",
                "wall_s": round(time.monotonic() - t0, 2),
            },
        )

    gated_pq = qdf_norm.filter(pl.col("qid").is_in(gated_qids)).sort("qid")
    ran_qids = sorted(int(q) for q in gated_pq["qid"].unique().to_list())
    q_to_sp = {int(q): [int(s) for s in sp] for q, sp in gated_pq.select("qid", "spectra").iter_rows()}

    # 1. Blind FormulaHead on gated queries ONLY
    fh_df = _score_blind_fh_for_gated(gated_pq, query_store, artifacts, device)
    fh_top2 = _fh_top2_from_df(fh_df)

    # Normalize global & per-query donor exclusions (ALL keys preserved, NEVER reduced to 1 key!)
    global_excl: set[str] = {str(k)[:14] for k in (exclude_keys_global or ()) if k}
    per_q_excl: dict[int, set[str]] = {
        int(q): {str(k)[:14] for k in ks if k}
        for q, ks in (per_qid_exclude_keys or {}).items()
        if ks
    }

    # Extract top-4 Pass-1 DB seeds (strictly excluding donor-excluded keys!) + DB output dedupe sets
    km = resolve_metric_keys(db_anc["smiles"].unique().to_list() if not db_anc.is_empty() else [], km, workers=workers)
    seed_smiles_by_qid: dict[int, list[str]] = {}
    exclude_mks_by_qid: dict[int, set[str]] = {}
    if not db_anc.is_empty():
        has_ik_db = "ik14" in db_anc.columns
        sel_db = ["qid", "smiles", "ik14"] if has_ik_db else ["qid", "smiles"]
        for row_db in (
            db_anc.filter(pl.col("qid").is_in(gated_qids))
            .sort(["qid", "p2_phys_score"], descending=[False, True], nulls_last=True)
            .select(sel_db)
            .iter_rows()
        ):
            qi = int(row_db[0])
            sm = row_db[1]
            ik_raw = str(row_db[2] or "")[:14] if has_ik_db else ""
            if sm:
                mk = str(km.get(sm, "") or "")[:14]
                if mk:
                    exclude_mks_by_qid.setdefault(qi, set()).add(mk)
                q_forbid = per_q_excl.get(qi, set())
                is_excluded_donor = (
                    (bool(mk) and (mk in global_excl or mk in q_forbid))
                    or (bool(ik_raw) and (ik_raw in global_excl or ik_raw in q_forbid))
                )
                if (
                    not is_excluded_donor
                    and len(seed_smiles_by_qid.setdefault(qi, [])) < 4
                    and sm not in seed_smiles_by_qid[qi]
                ):
                    seed_smiles_by_qid[qi].append(sm)

    gen_tel: dict = {}
    w3_parts: list[pl.DataFrame] = []

    # 2. Optional 3-way Pass-2 writers (`IsoRefine v2 + SpecGen v4 + Modular NP v2`)
    want_ir_sg = (artifacts.isorefine_v2_ckpt is not None) or (artifacts.specgen_v4_ckpt is not None)
    if want_ir_sg:
        from casmi.analogs_embed import encode_query_bags_specembed, load_specembed_checkpoint
        from casmi.v10_native.specgen_serve import (
            BlindFormulaPlanConfig,
            IsoRefineServeConfig,
            SpecGenServeConfig,
            build_specgen_acquired_from_store,
            can_reuse_specgen_acquired,
            decode_isorefine_v2_blind,
            decode_specgen_v4_blind,
            extract_isorefine_pass1_seeds,
            load_isorefine_v2_bundle,
            load_specgen_v4_bundle,
            plan_blind_formula_targets,
        )
        from casmi.writer.specgen_v4 import SpecEmbedDonorStore

        targets, plan_stats = plan_blind_formula_targets(gated_qids, fh_df, cfg=BlindFormulaPlanConfig(split_mode="iso"))
        gen_tel["plan"] = plan_stats
        if targets:
            if artifacts.specembed_v2_ckpt is None or artifacts.specuni_trunk_ckpt is None or artifacts.specgen_donor_store is None:
                raise ValueError(
                    "Live IsoRefine v2 / SpecGen v4 requires --specembed-v2-ckpt, --specuni-trunk-ckpt, and --specgen-donor-store"
                )
            se2_model, se2_meta = load_specembed_checkpoint(check_unsealed(artifacts.specembed_v2_ckpt), device)
            z_q_t, z_qids, _ = encode_query_bags_specembed(se2_model, gated_pq, query_store, device, use_fp16=force_fp16)
            z_q_np = z_q_t.float().cpu().numpy()
            q_emb_by_qid = {int(q): z_q_np[i] for i, q in enumerate(z_qids.tolist())}
            del se2_model, z_q_t
            gc.collect()
            torch.cuda.empty_cache()

            shared_trunk = None
            shared_donor_store = SpecEmbedDonorStore(check_unsealed(artifacts.specgen_donor_store))
            acq_prev = None
            mapped_prev = None
            sig_prev = None

            if artifacts.isorefine_v2_ckpt is not None:
                ir_model, shared_trunk, _ = load_isorefine_v2_bundle(
                    artifacts.isorefine_v2_ckpt.parents[2],
                    device,
                    ckpt_path=check_unsealed(artifacts.isorefine_v2_ckpt),
                    specuni_ckpt_path=check_unsealed(artifacts.specuni_trunk_ckpt),
                )
                raw_scans = [np.asarray(sp, dtype=np.int64)[: int(ir_model.config.spectra)] for sp in gated_pq["spectra"].to_list()]
                acq_prev, mapped_prev = build_specgen_acquired_from_store(
                    query_store, raw_scans, ir_model.vocab, peaks=int(ir_model.config.peaks)
                )
                spec_by_q = {int(q): mapped_prev[i] for i, q in enumerate(gated_pq["qid"].to_list())}
                valid_t = [t for t in targets if len(spec_by_q.get(t.qid, ())) > 0]
                sig_prev = type("_Sig", (), {"config": ir_model.config, "vocab": ir_model.vocab})()
                if valid_t:
                    seed_smis, seed_comps, seed_excl = extract_isorefine_pass1_seeds(
                        db_anc,
                        valid_t,
                        donor_store=shared_donor_store,
                        vocab=ir_model.vocab,
                        q_emb_by_qid=q_emb_by_qid,
                        exclude_keys=global_excl or None,
                        per_qid_exclude_keys=per_q_excl or None,
                        k_seeds=4,
                        score_col="p2_phys_score",
                        key_map=km,
                        workers=workers,
                    )
                    for t in valid_t:
                        if t.qid in exclude_mks_by_qid:
                            seed_excl.setdefault(t.qid, set()).update(exclude_mks_by_qid[t.qid])
                    ir_df, ir_stats = decode_isorefine_v2_blind(
                        ir_model,
                        shared_trunk,
                        acq_prev,
                        valid_t,
                        spec_by_q,
                        seed_smis,
                        seed_excl,
                        seed_compat_per_target=seed_comps,
                        cfg=IsoRefineServeConfig(force_fp16=force_fp16, max_written_extract=32),
                        workers=workers,
                        source_tag="isorefine_v2",
                        exclude_keys=None,  # Donor/seed masking enforced in extract_isorefine_pass1_seeds
                        key_map=km,
                    )
                    if not ir_df.is_empty():
                        w3_parts.append(ir_df)
                    gen_tel["isorefine_v2"] = ir_stats
                del ir_model
                gc.collect()
                torch.cuda.empty_cache()

            if artifacts.specgen_v4_ckpt is not None:
                sg_model, sg_trunk, donor_store, _ = load_specgen_v4_bundle(
                    artifacts.specgen_v4_ckpt.parents[2],
                    device,
                    ckpt_path=check_unsealed(artifacts.specgen_v4_ckpt),
                    donor_store_path=check_unsealed(artifacts.specgen_donor_store),
                    specuni_ckpt_path=check_unsealed(artifacts.specuni_trunk_ckpt),
                    preloaded_trunk=shared_trunk,
                    preloaded_donor_store=shared_donor_store,
                )
                if sig_prev is not None and acq_prev is not None and mapped_prev is not None and can_reuse_specgen_acquired(sig_prev, sg_model):
                    acq_sg, mapped_sg = acq_prev, mapped_prev
                else:
                    raw_scans_sg = [np.asarray(sp, dtype=np.int64)[: int(sg_model.config.spectra)] for sp in gated_pq["spectra"].to_list()]
                    acq_sg, mapped_sg = build_specgen_acquired_from_store(
                        query_store, raw_scans_sg, sg_model.vocab, peaks=int(sg_model.config.peaks)
                    )
                spec_by_q_sg = {int(q): mapped_sg[i] for i, q in enumerate(gated_pq["qid"].to_list())}
                valid_t_sg = [t for t in targets if len(spec_by_q_sg.get(t.qid, ())) > 0]
                if valid_t_sg:
                    sg_df, sg_stats = decode_specgen_v4_blind(
                        sg_model,
                        sg_trunk,
                        acq_sg,
                        donor_store,
                        valid_t_sg,
                        spec_by_q_sg,
                        q_emb_by_qid,
                        cfg=SpecGenServeConfig(force_fp16=force_fp16, max_written_extract=48, k_written_with_db=16, k_written_empty_db=48),
                        exclude_keys=global_excl or None,
                        per_qid_exclude_keys=per_q_excl or None,
                        workers=workers,
                        source_tag="specgen_v4",
                        se_model_meta=se2_meta,
                        se_ckpt_path=check_unsealed(artifacts.specembed_v2_ckpt),
                    )
                    if not sg_df.is_empty():
                        w3_parts.append(sg_df)
                    gen_tel["specgen_v4"] = sg_stats
                del sg_model, sg_trunk, donor_store
            del shared_trunk, shared_donor_store
            gc.collect()
            torch.cuda.empty_cache()

    if artifacts.modular_np_ckpt is not None:
        from casmi.generate.donor_retriever import DonorEmbeddingBank, load_donor_retriever
        from casmi.generate.modular_np import ModularNPIndex
        from casmi.v10_native.specgen_serve import ModularNPServeConfig, assemble_modular_np_v2_blind

        if artifacts.modular_np_bank is None or artifacts.data_root is None:
            raise ValueError("Live Modular NP v2 requires --modular-np-bank and --data-root")
        dbank = DonorEmbeddingBank.load(check_unsealed(artifacts.modular_np_bank))
        midx = ModularNPIndex.load_default(
            check_unsealed(artifacts.data_root),
            include_hydro_parts=False,
            v4_clean=True,
            global_exclude_keys=global_excl or None,
            allow_degraded=True,
            donor_store_dir=check_unsealed(artifacts.specgen_donor_store) if artifacts.specgen_donor_store else None,
            library_structures_path=check_unsealed(artifacts.lib_open_structures) if artifacts.lib_open_structures else None,
            db_structures_path=check_unsealed(artifacts.db_structures) if artifacts.db_structures else None,
        )
        midx.donor_bank = dbank
        ret_model = load_donor_retriever(check_unsealed(artifacts.modular_np_ckpt), device=device, use_ema=True)
        mn_df, mn_stats = assemble_modular_np_v2_blind(
            ret_model,
            dbank,
            midx,
            gated_qids,
            q_to_sp,
            query_store,
            fh_df,
            device,
            cfg=ModularNPServeConfig(max_candidates=16, force_fp16=force_fp16),
            exclude_keys=global_excl or None,
            per_qid_exclude_keys=per_q_excl or None,
            filter_outputs_by_exclude=False,  # Mask donors/parts strictly; never delete valid assembled outputs!
            workers=workers,
            source_tag="modular_np_v2",
            key_map=km,
        )
        if not mn_df.is_empty():
            w3_parts.append(mn_df)
        gen_tel["modular_np_v2"] = mn_stats
        del ret_model, dbank, midx
        gc.collect()
        torch.cuda.empty_cache()

    if w3_parts:
        from casmi.v10_native.specgen_serve import union_pass2_written_candidates

        p2_3way, u3_stats = union_pass2_written_candidates(
            w3_parts,
            max_per_qid=int(artifacts.max_3way_per_query),
            seed_exclude_by_qid=exclude_mks_by_qid,
            exclude_keys=None,  # Donor masking enforced at retrieval; never delete valid novel generated outputs
            key_map=km,
            workers=workers,
        )
        p2_3way = p2_3way.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("metric_key").cast(pl.String),
            pl.col("smiles").cast(pl.String),
            pl.col("formula").cast(pl.String),
            pl.lit(SRC_PASS2_C3, dtype=pl.String).alias("source"),
        )
        gen_tel["union_3way"] = u3_stats
    else:
        p2_3way = pl.DataFrame(
            schema={"qid": pl.Int64, "ik14": pl.String, "metric_key": pl.String, "smiles": pl.String, "formula": pl.String, "source": pl.String}
        )

    # 3. Optional SpecWorld GraphCompletionDecoder v2/v3 (`gc_v2`) + `404.6k DistillStore` donors
    if artifacts.gc_v2_ckpt is not None:
        cross_donors: dict[int, list] | None = None
        if (
            artifacts.specembed_v3_ckpt is not None
            and artifacts.specembed_v3_cache is not None
            and artifacts.lib_open_structures is not None
        ):
            cross_donors = retrieve_specembed_cross_donors_live(
                gated_pq,
                query_store,
                check_unsealed(artifacts.specembed_v3_ckpt),
                check_unsealed(artifacts.specembed_v3_cache),
                check_unsealed(artifacts.lib_open_structures),
                device,
                distill_cache_dir=check_unsealed(artifacts.distill_se3_cache) if artifacts.distill_se3_cache else None,
                exclude_keys_global=global_excl or None,
                exclude_keys_by_qid={
                    q: (exclude_mks_by_qid.get(q, set()) | per_q_excl.get(q, set()))
                    for q in gated_qids
                },
                top_k=8,
                use_fp16=force_fp16,
                return_scores=True,
            )
        gc_df, km, gc_stats = generate_graph_completion_v2_live(
            gc_ckpt=check_unsealed(artifacts.gc_v2_ckpt),
            gated_qids=gated_qids,
            queries_df=gated_pq,
            query_store=query_store,
            fh_top2_by_qid=fh_top2,
            seed_smiles_by_qid=seed_smiles_by_qid,
            exclude_mks_by_qid=exclude_mks_by_qid,
            device=device,
            empty_db_qids=empty_db_qids,
            cross_donors_by_qid=cross_donors,
            donor_exclude_keys_global=global_excl or None,
            donor_exclude_keys_by_qid=per_q_excl or None,
            key_map=km,
            cfg=GraphCompletionServeConfig(
                k_per_query=int(artifacts.gc_k_per_query),
                k_empty_db=int(artifacts.gc_k_empty_db),
            ),
            force_fp16=force_fp16,
            workers=workers,
        )
        gen_tel["gc_v2"] = gc_stats
        gc_clean = (
            gc_df.select("qid", "ik14", "metric_key", "smiles", "formula", "source")
            if not gc_df.is_empty()
            else p2_3way.head(0)
        )
    else:
        gc_clean = p2_3way.head(0)

    # Combine 3-way + gc_v2 cleanly with provenance flags
    mk_3way = {(int(q), str(mk)) for q, mk in p2_3way.select("qid", "metric_key").iter_rows()}
    mk_gcv2 = {(int(q), str(mk)) for q, mk in gc_clean.select("qid", "metric_key").iter_rows()}
    comb = (
        pl.concat([p2_3way, gc_clean], how="vertical_relaxed")
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .sort(["qid", "metric_key"])
    )
    if comb.is_empty():
        if slots_anc_out is not None and has_fwd_cols:
            slots_anc_out.append(slots_anc)
        return (
            comb,
            phys_arr,
            km,
            {
                "gate": gate_tel,
                "gen": gen_tel,
                "processed_qids": ran_qids,
                "rows": 0,
                "wall_s": round(time.monotonic() - t0, 2),
            },
        )

    q_l = comb["qid"].to_list()
    mk_l = comb["metric_key"].to_list()
    comb = comb.with_columns(
        in_3way=pl.Series([(int(q), str(m)) in mk_3way for q, m in zip(q_l, mk_l, strict=True)], dtype=pl.Boolean),
        in_gc_v2=pl.Series([(int(q), str(m)) in mk_gcv2 for q, m in zip(q_l, mk_l, strict=True)], dtype=pl.Boolean),
    ).with_columns(
        source=pl.when(pl.col("in_gc_v2") & ~pl.col("in_3way")).then(pl.lit(SRC_GC_V2)).otherwise(pl.col("source"))
    )

    # 4. Pairwise 100% RAG-free pure-physics scoring (`SpecUni v29 norag + Fwd5-LCE + Fwd6b-LCE + Fwd4.5`)
    # Score Stage-A incumbents AND Pass-2 novel candidates TOGETHER on ONE SHARED formula-aware SpecUni slate
    # per query (real formula_ids, single bag per query -> exact shared context!), and reuse frozen Stage-A
    # Latent-CE posteriors for `Fwd5`/`Fwd6b` instead of refitting CE on novel candidates!
    slots_for_anc = slots
    comb_for_fwd = comb
    su29_shared_tel: dict | None = None
    if artifacts.specuni_v29_ckpt is not None and Path(artifacts.specuni_v29_ckpt).is_file():
        g_set = set(int(q) for q in gated_qids)
        shared_parts: list[pl.DataFrame] = []
        g_stagea = pl.DataFrame(schema={"qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String})
        if not slots.is_empty():
            sl_with_sc = slots.with_columns(
                pl.col("qid").cast(pl.Int64),
                pl.Series("__b_sc", np.asarray(base_scores, dtype=np.float64)),
                (
                    pl.col("formula").cast(pl.String).fill_null("")
                    if "formula" in slots.columns
                    else pl.lit("", dtype=pl.String).alias("formula")
                ),
            )
            g_stagea = (
                sl_with_sc.filter(pl.col("qid").is_in(list(g_set)) & pl.col("smiles").is_not_null())
                .sort(["qid", "__b_sc"], descending=[False, True], nulls_last=True)
                .group_by("qid", maintain_order=True)
                .head(40)
                .select("qid", "ik14", "smiles", "formula")
                .unique(["qid", "ik14", "smiles"])
            )
            if not g_stagea.is_empty():
                shared_parts.append(g_stagea.select("qid", "smiles", "formula"))
        shared_parts.append(
            comb.select(
                pl.col("qid").cast(pl.Int64),
                pl.col("smiles").cast(pl.String),
                pl.col("formula").cast(pl.String).fill_null(""),
            )
        )
        shared_df = (
            pl.concat(shared_parts, how="vertical")
            .filter(pl.col("smiles").is_not_null() & (pl.col("smiles").str.len_bytes() > 0))
            .unique(["qid", "smiles"], keep="first", maintain_order=True)
            .sort(["qid", "smiles"])
        )
        if not shared_df.is_empty():
            su_nr_all, su_fw_all, su29_shared_tel = score_specuni_norag_smiles_live(
                check_unsealed(artifacts.specuni_v29_ckpt),
                shared_df,
                q_to_sp,
                query_store,
                device,
                force_fp16=force_fp16,
            )
            su_map_df = shared_df.select("qid", "smiles").with_columns(
                pl.Series("su29_norag", su_nr_all, dtype=pl.Float64),
                pl.Series("su29_fwd", su_fw_all, dtype=pl.Float64),
            )
            if not g_stagea.is_empty():
                su_p1_df = g_stagea.select("qid", "ik14", "smiles").join(
                    su_map_df.select("qid", "smiles", "su29_norag"),
                    on=["qid", "smiles"],
                    how="left",
                    maintain_order="left",
                ).select("qid", "ik14", "smiles", "su29_norag")
                if slots_su29_out is not None:
                    slots_su29_out.append(su_p1_df)
                drop_su = ["su29_norag"] if "su29_norag" in slots.columns else []
                slots_for_anc = (
                    (slots.drop(drop_su) if drop_su else slots)
                    .with_columns(pl.col("qid").cast(pl.Int64))
                    .join(su_p1_df, on=["qid", "ik14", "smiles"], how="left", maintain_order="left")
                )
            drop_su_c = [c for c in ("su29_norag", "su29_fwd") if c in comb.columns]
            comb_for_fwd = (
                (comb.drop(drop_su_c) if drop_su_c else comb)
                .with_columns(pl.col("qid").cast(pl.Int64))
                .join(su_map_df, on=["qid", "smiles"], how="left", maintain_order="left")
            )

    scored, phys_tel = score_pass2_pure_physics_live(
        p2_cands=comb_for_fwd,
        q_to_spectra=q_to_sp,
        spectra_store=query_store,
        fwd5_ckpt=check_unsealed(artifacts.fwd5_ckpt) if artifacts.fwd5_ckpt else None,
        fwd6_ckpt=check_unsealed(artifacts.fwd6_ckpt) if artifacts.fwd6_ckpt else None,
        fwd45_ckpt=check_unsealed(artifacts.fwd45_ckpt) if artifacts.fwd45_ckpt else None,
        specuni_ckpt=None,  # Already scored above on ONE shared incumbent+novel formula-aware slate!
        device=device,
        force_fp16=force_fp16,
        workers=workers,
        fwd5_ce_posteriors=fwd5_ce_posteriors,
        fwd6_ce_posteriors=fwd6_ce_posteriors,
    )
    if su29_shared_tel is not None:
        phys_tel.setdefault("engines", {})["su29_norag_shared_slate"] = su29_shared_tel
    scored = _attach_fh_gap(scored, fh_df)
    slots_anc2, p2_anc = anchor_pass2_pure_physics(slots_for_anc, scored)
    if slots_anc_out is not None:
        slots_anc_out.append(slots_anc2)
    if not slots_anc2.is_empty():
        phys_arr = slots_anc2["p2_phys_score"].to_numpy()

    return (
        p2_anc,
        phys_arr,
        km,
        {
            "gate": gate_tel,
            "gen": gen_tel,
            "processed_qids": ran_qids,
            "pure_physics_scoring": phys_tel,
            "n_3way_rows": p2_3way.height,
            "n_gcv2_rows": gc_clean.height,
            "n_union_rows": p2_anc.height,
            "wall_s": round(time.monotonic() - t0, 2),
        },
    )
