"""Part 2 (GPU + CPU Analysis): Stepped-CE Multi-Energy Readout for `SpecUni v29` & `E2E-v2-10xData-ZeroCE`
on `W1 EnvNP_250` (`158` stepped queries, `245/623` stepped scans `[20, 40, 60] eV`, `K=128` + `v11-Unify` Top-8).

Tests whether energy-superposition readout on stepped scans beats native stepped metadata:
  - `SpecUni v29`:
      - Full-model CE overrides (`native`, `step_e0=20`, `step_e1=40 [scalar collapse]`, `step_e2=60`, `step_nan`),
      - Head-2-only CE overrides (`h2_e0=20`, `h2_e1=40`, `h2_e2=60`, `h2_nan`) keeping Head 1 on native
        peak-level `[20, 40, 60]` superposition (shared molecule trunk & Head 1 ONCE per batch!).
  - `E2E-v2-10xData-ZeroCE`:
      - Shared `E2EStructureCache` ONCE per batch across `stock`, `step_e0=20`, `step_e1=40 [scalar]`, `step_e2=60`,
        `step_nan`, `step_low_pi`, `step_high_pi`, plus `fast_v1` stepped blend (`0.40 llonly_sig3_ppmm2 + 0.30 step_low_pi + 0.30 step_nan`).
  - Aggregates: `mean({20,40,60})`, `mean({native,20,40,60})`, `lse_norm({20,40,60}, tau=1)`,
    `qsh_nat_20_40_60(beta=8)` (candidate-permutation-invariant query-shared energy posterior),
    and `h2_mean({20,40,60})` / `h2_mean({native,20,40,60})`.

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi.batchbuf import views as bb_views  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.device import amp_dtype as device_amp_dtype  # noqa: E402
from casmi.device import require_fp32_matmul  # noqa: E402
from casmi.e2s.gpumatch import expand, segments  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.e2s.ktrain import CostTables  # noqa: E402
from casmi.forward.kinetics import peak_features as gpu_peak_features  # noqa: E402
from casmi.isoformer.data import (  # noqa: E402
    adduct_carrier_array,
    denoise_packed_spectra_with_raw_peaks,
    precompute_peak_bag_cpu,
    transfer_precomputed,
)
from casmi.isoformer.eval import (  # noqa: E402
    _build_full_ctx_selection,
    _load_compiled_scoring_bundle,
    _pack_read_batches,
)
from casmi.isoformer.fp_sidecar import FpSidecar  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.isoformer.tta import (  # noqa: E402
    E2EViewSpec,
    capture_stock_anchor,
    encode_e2e_structure,
    evaluate_e2e_ll_only_view,
    evaluate_e2e_view,
)
from casmi.omni import data as odata  # noqa: E402
from casmi.omni import evaluate as oeval  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.data import (  # noqa: E402
    FastBagPacker,
    build_gpu_mol_graph_aux,
    build_head2_frags_from_head1,
    compute_wl_for_unified_batch,
)
from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra  # noqa: E402
from casmi.specuni.eval import _build_adduct_map, _move_to_dev, build_panel_bags_meta  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import load_w1_held_panel  # noqa: E402
from casmi.v8_unify.serve_specuni import load_specuni_checkpoint  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
OUT_DIR = check_unsealed(DATA / "tmp/top8_tautomer_stepped_ce_20261203")
W1_PACKED = check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed")
W1_FP_DIR = check_unsealed(DATA / "tmp/gemini_20261125/fp_sidecars/w1")
V29_CKPT = check_unsealed(MAIN_ROOT / "runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt")
E2E_V2_CKPT = check_unsealed(MAIN_ROOT / "runs/isoformer/e2e_v2_10x_zeroce/best.pt")


def _transform_ce_tensor(ce: torch.Tensor, mode: str) -> torch.Tensor:
    """Transform `(*, MAX_CE_VALUES)` CE tensor on stepped rows (`n_finite >= 2`) ONLY."""
    out = ce.float().clone()
    finite = torch.isfinite(out) & (out > 0.0)
    n_ce = finite.sum(dim=-1)
    is_stepped = n_ce >= 2
    if not bool(is_stepped.any()):
        return ce
    if mode == "step_nan":
        return torch.where(is_stepped[..., None], torch.full_like(out, math.nan), out).to(ce.dtype)
    if mode in ("step_e0", "step_e1", "step_e2"):
        j = int(mode[-1])
        srt = torch.sort(torch.where(finite, out, math.inf), dim=-1).values
        idx = torch.clamp(torch.full_like(n_ce, j, dtype=torch.long), max=(n_ce - 1).clamp(min=0))
        picked = srt.gather(-1, idx[..., None]).squeeze(-1)
        single = torch.full_like(out, math.nan)
        single[..., 0] = torch.where(torch.isfinite(picked), picked, math.nan)
        return torch.where(is_stepped[..., None], single, out).to(ce.dtype)
    raise ValueError(f"Unknown mode={mode!r}")


def _paired_boot(rr_a: np.ndarray, rr_b: np.ndarray, n_boot: int = 5000, seed: int = 20261203) -> dict:
    diff = np.asarray(rr_a, dtype=np.float64) - np.asarray(rr_b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mrr_a": round(float(np.mean(rr_a)), 5),
        "mrr_b": round(float(np.mean(rr_b)), 5),
        "delta": round(float(np.mean(diff)), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig": bool(lo > 0.0 or hi < 0.0),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def _per_query_rr(df: pl.DataFrame, score_col: str, qids: list[int], max_rank: int = 25) -> np.ndarray:
    ranked = (
        df.select("qid", "ik14", "is_true", pl.col(score_col).cast(pl.Float64).fill_nan(None).alias("__sc"))
        .sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("rk"))
        .filter("is_true")
        .group_by("qid")
        .agg(pl.col("rk").min().alias("rk"))
    )
    rk_map = {int(q): int(r) for q, r in ranked.select("qid", "rk").iter_rows()}
    return np.array([1.0 / rk_map[q] if (q in rk_map and rk_map[q] <= max_rank) else 0.0 for q in qids], dtype=np.float64)


def _load_envnp_stepped_metadata() -> tuple[pl.DataFrame, pl.DataFrame, set[int]]:
    """Return (q_df[250], table_df[32000], stepped_qids[158]) for W1 EnvNP_250."""
    w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
    envnp_qids = set(w1.owners.filter(pl.col("pool") == "np")["qid"].to_list())

    q_df = (
        pl.read_parquet(W1_PACKED / "queries.parquet", columns=["qid", "spectra"])
        .with_columns(pl.col("qid").cast(pl.Int64))
        .filter(pl.col("qid").is_in(list(envnp_qids)))
        .sort("qid")
    )
    tab = (
        pl.read_parquet(W1_PACKED / "table.parquet", columns=["qid", "ik14", "formula", "row", "is_true", "ok"])
        .with_columns(pl.col("qid").cast(pl.Int64), pl.col("row").cast(pl.Int64))
        .filter(pl.col("qid").is_in(list(envnp_qids)) & pl.col("ok"))
    )

    st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
    stepped_qids: set[int] = set()
    for qid, sps in q_df.select("qid", "spectra").iter_rows():
        for s in sps:
            ce_r = st.ce[int(s)]
            if int(np.sum(np.isfinite(ce_r) & (ce_r > 0))) >= 2:
                stepped_qids.add(int(qid))
                break
    return q_df, tab, stepped_qids


@torch.no_grad()
def score_specuni_v29_stepped(
    q_df: pl.DataFrame,
    tab: pl.DataFrame,
    stepped_qids: set[int],
    device: torch.device,
    out_dir: Path,
) -> pl.DataFrame:
    """Shared-trunk SpecUni v29 scoring on EnvNP stepped (158q, K=128) across full-model & Head-2-only CE views."""
    cache_p = out_dir / "part2_v29_envnp_stepped.parquet"
    if cache_p.is_file():
        print(f"[Part2 v29] Loaded cached {cache_p.name}", flush=True)
        return pl.read_parquet(cache_p)

    t0 = time.monotonic()
    q_step = q_df.filter(pl.col("qid").is_in(list(stepped_qids))).sort("qid")
    t_step = tab.filter(pl.col("qid").is_in(list(stepped_qids)))

    model, _ = load_specuni_checkpoint(V29_CKPT, device)
    model.eval()
    dmode = str(getattr(model.cfg, "denoise_mode", "raw") or "raw")

    store = PackedStore(W1_PACKED / "packed")
    spectra_raw = PackedSpectra.load(W1_PACKED / "spectra")
    spectra, orig_local_idx, _ = denoise_packed_spectra(spectra_raw, DenoiseConfig.from_mode(dmode))
    adduct_map = _build_adduct_map(spectra, model.cfg.adducts)
    bags_meta = build_panel_bags_meta(q_step, t_step, spectra, id_col="qid", s_max=12)
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=model.cfg.p_max, orig_local_idx=orig_local_idx)

    # Views:
    # - Full-model CE views (both Head 1 + Head 2/3 see overridden CE): native, step_e0, step_e1, step_e2, step_nan
    # - Head-2-only CE views (Head 1 keeps native [20,40,60]; Head 2/3 sees overridden CE): h2_e0, h2_e1, h2_e2, h2_nan
    full_modes = ("native", "step_e0", "step_e1", "step_e2", "step_nan")
    h2_modes = ("h2_e0", "h2_e1", "h2_e2", "h2_nan")
    out_cols: dict[str, list] = {"qid": [], "ik14": [], "row": [], "is_true": []}
    for m in full_modes:
        out_cols[f"s_{m}"] = []
        out_cols[f"fwd_{m}"] = []
        out_cols[f"rcross_{m}"] = []
    for m in h2_modes:
        out_cols[f"s_{m}"] = []
        out_cols[f"rcross_{m}"] = []

    batch_queries = 2
    chunk_k = 32
    hits = 4
    chunks = [bags_meta[i : i + batch_queries] for i in range(0, len(bags_meta), batch_queries)]

    for ch in chunks:
        c_max = max(len(b["rows"]) for b in ch)
        raw_cpu, shape, meta_cpu = packer.pack(ch, c_max=c_max, s_max=12, perm_b=0, pin=True)
        raw_base = _move_to_dev(raw_cpu, device)
        meta_base = _move_to_dev(meta_cpu, device)

        cand_mol = meta_base["cand_mol"]
        cand_valid = meta_base["cand_valid"]
        B_q, C = cand_mol.shape
        S = int(shape.spectra)
        Q = int(shape.peaks)
        G = int(meta_base["group_bag"].shape[0])
        inst_valid = meta_base["inst_valid"]
        inst_cand = meta_base["inst_to_cand"]

        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            batch_base, physical = expand(raw_base, shape)
            if "peak_feat" not in batch_base:
                s_peaks = raw_base["s_peaks"].long()
                up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))
                up_feat = gpu_peak_features(
                    raw_base["p_mz"].double(), raw_base["p_w"].float(), up_spec, raw_base["s_pmz"].double(), s_peaks
                )
                up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
                batch_base["peak_feat"] = up_feat[physical["peak_u"].long()]

            mol_bond_adj, mol_is_hetero, mol_n_frags = build_gpu_mol_graph_aux(raw_base, shape, a_max=model.cfg.a_max)
            u_atom_cand, row_wl_u = compute_wl_for_unified_batch(
                raw_base, shape, cand_mol, cand_valid, meta_base["inst_to_bag"], inst_cand, inst_valid,
                a_max=model.cfg.a_max, f_cap=meta_base.get("wl_f_cap"), u_cap=meta_base.get("wl_u_cap"),
            )

            # Encode molecules ONCE per batch!
            mol_out = model.encode_molecules_once(
                batch_base, meta_base["physchem"], mol_bond_adj=mol_bond_adj, mol_is_hetero=mol_is_hetero
            )

            # Build grid_peak_idx & spec_batch ONCE
            spec_batch_base = {k[3:]: v for k, v in meta_base.items() if k.startswith("sb_")}
            peak_scan_local = meta_base["peak_scan_local"]
            inst_group = meta_base["inst_group"]
            gi_flat = torch.full(((G + 1) * C,), S - 1, dtype=torch.long, device=device)
            gv_flat = torch.zeros(((G + 1) * C,), dtype=torch.bool, device=device)
            slot_id = torch.where(inst_valid, inst_group.clamp(0, G) * C + inst_cand.clamp(0, C - 1), G * C)
            gi_flat.scatter_(0, slot_id, torch.where(inst_valid, torch.arange(S, device=device), S - 1))
            gv_flat.scatter_(0, slot_id, inst_valid & (inst_group < G))
            group_inst = gi_flat[: G * C].view(G, C)
            group_valid = gv_flat[: G * C].view(G, C) & meta_base["group_real"][:, None]
            s_peaks = raw_base["s_peaks"].long()
            g_npk = torch.where(meta_base["group_real"], s_peaks[meta_base["group_spec"].clamp(0, shape.uspectra - 1)], 0)
            gpeaks_cap = int(meta_base["gpeaks_cap"]) if "gpeaks_cap" in meta_base else max(int(g_npk.sum().item()), 1)
            gpeak_group, gpeak_local, gpeak_valid, _ = segments(g_npk, gpeaks_cap)
            inst_isp = torch.where(inst_valid, raw_base["i_spec"].long(), 0)
            inst_npk = torch.where(inst_valid, s_peaks[inst_isp], 0)
            inst_pstart = torch.cumsum(inst_npk, dim=0) - inst_npk
            inst_rk = group_inst[gpeak_group, :]
            gp_idx = (inst_pstart[inst_rk] + gpeak_local[:, None]).clamp(max=Q - 1)
            first_v = group_valid.float().argmax(dim=-1)
            rep_inst = group_inst[torch.arange(G, device=device), first_v]
            rep_gp = gp_idx[torch.arange(gpeaks_cap, device=device), first_v[gpeak_group]]
            s_cap = int(meta_base["bag_s_valid"].shape[1])
            bs_to_g = meta_base["bs_to_g"]
            p_spos = peak_scan_local[..., 0]
            p_loc = peak_scan_local[..., 1]
            p_has = p_spos >= 0
            b_ar = torch.arange(B_q, device=device)[:, None]
            p_gid = torch.where(p_has, bs_to_g[b_ar, p_spos.clamp(0, s_cap - 1)], -1)
            p_gid_ok = p_gid >= 0
            p_inst = group_inst[p_gid.clamp(0, G - 1)]
            p_flat = (inst_pstart[p_inst] + p_loc[:, :, None].clamp(min=0)).clamp(0, Q - 1)
            P_cur = spec_batch_base["mz"].shape[1]
            grid_peak_idx = torch.where(
                p_gid_ok[:, None, :] & cand_valid[:, :, None],
                p_flat.transpose(1, 2),
                torch.full((B_q, C, P_cur), -1, dtype=torch.long, device=device),
            )

            fwd_native = None
            frag_native = None
            batch_res: dict[str, np.ndarray] = {}

            for m in full_modes:
                if m == "native":
                    b_cur = batch_base
                    sb_cur = spec_batch_base
                else:
                    s_ce_new = _transform_ce_tensor(raw_base["s_ce"], m)
                    b_cur = dict(batch_base)
                    b_cur["ce"] = s_ce_new[physical["inst_spec"].long()]
                    sb_cur = dict(spec_batch_base)
                    sb_cur["s_ce"] = _transform_ce_tensor(spec_batch_base["s_ce"], m)
                    sb_cur["ce"] = _transform_ce_tensor(spec_batch_base["ce"], m)

                fwd_ev = model.run_head1_forward(
                    mol_out, b_cur, physical, edges=shape.edges, hits=hits, row_wl_u=row_wl_u
                )
                frag_code, frag_stat, frag_atoms = build_head2_frags_from_head1(
                    fwd_ev, raw_base, physical, grid_peak_idx, cand_mol, cand_valid,
                    a_max=model.cfg.a_max, use_real_frag_atoms=model.cfg.use_real_frag_atoms,
                )
                qp_tuple = model.encode_spectrum_once(sb_cur, bag_ion_feat=meta_base.get("bag_ion_feat"))
                out_m = model.forward_unified(
                    mol_out=mol_out,
                    spec_batch=sb_cur,
                    fwd_ev=fwd_ev,
                    cand_mol=cand_mol,
                    cand_valid=cand_valid,
                    cand_formula_id=meta_base["cand_formula_id"],
                    mol_bond_adj=mol_bond_adj,
                    mol_is_hetero=mol_is_hetero,
                    mol_n_frags=mol_n_frags,
                    frag_code=frag_code,
                    frag_stat=frag_stat,
                    frag_atoms=frag_atoms,
                    u_atom_cand=u_atom_cand,
                    inst_to_bag=meta_base["inst_to_bag"],
                    inst_to_cand=inst_cand,
                    inst_valid=inst_valid,
                    group_bag=meta_base["group_bag"],
                    group_valid=group_valid,
                    group_real=meta_base["group_real"],
                    group_inst=group_inst,
                    gpeak_group=gpeak_group,
                    gpeak_valid=gpeak_valid,
                    gp_idx=gp_idx,
                    rep_inst=rep_inst,
                    rep_gp=rep_gp,
                    grid_peak_idx=grid_peak_idx,
                    qp_precomputed=qp_tuple,
                    bag_ion_feat=meta_base.get("bag_ion_feat"),
                    ion_obs=meta_base.get("ion_obs"),
                    library=None,
                    chunk_k=chunk_k,
                )
                batch_res[f"s_{m}"] = out_m.score.float().cpu().numpy()
                batch_res[f"fwd_{m}"] = out_m.ll_fwd.float().cpu().numpy()
                batch_res[f"rcross_{m}"] = out_m.r_cross.float().cpu().numpy()
                if m == "native":
                    fwd_native = fwd_ev
                    frag_native = (frag_code, frag_stat, frag_atoms)

            # Head-2-only CE views (reusing native Head 1 + frags!)
            assert fwd_native is not None and frag_native is not None
            fc_n, fs_n, fa_n = frag_native
            for m in h2_modes:
                base_m = "step_" + m[3:]
                sb_cur = dict(spec_batch_base)
                sb_cur["s_ce"] = _transform_ce_tensor(spec_batch_base["s_ce"], base_m)
                sb_cur["ce"] = _transform_ce_tensor(spec_batch_base["ce"], base_m)
                qp_tuple = model.encode_spectrum_once(sb_cur, bag_ion_feat=meta_base.get("bag_ion_feat"))
                out_m = model.forward_unified(
                    mol_out=mol_out,
                    spec_batch=sb_cur,
                    fwd_ev=fwd_native,
                    cand_mol=cand_mol,
                    cand_valid=cand_valid,
                    cand_formula_id=meta_base["cand_formula_id"],
                    mol_bond_adj=mol_bond_adj,
                    mol_is_hetero=mol_is_hetero,
                    mol_n_frags=mol_n_frags,
                    frag_code=fc_n,
                    frag_stat=fs_n,
                    frag_atoms=fa_n,
                    u_atom_cand=u_atom_cand,
                    inst_to_bag=meta_base["inst_to_bag"],
                    inst_to_cand=inst_cand,
                    inst_valid=inst_valid,
                    group_bag=meta_base["group_bag"],
                    group_valid=group_valid,
                    group_real=meta_base["group_real"],
                    group_inst=group_inst,
                    gpeak_group=gpeak_group,
                    gpeak_valid=gpeak_valid,
                    gp_idx=gp_idx,
                    rep_inst=rep_inst,
                    rep_gp=rep_gp,
                    grid_peak_idx=grid_peak_idx,
                    qp_precomputed=qp_tuple,
                    bag_ion_feat=meta_base.get("bag_ion_feat"),
                    ion_obs=meta_base.get("ion_obs"),
                    library=None,
                    chunk_k=chunk_k,
                )
                batch_res[f"s_{m}"] = out_m.score.float().cpu().numpy()
                batch_res[f"rcross_{m}"] = out_m.r_cross.float().cpu().numpy()

        for b_i, bag in enumerate(ch):
            nc = len(bag["rows"])
            out_cols["qid"].extend([int(bag["qid"])] * nc)
            out_cols["ik14"].extend(bag["ik14"])
            out_cols["row"].extend(bag["rows"])
            out_cols["is_true"].extend(bag["is_true"])
            for k, arr in batch_res.items():
                out_cols[k].extend(arr[b_i, :nc].tolist())

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    df = pl.DataFrame(out_cols)
    df.write_parquet(cache_p)
    print(f"[Part2 v29] Scored {df.height} rows ({df['qid'].n_unique()} stepped q) in {time.monotonic()-t0:.1f}s", flush=True)
    return df


@torch.no_grad()
def score_e2e_v2_stepped(
    q_df: pl.DataFrame,
    tab: pl.DataFrame,
    stepped_qids: set[int],
    device: torch.device,
    out_dir: Path,
) -> pl.DataFrame:
    """Shared-structure E2E-v2-10xData-ZeroCE scoring on EnvNP stepped (158q, K=128, NoRAG pure-physics)."""
    cache_p = out_dir / "part2_e2ev2_envnp_stepped.parquet"
    if cache_p.is_file():
        print(f"[Part2 E2E-v2] Loaded cached {cache_p.name}", flush=True)
        return pl.read_parquet(cache_p)

    t0 = time.monotonic()
    require_fp32_matmul(device)
    model, mcfg, backbone, _ = _load_compiled_scoring_bundle(
        E2E_V2_CKPT,
        device,
        backbone_ckpt=check_unsealed(MAIN_ROOT / "runs/omni/omni-np/v5-cascade/ema_5176.pt"),
    )
    amp_dt = device_amp_dtype(device) if device.type == "cuda" else torch.float32

    loaded = oeval.load_table(W1_PACKED)
    assert not isinstance(loaded, pl.DataFrame)
    _t, _cells_all, _q_tab, store, spectra, raw_peaks, _base = loaded
    denoise_mode = str(getattr(mcfg, "denoise_mode", "raw") or "raw")
    if denoise_mode != "raw":
        spectra, _orig_loc, raw_peaks, _dn = denoise_packed_spectra_with_raw_peaks(spectra, raw_peaks, denoise_mode)

    ep = W1_PACKED / "edges.npz"
    ct = CostTables(store, spectra, ep if ep.exists() else None)
    fp_sc = FpSidecar(W1_FP_DIR)
    carrier = adduct_carrier_array(backbone) if mcfg.use_subformula_ann else None

    q_step = q_df.filter(pl.col("qid").is_in(list(stepped_qids))).sort("qid")
    sub_l = (
        tab.filter(pl.col("qid").is_in(list(stepped_qids)))
        .with_row_index("_row_id")
    )
    f_vocab = sub_l.select("formula").unique().with_row_index("_fid")
    sub_l = sub_l.join(f_vocab, on="formula", how="left", maintain_order="left")

    cands = 128
    ctx_k = int(mcfg.ctx_k)
    sub_for_chunk = sub_l.select(
        pl.col("_row_id").alias("orig_idx"),
        pl.col("qid"),
        "row",
        "ok",
        pl.col("_row_id").cast(pl.Float64).alias("_rk"),
    )
    sel = _build_full_ctx_selection(sub_for_chunk, ctx_k=ctx_k, cands=cands).with_row_index("sel_cell")
    b_spec = q_step.select("qid", "spectra").filter(pl.col("spectra").list.len() > 0)
    uq_stats = (
        sel.group_by("unit_q")
        .agg(pl.col("qid").first().alias("qid"), pl.len().alias("_nc"))
        .join(b_spec.select("qid", pl.col("spectra").list.len().alias("_ns")), on="qid", how="inner")
        .sort(["_ns", "_nc", "unit_q"])
        .with_row_index("q_compact")
    )
    sel_q = sel.select("sel_cell", "qid", "row", "unit_q").join(
        uq_stats.select("unit_q", "q_compact"), on="unit_q", how="inner"
    )
    terms = sel_q.join(b_spec, on="qid", how="inner").explode("spectra", empty_as_null=False)
    cells = odata.QueryCells.of_terms(
        terms["sel_cell"].to_numpy(), terms["q_compact"].to_numpy(), terms["row"].to_numpy(), terms["spectra"].to_numpy()
    )
    row_meta = sel.select("sel_cell", "orig_idx").join(
        sub_l.select(pl.col("_row_id").alias("orig_idx"), pl.col("_fid").cast(pl.Int64)),
        on="orig_idx",
        how="left",
        maintain_order="left",
    )
    cell_fid = row_meta["_fid"].fill_null(-1).to_numpy().astype(np.int64)

    rs = odata.QueryReadSet("envnp_step", store, spectra, cells, cands=cands)
    shapes, bucket = _pack_read_batches(rs, ct, cands=cands, max_units=1, eval_pairs=750_000, n_buckets=3)
    colls = [odata.QueryReadCollator(store, spectra, sh, raw_peaks=raw_peaks) for sh in shapes]
    layouts = [sh.layout()[0] for sh in shapes]

    view_specs = [
        E2EViewSpec(name="stock"),
        E2EViewSpec(name="step_e0", ce_mode="step_idx", ce_value=0.0),
        E2EViewSpec(name="step_e1", ce_mode="step_idx", ce_value=1.0),
        E2EViewSpec(name="step_e2", ce_mode="step_idx", ce_value=2.0),
        E2EViewSpec(name="step_nan", ce_mode="step_nan"),
        E2EViewSpec(name="step_low_pi", ce_mode="step_low_pi"),
        E2EViewSpec(name="step_high_pi", ce_mode="step_high_pi"),
    ]
    ll_spec = E2EViewSpec(name="llonly_sig3_ppmm2", delta_ppm=-2.0, sigma_scale=3.0)
    all_names = [v.name for v in view_specs] + [ll_spec.name]

    n_total = sub_l.height
    out_scores = {vn: np.full(n_total, np.nan, dtype=np.float32) for vn in all_names}
    out_ll = {vn: np.full(n_total, np.nan, dtype=np.float32) for vn in ("stock", "step_e0", "step_e1", "step_e2", "step_nan")}
    sel_orig = sel["orig_idx"].to_numpy()
    sel_pri = sel["is_primary"].to_numpy()
    hits = 32
    p_max_eval = 256

    for bi in range(len(rs.ends)):
        bk = int(bucket[bi])
        collated = colls[bk](rs, bi, include_physical_slots=True, include_mols=True)
        buf_cpu = collated["buf"]
        pre_cpu = precompute_peak_bag_cpu(
            buf_cpu,
            shapes[bk],
            p_max=p_max_eval,
            s_max=mcfg.s_max,
            peak_dropout=0.0,
            compute_ann=mcfg.use_subformula_ann,
            adduct_carrier=carrier,
            layout=layouts[bk],
            fp_sidecar=fp_sc,
            mol_rows=collated.get("mols"),
        )
        buf = buf_cpu.to(device, non_blocking=True)
        pre = transfer_precomputed(pre_cpu, device)
        sh = shapes[bk]
        v = bb_views(buf, layouts[bk])
        cids, gpos = rs.cells_of(bi)
        B_q = sh.units * sh.members
        fid_grid = np.full((B_q * cands,), -1, dtype=np.int64)
        fid_grid[gpos] = cell_fid[cids]
        fid_t = torch.from_numpy(fid_grid.reshape(B_q, cands)).to(device, non_blocking=True)

        with torch.autocast(device.type, dtype=amp_dt, enabled=device.type == "cuda"):
            scache = encode_e2e_structure(backbone, model, v, sh, pre=pre, cand_formula_id=fid_t)
            res_stock, bb_stock = evaluate_e2e_view(
                backbone, model, scache, sh, hits, pre, view_specs[0],
                p_max=p_max_eval, library_features=None, route_plan=None, return_backbone_ll=True,
            )
            assert bb_stock is not None
            anchor = capture_stock_anchor(model, scache, bb_stock, res_stock, sh, pre, p_max=p_max_eval)
            del bb_stock

            views_out = {"stock": res_stock}
            for vs in view_specs[1:]:
                res_v, _ = evaluate_e2e_view(
                    backbone, model, scache, sh, hits, pre, vs,
                    p_max=p_max_eval, library_features=None, route_plan=None, return_backbone_ll=False,
                )
                views_out[vs.name] = res_v
            ll_sc, _ = evaluate_e2e_ll_only_view(backbone, scache, anchor, sh, hits, ll_spec)

        # Scatter primary cell scores back to sub_l
        pri_mask = sel_pri[cids]
        cids_p = cids[pri_mask]
        gpos_p = gpos[pri_mask]
        orig_p = sel_orig[cids_p]
        for vn, res_v in views_out.items():
            sc_flat = res_v.score.float().reshape(-1).cpu().numpy()
            out_scores[vn][orig_p] = sc_flat[gpos_p]
            if vn in out_ll:
                ll_flat = res_v.ll_weighted.float().reshape(-1).cpu().numpy()
                out_ll[vn][orig_p] = ll_flat[gpos_p]
        out_scores[ll_spec.name][orig_p] = ll_sc.float().reshape(-1).cpu().numpy()[gpos_p]

    del model, backbone
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cols = {
        "qid": sub_l["qid"],
        "ik14": sub_l["ik14"],
        "row": sub_l["row"],
        "is_true": sub_l["is_true"],
    }
    for vn, arr in out_scores.items():
        cols[f"s_{vn}"] = pl.Series(f"s_{vn}", arr, dtype=pl.Float64)
    for vn, arr in out_ll.items():
        cols[f"ll_{vn}"] = pl.Series(f"ll_{vn}", arr, dtype=pl.Float64)
    df = pl.DataFrame(cols)
    df.write_parquet(cache_p)
    print(f"[Part2 E2E-v2] Scored {df.height} rows ({df['qid'].n_unique()} stepped q) in {time.monotonic()-t0:.1f}s", flush=True)
    return df


def _eval_aggregates_on_stepped(
    df: pl.DataFrame,
    *,
    native_col: str,
    e_cols: tuple[str, str, str],
    extra_cols: dict[str, str],
    top8_df: pl.DataFrame | None,
) -> dict:
    """Evaluate native vs scalar_40 vs {20,40,60} avg/lse/qsh on K=128 and Top-8."""
    qids = sorted(df["qid"].unique().to_list())
    e0, e1, e2 = e_cols

    # Compute candidate-level aggregates
    s_nat = df[native_col].to_numpy()
    s0 = df[e0].to_numpy()
    s1 = df[e1].to_numpy()
    s2 = df[e2].to_numpy()
    stack3 = np.stack([s0, s1, s2], axis=1)
    stack4 = np.stack([s_nat, s0, s1, s2], axis=1)

    def _lse_norm(mat: np.ndarray, tau: float = 1.0) -> np.ndarray:
        x = mat / tau
        m = np.nanmax(x, axis=1, keepdims=True)
        return (tau * (m[:, 0] + np.log(np.nanmean(np.exp(x - m), axis=1)))).astype(np.float64)

    # Query-shared Bayesian energy posterior over {native, 20, 40, 60} (candidate-permutation-invariant!)
    def _qsh_mix(mat: np.ndarray, q_arr: np.ndarray, beta: float = 8.0, p_nat: float = 0.25) -> np.ndarray:
        out = np.full(len(q_arr), np.nan, dtype=np.float64)
        M = mat.shape[1]
        prior = np.full(M, (1.0 - p_nat) / max(1, M - 1), dtype=np.float64)
        prior[0] = p_nat
        log_pr = np.log(np.clip(prior, 1e-8, 1.0))
        for q in np.unique(q_arr):
            idx = np.where(q_arr == q)[0]
            sub = mat[idx]  # (K, M)
            # Per-energy query evidence = LSE_c(sub[:, m]) - mean_m
            ev = np.array([
                float(np.nanmax(sub[:, m]) + np.log(np.nanmean(np.exp(sub[:, m] - np.nanmax(sub[:, m])))))
                for m in range(M)
            ])
            ev = ev - np.mean(ev)
            logits = log_pr + beta * ev
            logits = logits - np.max(logits)
            w = np.exp(logits)
            w = w / np.sum(w)
            out[idx] = sub @ w
        return out

    q_arr = df["qid"].to_numpy()
    work = df.select("qid", "ik14", "is_true").with_columns(
        pl.Series("native", s_nat),
        pl.Series("ce_20", s0),
        pl.Series("scalar_40", s1),
        pl.Series("ce_60", s2),
        pl.Series("mean_20_40_60", np.nanmean(stack3, axis=1)),
        pl.Series("mean_nat_20_40_60", np.nanmean(stack4, axis=1)),
        pl.Series("lse_norm_20_40_60", _lse_norm(stack3, 1.0)),
        pl.Series("lse_norm_nat_20_40_60", _lse_norm(stack4, 1.0)),
        pl.Series("qsh_nat_20_40_60_b8", _qsh_mix(stack4, q_arr, beta=8.0, p_nat=0.25)),
        pl.Series("qsh_nat50_20_40_60_b8", _qsh_mix(stack4, q_arr, beta=8.0, p_nat=0.50)),
    )
    for k, col in extra_cols.items():
        work = work.with_columns(pl.Series(k, df[col].to_numpy()))

    # Add special combined views if available
    if "h2_e0" in extra_cols and "h2_e1" in extra_cols and "h2_e2" in extra_cols:
        h2_3 = np.stack([df[extra_cols["h2_e0"]].to_numpy(), df[extra_cols["h2_e1"]].to_numpy(), df[extra_cols["h2_e2"]].to_numpy()], axis=1)
        h2_4 = np.stack([s_nat, h2_3[:, 0], h2_3[:, 1], h2_3[:, 2]], axis=1)
        work = work.with_columns(
            pl.Series("h2_mean_20_40_60", np.nanmean(h2_3, axis=1)),
            pl.Series("h2_mean_nat_20_40_60", np.nanmean(h2_4, axis=1)),
        )
    if "step_low_pi" in extra_cols and "step_nan" in extra_cols and "llonly_sig3_ppmm2" in extra_cols:
        fast_v1 = (
            0.40 * df[extra_cols["llonly_sig3_ppmm2"]].to_numpy()
            + 0.30 * df[extra_cols["step_low_pi"]].to_numpy()
            + 0.30 * df[extra_cols["step_nan"]].to_numpy()
        )
        work = work.with_columns(pl.Series("e2e_fast_v1_stepped", fast_v1))

    eval_cols = [c for c in work.columns if c not in ("qid", "ik14", "is_true")]
    res: dict = {"k128": {}, "top8": {}}

    rr_nat = _per_query_rr(work, "native", qids, max_rank=25)
    res["k128"]["native"] = {"mrr25": round(float(np.mean(rr_nat)), 5)}
    for c in eval_cols:
        if c == "native":
            continue
        rr_c = _per_query_rr(work, c, qids, max_rank=25)
        res["k128"][c] = _paired_boot(rr_c, rr_nat)

    if top8_df is not None:
        t8_work = top8_df.select("qid", "ik14").join(work, on=["qid", "ik14"], how="inner")
        q8 = sorted(t8_work["qid"].unique().to_list())
        rr_nat8 = _per_query_rr(t8_work, "native", q8, max_rank=8)
        res["top8"]["native"] = {"mrr8": round(float(np.mean(rr_nat8)), 5), "n_q": len(q8)}
        for c in eval_cols:
            if c == "native":
                continue
            rr_c8 = _per_query_rr(t8_work, c, q8, max_rank=8)
            res["top8"][c] = _paired_boot(rr_c8, rr_nat8)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--e2e-only", action="store_true", help="Load cached v29 parquet and run only E2E-v2 on GPU.")
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_fp16()
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(False)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.monotonic()
    with Scope() as scope:
        q_df, tab, stepped_qids = _load_envnp_stepped_metadata()
        print(f"[Part2] W1 EnvNP_250: {len(stepped_qids)}/250 stepped queries", flush=True)

        v29_df = score_specuni_v29_stepped(q_df, tab, stepped_qids, device, out_dir)
        e2e_df = score_e2e_v2_stepped(q_df, tab, stepped_qids, device, out_dir)

        top8_p = out_dir / "w1_envnp_top8.parquet"
        top8_df = pl.read_parquet(top8_p) if top8_p.is_file() else None

        rep_v29_full = _eval_aggregates_on_stepped(
            v29_df,
            native_col="s_native",
            e_cols=("s_step_e0", "s_step_e1", "s_step_e2"),
            extra_cols={
                "step_nan": "s_step_nan",
                "h2_e0": "s_h2_e0",
                "h2_e1": "s_h2_e1",
                "h2_e2": "s_h2_e2",
                "h2_nan": "s_h2_nan",
            },
            top8_df=top8_df,
        )
        rep_v29_head1 = _eval_aggregates_on_stepped(
            v29_df,
            native_col="fwd_native",
            e_cols=("fwd_step_e0", "fwd_step_e1", "fwd_step_e2"),
            extra_cols={"step_nan": "fwd_step_nan"},
            top8_df=top8_df,
        )
        rep_v29_head2 = _eval_aggregates_on_stepped(
            v29_df,
            native_col="rcross_native",
            e_cols=("rcross_step_e0", "rcross_step_e1", "rcross_step_e2"),
            extra_cols={
                "step_nan": "rcross_step_nan",
                "h2_e0": "rcross_h2_e0",
                "h2_e1": "rcross_h2_e1",
                "h2_e2": "rcross_h2_e2",
                "h2_nan": "rcross_h2_nan",
            },
            top8_df=top8_df,
        )
        rep_e2e_full = _eval_aggregates_on_stepped(
            e2e_df,
            native_col="s_stock",
            e_cols=("s_step_e0", "s_step_e1", "s_step_e2"),
            extra_cols={
                "step_nan": "s_step_nan",
                "step_low_pi": "s_step_low_pi",
                "step_high_pi": "s_step_high_pi",
                "llonly_sig3_ppmm2": "s_llonly_sig3_ppmm2",
            },
            top8_df=top8_df,
        )
        rep_e2e_ll = _eval_aggregates_on_stepped(
            e2e_df,
            native_col="ll_stock",
            e_cols=("ll_step_e0", "ll_step_e1", "ll_step_e2"),
            extra_cols={"step_nan": "ll_step_nan"},
            top8_df=top8_df,
        )

    peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    report = {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_vram,
        "usage": scope.report(),
        "n_stepped_queries": len(stepped_qids),
        "specuni_v29_full": rep_v29_full,
        "specuni_v29_head1": rep_v29_head1,
        "specuni_v29_head2_rcross": rep_v29_head2,
        "e2e_v2_full": rep_e2e_full,
        "e2e_v2_ll": rep_e2e_ll,
    }
    (out_dir / "part2_stepped_ce_report.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== PART 2 STEPPED-CE SUMMARY (n=158 stepped EnvNP, wall={report['wall_s']}s, peak_vram={peak_vram} GiB) ===", flush=True)
    for tag, rep in [
        ("SpecUni v29 FULL", rep_v29_full),
        ("SpecUni v29 HEAD1 (ll_fwd)", rep_v29_head1),
        ("SpecUni v29 HEAD2 (r_cross)", rep_v29_head2),
        ("E2E-v2 FULL (NoRAG)", rep_e2e_full),
        ("E2E-v2 Omni LL", rep_e2e_ll),
    ]:
        k128 = rep["k128"]
        print(f"\n--- {tag} (K=128 native MRR@25 = {k128['native']['mrr25']:.5f}) ---", flush=True)
        for k, v in k128.items():
            if k == "native":
                continue
            star = "*" if v["sig"] else " "
            print(f"  {k:24s}: {v['mrr_a']:.5f} ({v['delta']:+.5f}{star} {v['ci95']}, W/L={v['wins']}/{v['losses']})", flush=True)
        if rep["top8"]:
            t8 = rep["top8"]
            print(f"  [Top-8 native MRR@8 = {t8['native']['mrr8']:.5f}]", flush=True)
            for k in ("scalar_40", "mean_20_40_60", "mean_nat_20_40_60", "h2_mean_20_40_60", "h2_mean_nat_20_40_60", "qsh_nat_20_40_60_b8", "step_nan", "e2e_fast_v1_stepped"):
                if k in t8:
                    v = t8[k]
                    star = "*" if v["sig"] else " "
                    print(f"    {k:22s}: {v['mrr_a']:.5f} ({v['delta']:+.5f}{star} {v['ci95']})", flush=True)


if __name__ == "__main__":
    main()
