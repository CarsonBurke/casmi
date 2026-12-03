"""Leak-safe evaluation & reporting for IsoFormer on `np500` (+ `table_perm`) and `data/e2s/omni/w1`.

Commands:
    python -m casmi.isoformer.eval score-table --ckpt runs/isoformer/stage1-1a/ema_best.pt \
        --table data/tmp/verifier_20261122/np500/table --out data/tmp/gemini_20261124/stage1/1a_np500.parquet \
        --pool db --mode full
    python -m casmi.isoformer.eval score-table --ckpt runs/isoformer/stage1-1b/ema_best.pt \
        --table data/tmp/verifier_20261122/np500/table --out data/tmp/gemini_20261124/stage1/1b_np500_k64.parquet \
        --pool db --mode topk --proposal data/tmp/verifier_20261122/np500/table/scores/kin2.parquet --topk 64
    python -m casmi.isoformer.eval report-np500 --scores 1a_np500.parquet --perm 1a_np500_perm.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt
from casmi.batchbuf import views
from casmi.cache import release_random
from casmi.cuda_graph import use_expandable_segments
from casmi.device import amp_dtype as device_amp_dtype
from casmi.device import require_fp32_matmul
from casmi.e2s.kpack import canonical
from casmi.e2s.ktrain import CostTables
from casmi.isoformer.backbone import backbone_trainable_parameters, extract_backbone, load_frozen_omni
from casmi.isoformer.checkpoints import load_checkpoint, require_frozen_backbone
from casmi.isoformer.data import (
    KMINE2,
    ROOT,
    PrecomputedBagCPU,
    adduct_carrier_array,
    build_peak_bag,
    denoise_packed_spectra_with_raw_peaks,
    precompute_peak_bag_cpu,
    transfer_precomputed,
)
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.metric import grouped_rr
from casmi.omni import data as odata
from casmi.omni import evaluate as oeval
from casmi.omni.contracts import OmniShape
from casmi.omni.model import OmniModel
from casmi.receipt import file_digest

NP500 = ROOT / "data/tmp/verifier_20261122/np500"
W1 = ROOT / "data/e2s/omni/w1"
FIXED_CONTEXT_MODES = ("fixed-ctx", "fixed-formula-ctx")


def _load_axial(ck: Mapping, device: torch.device) -> tuple[IsoFormer, IsoFormerConfig]:
    mcfg = IsoFormerConfig(**ck["model_config"])
    model = IsoFormer(mcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, mcfg


def _backbone_path(ck: Mapping) -> Path:
    return ROOT / Path(ck["backbone_ckpt"])


def load_isoformer(ckpt_path: Path, device: torch.device, *,
                   frozen_only: bool = False) -> tuple[IsoFormer, IsoFormerConfig, Path]:
    """Load the axial model and its base checkpoint path for callers that only inspect the axial model."""
    ck = load_checkpoint(ckpt_path)
    if frozen_only:
        require_frozen_backbone(ck, ckpt_path)
    model, cfg = _load_axial(ck, device)
    return model, cfg, _backbone_path(ck)


def load_scoring_models(
    ckpt_path: Path,
    device: torch.device,
    *,
    backbone_ckpt: Path | None = None,
) -> tuple[IsoFormer, IsoFormerConfig, OmniModel]:
    """Load the axial and kinetic weights as a matched pair, including the trained Omni overlay."""
    ck = load_checkpoint(ckpt_path)
    base_path = backbone_ckpt if backbone_ckpt is not None else _backbone_path(ck)
    backbone = _load_scoring_backbone(ck, ckpt_path, base_path, device)
    model, cfg = _load_axial(ck, device)
    return model, cfg, backbone


def _load_scoring_backbone(ck: Mapping, ckpt_path: Path, base_path: Path, device: torch.device) -> OmniModel:
    train = ck.get("train_config", {})
    mode = train.get("unfreeze_backbone_mode", "none")
    energy_pathways = train.get("fragment_energy_pathways", False)
    if energy_pathways and (mode != "full" or not train.get("native_gen_physics", False)):
        raise ValueError(f"{ckpt_path}: native physics export requires a complete learned backbone overlay")
    overlay = ck.get("backbone_state")
    digest = ck.get("backbone_sha256")
    if mode != "none" and (not isinstance(overlay, Mapping) or not overlay or digest is None):
        raise ValueError(f"{ckpt_path}: unfrozen checkpoint lacks its backbone overlay or base digest")
    if mode == "none" and overlay is not None:
        raise ValueError(f"{ckpt_path}: frozen checkpoint unexpectedly contains a backbone overlay")
    if digest is not None and (not isinstance(digest, str) or file_digest(base_path)["sha256"] != digest):
        raise ValueError(f"{ckpt_path}: backbone checkpoint digest differs from the trained base: {base_path}")

    if overlay is None:
        backbone = load_frozen_omni(base_path, device)
    else:
        kws = {"fragment_energy_pathways": True} if energy_pathways else {}
        backbone = load_frozen_omni(base_path, torch.device("cpu"), **kws)
        params = dict(backbone_trainable_parameters(backbone, mode))
        if params.keys() != overlay.keys():
            raise ValueError(f"{ckpt_path}: backbone overlay has different parameter names from mode {mode}")
        for name, param in params.items():
            value = overlay[name]
            if not isinstance(value, torch.Tensor) or value.shape != param.shape or value.dtype != param.dtype:
                raise ValueError(f"{ckpt_path}: incompatible backbone overlay tensor for {name}")
            if not torch.isfinite(value).all():
                raise ValueError(f"{ckpt_path}: nonfinite backbone overlay tensor for {name}")
            param.copy_(value)
        backbone.to(device)

    return backbone


def _pack_read_batches(
    rs: odata.QueryReadSet,
    ct: CostTables,
    cands: int,
    *,
    max_units: int = 2,
    eval_pairs: int = 1_500_000,
    max_inst: int = 4096,
    n_buckets: int = 3,
    edge_counts: np.ndarray | None = None,
) -> tuple[tuple[OmniShape, ...], np.ndarray]:
    """Pack `QueryReadSet` units into batches of at most `max_units` and return tight bucketed `(shapes, bucket_id)`.

    Bucketing batches into `n_buckets` tight `OmniShape`s (by per-batch instance/edge volume) eliminates 5-10x padding
    waste on small 1-3 scan queries while keeping exact `QueryReadSet` unit ordering. Capping `max_inst` isolates
    50-106 scan monster queries into 1-unit batches, cutting peak eval VRAM from ~15 GiB to ~8.5 GiB.
    """
    pairs_per_inst = ct.frags[rs.i_mol].astype(np.int64)
    unit_pairs = np.add.reduceat(pairs_per_inst, rs.item_off[:-1]) if len(rs) else np.zeros(0, np.int64)
    unit_inst = np.diff(rs.item_off).astype(np.int64) if len(rs) else np.zeros(0, np.int64)

    ends = []
    cur_u = 0
    cur_p = 0
    cur_i = 0
    for u_idx in range(len(rs)):
        p_u = int(unit_pairs[u_idx])
        i_u = int(unit_inst[u_idx])
        if cur_u > 0 and (cur_u >= max_units or cur_p + p_u > eval_pairs or cur_i + i_u > max_inst):
            ends.append(u_idx)
            cur_u = 0
            cur_p = 0
            cur_i = 0
        cur_u += 1
        cur_p += p_u
        cur_i += i_u
    if len(rs):
        ends.append(len(rs))
    rs.ends = np.asarray(ends, np.int64)

    row_len, chunk_len = 256, 256
    n_batches = len(ends)
    if n_batches == 0:
        raise ValueError("_pack_read_batches produced 0 batches")
    starts = np.r_[0, rs.ends[:-1]]
    inst_starts = rs.item_off[starts]
    inst_ends = rs.item_off[rs.ends]
    all_peaks = ct.npk[rs.i_spec].astype(np.int64)
    all_edges = edge_counts
    if all_edges is None:
        all_edges = ct.inst(rs.i_mol, rs.i_spec)[:, 4].astype(np.int64) if ct.keys is not None else all_peaks * 16
    all_forms = ct.formulas[rs.i_mol].astype(np.int64)
    all_frags = ct.frags[rs.i_mol].astype(np.int64)

    def _inst_sum(arr: np.ndarray) -> np.ndarray:
        cs = np.r_[0, np.cumsum(arr, dtype=np.int64)]
        return cs[inst_ends] - cs[inst_starts]

    b_inst = (inst_ends - inst_starts).astype(np.int64)
    b_item_rows = _inst_sum(all_forms)
    b_pairs = _inst_sum(all_frags)
    b_peaks = _inst_sum(all_peaks)
    b_edges = _inst_sum(all_edges)

    c_starts = rs.u_off[starts]
    c_ends = rs.u_off[rs.ends]
    m_atoms = ct.atoms[rs.row].astype(np.int64)
    m_bonds = ct.mol[rs.row, 3].astype(np.int64)
    m_codes = m_atoms * m_atoms
    m_frags = ct.frags[rs.row].astype(np.int64)
    m_forms = ct.formulas[rs.row].astype(np.int64)

    def _cell_sum(arr: np.ndarray) -> np.ndarray:
        cs = np.r_[0, np.cumsum(arr, dtype=np.int64)]
        return cs[c_ends] - cs[c_starts]

    b_mols = (c_ends - c_starts).astype(np.int64)
    b_atoms = _cell_sum(m_atoms)
    b_bonds = _cell_sum(m_bonds)
    b_codes = _cell_sum(m_codes)
    b_frags = _cell_sum(m_frags)
    b_forms = _cell_sum(m_forms)
    b_tok = _cell_sum(m_atoms + 1)
    b_rows = np.ceil(b_tok / (row_len * 0.65)).astype(np.int64) + 8
    b_chunks = _cell_sum((m_frags + chunk_len - 1) // chunk_len) + 4

    u_n_spec = rs.cell_k[rs.u_off[:-1]].astype(np.int64)
    u_first_inst = rs.item_off[:-1]
    u_peak_sum = np.array(
        [int(ct.npk[rs.i_spec[int(fi) : int(fi + ns)]].sum()) for fi, ns in zip(u_first_inst, u_n_spec, strict=True)],
        dtype=np.int64,
    )
    cs_sp = np.r_[0, np.cumsum(u_n_spec)]
    cs_up = np.r_[0, np.cumsum(u_peak_sum)]
    b_queries = (rs.ends - starts).astype(np.int64)
    b_uspec = cs_sp[rs.ends] - cs_sp[starts]
    b_upeaks = cs_up[rs.ends] - cs_up[starts]

    # Assign each batch to a tight quantile bucket by combined cost (edges + 20 * inst + 2 * pairs)
    eff_k = min(max(1, n_buckets), n_batches)
    if eff_k == 1 or n_batches < 16:
        bucket = np.zeros(n_batches, dtype=np.int64)
    else:
        score_cost = b_edges + 20 * b_inst + 2 * b_pairs
        qs = np.linspace(0.0, 1.0, eff_k + 1)[1:-1]
        # Bias splits toward smaller buckets (e.g., 55% / 88% for k=3) so the vast majority of small batches stay tiny
        if eff_k == 3:
            qs = np.array([0.55, 0.88])
        cuts = np.unique(np.quantile(score_cost, qs))
        bucket = np.searchsorted(cuts, score_cost, side="right").astype(np.int64)

    shapes: list[OmniShape] = []
    uniq_b = np.unique(bucket)
    remap = np.zeros(int(uniq_b.max()) + 1, dtype=np.int64)
    for new_id, old_id in enumerate(uniq_b):
        remap[old_id] = new_id
        m = bucket == old_id
        caps = {
            "mols": max(int(b_mols[m].max()), 1),
            "tokens": max(int((b_atoms[m] + b_mols[m]).max()), 1),
            "bonds": max(int(b_bonds[m].max()), 1),
            "codes": max(int(b_codes[m].max()), 1),
            "frags": max(int(b_frags[m].max()), 1),
            "formulas": max(int(b_forms[m].max()), 1),
            "uspectra": max(int(b_uspec[m].max()), 1),
            "upeaks": max(int(b_upeaks[m].max()), 1),
            "spectra": max(int(b_inst[m].max()) + 1, 2),
            "item_rows": max(int(b_item_rows[m].max()) + 1, 2),
            "pairs": max(int(b_pairs[m].max()), 1),
            "peaks": max(int(b_peaks[m].max()), 1),
            "edges": max(int(b_edges[m].max()), 1),
        }
        sh = OmniShape.from_caps(caps, row_len, chunk_len, units=max_units, cands=cands, members=1)
        rows = max(sh.rows, int(b_rows[m].max()))
        chunks = max(sh.chunks, int(b_chunks[m].max()))
        sh = OmniShape(
            **{
                **sh.__dict__,
                "rows": rows,
                "atoms": rows * row_len,
                "codes": rows * row_len * row_len,
                "chunks": chunks,
                "frags": chunks * chunk_len,
                "queries": max(int(b_queries[m].max()), 1),
                "raw_peaks": True,
                "drop": False,
                "weighted": False,
            }
        )
        shapes.append(canonical(sh))
    return tuple(shapes), remap[bucket]


def _build_full_ctx_selection(df: pl.DataFrame, ctx_k: int = 32, cands: int = 64,
                              *, by_formula: bool = False) -> pl.DataFrame:
    """Chunk scorable rows by query, or by query and formula, with repeated context.

    Returns a DataFrame with columns `(orig_idx, qid, row, unit_q, is_primary)` where:
    - Chunk 0 holds `[ctx + first (cands - ctx_k) tail]` with `is_primary = True` for all rows.
    - Chunk `j >= 1` holds `[ctx + next (cands - ctx_k) tail]` with `is_primary = True` ONLY for tail rows.
    Every `ok` row has `is_primary == True` in exactly one chunk. If `ctx_anchor` is present, `_rk` must put
    exactly the frozen anchors first, and the returned selection marks them in every chunk.
    """
    group = ["qid", "formula"] if by_formula else ["qid"]
    ok_df = df.filter(pl.col("ok")).sort(*group, "_rk")
    qids = ok_df["qid"].to_numpy()
    orig = ok_df["orig_idx"].to_numpy()
    rows = ok_df["row"].to_numpy()
    fixed = "ctx_anchor" in ok_df.columns
    anchor = ok_df["ctx_anchor"].to_numpy() if fixed else None

    starts_mask = np.ones(len(qids), dtype=bool)
    starts_mask[1:] = qids[1:] != qids[:-1]
    if by_formula:
        formulas = ok_df["formula"].to_numpy()
        starts_mask[1:] |= formulas[1:] != formulas[:-1]
    starts = np.flatnonzero(starts_mask)
    ends = np.r_[starts[1:], len(qids)] if len(starts) else starts

    out_orig: list[np.ndarray] = []
    out_qid: list[np.ndarray] = []
    out_row: list[np.ndarray] = []
    out_uq: list[np.ndarray] = []
    out_pri: list[np.ndarray] = []
    out_ctx: list[np.ndarray] = []
    uq_counter = 0

    for s, e in zip(starts, ends, strict=True):
        n = int(e - s)
        q = int(qids[s])
        if n <= cands:
            out_orig.append(orig[s:e])
            out_qid.append(np.full(n, q, dtype=qids.dtype))
            out_row.append(rows[s:e])
            out_uq.append(np.full(n, uq_counter, dtype=np.int64))
            out_pri.append(np.ones(n, dtype=bool))
            if fixed:
                out_ctx.append(anchor[s:e])
            uq_counter += 1
            continue
        count = int(anchor[s:e].sum()) if fixed else ctx_k
        tail_step = cands - count
        if tail_step < 1:
            raise ValueError("chunked candidate lists require at least one slot beyond their context anchors")
        ctx_o = orig[s : s + count]
        ctx_r = rows[s : s + count]
        pos = s + count
        first_chunk = True
        while pos < e:
            t_end = min(pos + tail_step, e)
            nt = int(t_end - pos)
            tot = count + nt
            out_orig.append(np.concatenate([ctx_o, orig[pos:t_end]]))
            out_qid.append(np.full(tot, q, dtype=qids.dtype))
            out_row.append(np.concatenate([ctx_r, rows[pos:t_end]]))
            out_uq.append(np.full(tot, uq_counter, dtype=np.int64))
            pri = np.ones(tot, dtype=bool)
            if not first_chunk:
                pri[:count] = False
            out_pri.append(pri)
            if fixed:
                out_ctx.append(np.arange(tot) < count)
            uq_counter += 1
            first_chunk = False
            pos = t_end

    if not out_orig:
        schema = {"orig_idx": pl.UInt32, "qid": df.schema["qid"], "row": df.schema["row"], "unit_q": pl.Int64,
                  "is_primary": pl.Boolean}
        if fixed:
            schema["ctx_anchor"] = pl.Boolean
        return pl.DataFrame(schema=schema)
    result = pl.DataFrame(
        {
            "orig_idx": np.concatenate(out_orig),
            "qid": np.concatenate(out_qid),
            "row": np.concatenate(out_row),
            "unit_q": np.concatenate(out_uq),
            "is_primary": np.concatenate(out_pri),
        }
    )
    return result.with_columns(ctx_anchor=pl.Series(np.concatenate(out_ctx))) if fixed else result


def _select_fixed_context(df: pl.DataFrame, anchors: pl.DataFrame, ctx_k: int = 32, cands: int = 64,
                          *, by_formula: bool = False) -> pl.DataFrame:
    """Order candidate groups around frozen, evidence-ranked anchors shared by every chunk."""
    keys = ["qid", "ik14"]
    if not 0 <= ctx_k < cands:
        raise ValueError("fixed context must leave room for candidate tails")
    group = ["qid", "formula"] if by_formula else ["qid"]
    ranked = anchors.filter(pl.col("score").is_finite()).select(*keys, anchor_score="score")
    if by_formula:
        if "formula" not in df or df["formula"].null_count():
            raise ValueError("fixed formula context requires a formula on every candidate")
        ranked = ranked.join(df.select(*keys, "formula"), on=keys, how="inner", validate="1:1")
    order_by = [*group, "anchor_score", "ik14"]
    descending = [False] * len(group) + [True, False]
    ranked = (ranked.sort(order_by, descending=descending).group_by(group, maintain_order=True)
              .head(ctx_k).select(*keys, "anchor_score"))
    order = (df.join(ranked, on=keys, how="left", validate="1:1")
             .sort(order_by, descending=descending, nulls_last=True)
             .with_columns(ctx_anchor=pl.col("anchor_score").is_not_null())
             .with_row_index("_rk"))
    return _build_full_ctx_selection(order, ctx_k=ctx_k, cands=cands, by_formula=by_formula)


def _prepare_table_units(table_dir, sel, queries, store, spectra, ct, cands, max_units):
    """Pack the selected physical cells using the same geometry on CPU and in native scoring."""
    # Build QueryCells on `sel` (indexing rows of `sel` as cell ids 0..len(sel)-1).
    # Sort `unit_q` by (n_spectra, n_cands) so tiny 1-scan units pack together into tight small-bucket batches!
    sel = sel.with_row_index("sel_cell")
    q_nonempty = queries.filter(pl.col("spectra").list.len() > 0).select("qid", "spectra")
    uq_stats = (
        sel.group_by("unit_q")
        .agg(pl.col("qid").first().alias("qid"), pl.len().alias("_nc"))
        .join(q_nonempty.select("qid", pl.col("spectra").list.len().alias("_ns")), on="qid", how="inner")
        .sort(["_ns", "_nc", "unit_q"])
        .select("unit_q")
        .with_row_index("q_compact")
    )
    sel_q = sel.select("sel_cell", "qid", "row", "unit_q").join(uq_stats, on="unit_q", how="inner")
    terms = sel_q.join(q_nonempty, on="qid", how="inner").explode("spectra", empty_as_null=False)
    cells = odata.QueryCells.of_terms(
        terms["sel_cell"].to_numpy(), terms["q_compact"].to_numpy(), terms["row"].to_numpy(), terms["spectra"].to_numpy()
    )
    # Keep eval VRAM bounded (<8 GiB): cap `max_units=1` and `eval_pairs=750_000` whenever `cands > 64` so
    # `kinetics.py:edge_table` never balloons past the job's VRAM declaration on shared GPU runs.
    eff_units = 1 if cands > 64 else max_units
    eff_pairs = 750_000 if cands > 64 else 1_100_000
    rs = odata.QueryReadSet(table_dir.name, store, spectra, cells, cands=cands)
    shapes, bucket = _pack_read_batches(rs, ct, cands=cands, max_units=eff_units, eval_pairs=eff_pairs, n_buckets=3)
    return sel, rs, shapes, bucket


def _transfer_scores(res, cands: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Coalesce per-batch GPU score tensors into one device-to-host transfer."""
    stacked = torch.stack(
        (
            res.score.reshape(-1),
            res.ll_weighted.reshape(-1),
            res.r_iso.reshape(-1),
            res.w_ll.repeat_interleave(cands),
        ),
        dim=0,
    )
    if res.z_absent is None:
        arr = stacked.cpu().numpy()
        return arr[0], arr[1], arr[2], arr[3], None
    za = res.z_absent.reshape(-1)
    flat = torch.cat((stacked.reshape(-1), za), dim=0).cpu().numpy()
    n = stacked.shape[1]
    arr = flat[: 4 * n].reshape(4, n)
    return arr[0], arr[1], arr[2], arr[3], flat[4 * n :]


def _load_compiled_scoring_bundle(
    ckpt_path: Path,
    device: torch.device,
    *,
    backbone_ckpt: Path | None = None,
    backbone_sha256: str | None = None,
) -> tuple[IsoFormer, IsoFormerConfig, OmniModel, Path]:
    """Load axial model + backbone overlay once (optionally verifying a relocated SHA-256) and compile hot blocks."""
    ck = load_checkpoint(ckpt_path)
    bb_path = _backbone_path(ck)
    if backbone_sha256 is not None and backbone_ckpt is None:
        raise ValueError("a relocated backbone requires both --backbone-ckpt and --backbone-sha256")
    if backbone_ckpt is not None:
        if backbone_sha256 is not None and (
            file_digest(backbone_ckpt)["sha256"] != backbone_sha256
            or (bb_path.is_file() and file_digest(bb_path)["sha256"] != backbone_sha256)
        ):
            raise ValueError("the relocated backbone differs from the bound training backbone")
        bb_path = backbone_ckpt
    model, mcfg = _load_axial(ck, device)
    if device.type == "cuda":
        model.compile_hot_blocks()
    backbone = _load_scoring_backbone(ck, ckpt_path, bb_path, device)
    return model, mcfg, backbone, bb_path


@torch.no_grad()
def score_table(
    ckpt_path: Path,
    table_dir: Path,
    out_path: Path,
    *,
    pool: str = "",
    mode: str = "full",
    proposal_path: Path | None = None,
    partner_proposal_path: Path | None = None,
    nomination_path: Path | None = None,
    topk: int = 64,
    extra_random: int = 0,
    max_units: int = 2,
    hits: int = 32,
    p_max_override: int = 0,
    seed: int = 0,
    backbone_ckpt: Path | None = None,
    raw_spectra_store: Path | None = None,
    fp_sidecar_path: Path | None = None,
    loaded_models: tuple[IsoFormer, IsoFormerConfig, OmniModel, Path] | None = None,
) -> None:
    """Score a packed omni table (`np500/table`, `np500/table_perm`, `data/e2s/omni/w1`, or `w1-rest`)."""
    from concurrent.futures import ThreadPoolExecutor

    from casmi.isoformer.fp_sidecar import FpSidecar

    if proposal_path is not None and "perm" in table_dir.name.lower() and "perm" not in str(proposal_path).lower():
        raise ValueError(
            f"Refusing to score permuted table {table_dir} with non-permuted proposal {proposal_path}: "
            "right-spectrum proposal nomination inflates uniform-random MRR@25 above 0.12. "
            "Pass the matching permuted proposal (e.g. table_perm/scores/kin2.parquet)."
        )

    torch._dynamo.config.recompile_limit = 32
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        require_fp32_matmul(device)
    t0 = time.perf_counter()

    loaded = oeval.load_table(table_dir, raw_spectra_store=raw_spectra_store)
    if isinstance(loaded, pl.DataFrame):
        raise ValueError(f"{table_dir} has no scorable cells")
    t, _cells_all, queries, store, spectra, raw_peaks, _base = loaded
    owns_models = loaded_models is None
    if loaded_models is None:
        model, mcfg, backbone, _bb_path = _load_compiled_scoring_bundle(
            ckpt_path, device, backbone_ckpt=backbone_ckpt
        )
    else:
        model, mcfg, backbone, _bb_path = loaded_models
    denoise_mode = str(getattr(mcfg, "denoise_mode", "raw"))
    if denoise_mode != "raw":
        spectra, _orig_loc_tbl, raw_peaks, _dn_stats = denoise_packed_spectra_with_raw_peaks(
            spectra, raw_peaks, denoise_mode
        )
    edges_path = table_dir / "edges.npz"
    if mode in FIXED_CONTEXT_MODES and not edges_path.is_file():
        raise FileNotFoundError(f"Missing {edges_path}")
    ct = CostTables(store, spectra, edges_path if edges_path.exists() else None)

    # Filter table rows according to pool & mode
    df = t.with_row_index("orig_idx")
    if pool and "pool" in df.columns:
        df = df.filter(pl.col("pool") == pool)

    if mode in FIXED_CONTEXT_MODES:
        if proposal_path is None:
            raise ValueError(f"--proposal is required for mode={mode}")
        cands = 64
        anchors = pl.read_parquet(proposal_path, columns=["qid", "ik14", "score"])
        sel = _select_fixed_context(df, anchors, cands=cands, by_formula=mode == "fixed-formula-ctx")
    elif mode in ("topk", "topk-plus-random", "full-ctx", "union-topk"):
        if proposal_path is None:
            raise ValueError(f"--proposal is required for mode={mode}")
        prop = pl.read_parquet(proposal_path, columns=["qid", "ik14", "score"]).rename({"score": "prop_score"})
        df = df.join(prop, on=["qid", "ik14"], how="left", maintain_order="left")
        df = df.with_columns(pl.col("prop_score").fill_nan(-1e9).fill_null(-1e9))
        if mode == "union-topk":
            # Leak-free cross-table nomination: either a precomputed multi-reader provenance-free `--nomination` parquet
            # of `(qid, ik14)` (e.g. K=128 covering 95.3% of truths) OR union top-k across `proposal U partner_proposal`.
            # Within every `(qid, formula)` group, rows are ranked by uniform `prop_score` and chunked into <=64-wide
            # `[top-32 ctx + tail]` units when a group exceeds 64 rows so VRAM stays bounded and truth/non-truth formulas
            # share identical same-formula context. Emits clean `null` outside the nomination set (no -10 cliff).
            if nomination_path is not None:
                nom = pl.read_parquet(nomination_path, columns=["qid", "ik14"]).unique(subset=["qid", "ik14"])
                sel_base = df.join(nom, on=["qid", "ik14"], how="semi").filter(pl.col("ok"))
            else:
                parts = [prop.select("qid", "ik14", "prop_score")]
                if partner_proposal_path is not None:
                    p2 = pl.read_parquet(partner_proposal_path, columns=["qid", "ik14", "score"]).rename({"score": "prop_score"})
                    parts.append(p2)
                u_prop = (
                    pl.concat(parts, how="vertical_relaxed")
                    .unique(subset=["qid", "ik14"], keep="first", maintain_order=True)
                    .with_columns(pl.col("prop_score").fill_nan(-1e9).fill_null(-1e9))
                    .with_columns(pl.col("prop_score").rank(method="ordinal", descending=True).over("qid").alias("_urk"))
                    .select("qid", "ik14", "_urk")
                )
                sel_base = df.join(u_prop, on=["qid", "ik14"], how="left", maintain_order="left").filter(
                    (pl.col("_urk") <= topk) & pl.col("ok")
                )
            # Chunk each `(qid, formula)` group at cands<=64 (1 chunk for <=64 rows, 2 chunks [ctx32+tail] for 65..128)
            qf_map = sel_base.select("qid", "formula").unique(maintain_order=True).with_row_index("_qf_id")
            sel_qf = (
                sel_base.join(qf_map, on=["qid", "formula"], how="left", maintain_order="left")
                .with_columns(pl.col("prop_score").rank(method="ordinal", descending=True).over("_qf_id").alias("_rk"))
                .select("orig_idx", pl.col("_qf_id").alias("qid"), "row", "ok", "_rk", pl.col("qid").alias("_real_qid"))
            )
            sel_chunked = _build_full_ctx_selection(sel_qf.select("orig_idx", "qid", "row", "ok", "_rk"), ctx_k=32, cands=64)
            sel = sel_chunked.drop("qid").join(
                sel_base.select("orig_idx", "qid"), on="orig_idx", how="left", maintain_order="left"
            )
            cands = 64
        else:
            # Always rank per `qid` (never splitting multi-formula queries into mismatched chunks!)
            df = df.with_columns(pl.col("prop_score").rank(method="ordinal", descending=True).over("qid").alias("_rk"))
            if mode == "full-ctx":
                cands = 64
                sel = _build_full_ctx_selection(df, ctx_k=32, cands=cands)
            elif mode == "topk":
                sel = (
                    df.filter((pl.col("_rk") <= topk) & pl.col("ok"))
                    .sort(["qid", "_rk", "ik14"])
                    .with_columns(unit_q=pl.col("qid").cast(pl.Int64), is_primary=pl.lit(True))
                )
                cands = topk
            else:
                # Top-k + extra_random random tail rows per qid (tail-decoy stability check!)
                rng = np.random.default_rng(seed)
                df = df.with_columns(pl.Series("_rnd", rng.random(df.height)))
                top_part = df.filter((pl.col("_rk") <= topk) & pl.col("ok"))
                tail_part = (
                    df.filter((pl.col("_rk") > topk) & pl.col("ok"))
                    .with_columns(pl.col("_rnd").rank(method="ordinal").over("qid").alias("_trk"))
                    .filter(pl.col("_trk") <= extra_random)
                    .drop("_trk")
                )
                sel = pl.concat([top_part, tail_part]).sort(["qid", "_rk", "ik14"]).with_columns(
                    unit_q=pl.col("qid").cast(pl.Int64), is_primary=pl.lit(True)
                )
                cands = topk + extra_random
    else:
        sel = (
            df.filter(pl.col("ok"))
            .sort(["qid", "ik14"])
            .with_columns(unit_q=pl.col("qid").cast(pl.Int64), is_primary=pl.lit(True))
        )
        cands = min(64, max(1, sel.group_by("unit_q").len()["len"].max() or 0))

    sel, rs, shapes, bucket = _prepare_table_units(table_dir, sel, queries, store, spectra, ct, cands, max_units)
    colls = [odata.QueryReadCollator(store, spectra, sh, raw_peaks=raw_peaks) for sh in shapes]
    layouts = [sh.layout()[0] for sh in shapes]

    b_summary = ", ".join(
        f"b{bi}:{int((bucket == bi).sum())} (inst={sh.spectra},e={sh.edges})" for bi, sh in enumerate(shapes)
    )
    print(
        f"Scoring {table_dir.name} ({sel.height:,} rows, {len(rs)} units in {len(rs.ends)} batches, "
        f"cands={cands}, mode={mode}) buckets=[{b_summary}]...",
        flush=True,
    )

    n_sel = sel.height
    out_score = np.full(n_sel, np.nan, dtype=np.float64)
    out_ll = np.full(n_sel, np.nan, dtype=np.float64)
    out_r = np.full(n_sel, np.nan, dtype=np.float64)
    out_wll = np.full(n_sel, np.nan, dtype=np.float64)

    amp_dt = device_amp_dtype(device) if device.type == "cuda" else torch.float32
    n_batches = len(rs.ends)
    fixed_context = sel["ctx_anchor"].to_numpy() if mode in FIXED_CONTEXT_MODES else None
    overflow = torch.zeros((), dtype=torch.int64, device=device) if fixed_context is not None else None

    # Prefetch CPU collation + PeakBag/Numba annotation 4 batches ahead on 2 threads to overlap CPU work with GPU scoring
    carrier = adduct_carrier_array(backbone) if mcfg.use_subformula_ann else None
    eff_p_max = p_max_override if p_max_override > 0 else mcfg.p_max
    if mcfg.mol_contrastive_fp and fp_sidecar_path is None:
        raise ValueError("checkpoint requires --fp-sidecar because mol_contrastive_fp is enabled")
    fp_sc = FpSidecar(fp_sidecar_path) if fp_sidecar_path is not None else None

    def _collate(bi: int) -> tuple[int, torch.Tensor, PrecomputedBagCPU]:
        bk = int(bucket[bi])
        collated = colls[bk](rs, bi, include_mols=fp_sc is not None)
        buf_cpu = collated["buf"]
        pre = precompute_peak_bag_cpu(
            buf_cpu,
            shapes[bk],
            p_max=eff_p_max,
            s_max=mcfg.s_max,
            peak_dropout=0.0,
            compute_ann=mcfg.use_subformula_ann,
            adduct_carrier=carrier,
            layout=layouts[bk],
            fp_sidecar=fp_sc,
            mol_rows=collated.get("mols"),
        )
        return bk, buf_cpu, pre

    with ThreadPoolExecutor(max_workers=2) as pool_ex:
        futs = [pool_ex.submit(_collate, bi) for bi in range(min(4, n_batches))]
        for b in range(n_batches):
            bk, buf_cpu, pre_cpu = futs.pop(0).result()
            buf = buf_cpu.to(device, non_blocking=True)
            pre = transfer_precomputed(pre_cpu, device)
            if b + 4 < n_batches:
                futs.append(pool_ex.submit(_collate, b + 4))
            sh = shapes[bk]
            v = views(buf, layouts[bk])
            cids, gpos = rs.cells_of(b)
            with torch.autocast(device.type, dtype=amp_dt, enabled=device.type == "cuda"):
                bb = extract_backbone(backbone, v, sh, hits, read=True, carrier_product=mcfg.use_carrier_product,
                                      intensity_physics=mcfg.intensity_physics, omni_readout=mcfg.use_omni_readout)
                bag, _u = build_peak_bag(
                    v,
                    bb,
                    sh,
                    p_max=eff_p_max,
                    s_max=mcfg.s_max,
                    ctx_k=mcfg.ctx_k,
                    peak_dropout=0.0,
                    compute_ann=mcfg.use_subformula_ann,
                    pre=pre,
                )
                if fixed_context is not None:
                    mask = np.zeros(sh.units * cands, dtype=bool)
                    mask[gpos] = fixed_context[cids]
                    mask = torch.from_numpy(mask.reshape(sh.units, cands)).to(device, non_blocking=True)
                    bag = bag._replace(ctx_mask=mask)
                    overflow.add_(bb.edge_overflow.sum())
                res = model(bb, bag)
            s_flat, l_flat, r_flat, w_flat, _ = _transfer_scores(res, cands)
            out_score[cids] = s_flat[gpos]
            out_ll[cids] = l_flat[gpos]
            out_r[cids] = r_flat[gpos]
            out_wll[cids] = w_flat[gpos]
            if (b + 1) % 200 == 0 or (b + 1) == n_batches:
                release_random()
                print(f"  batch {b+1}/{n_batches} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if overflow is not None and overflow.item():
        raise RuntimeError(f"{table_dir}: kinetic edge overflow in the fixed-context read")

    scored_df = (
        sel.select("orig_idx", "is_primary")
        .with_columns(
            score=pl.Series(out_score),
            ll_weighted=pl.Series(out_ll),
            r_iso=pl.Series(out_r),
            w_ll=pl.Series(out_wll),
            scored_by_iso=pl.lit(True),
        )
        .filter(pl.col("is_primary"))
        .drop("is_primary")
    )

    # For topk modes, merge back 1:1 on `orig_idx`; keep NaN on `ok=False` (never emit `-1e9`!).
    if mode in ("topk", "topk-plus-random"):
        base_all = df.select("orig_idx", "qid", "ik14", "ok", "prop_score").join(
            scored_df, on="orig_idx", how="left", maintain_order="left"
        )
        q_min = base_all.group_by("qid").agg(pl.col("score").min().alias("_qmin"))
        base_all = base_all.join(q_min, on="qid", how="left")
        tail_max = base_all.filter(pl.col("scored_by_iso").is_null() & pl.col("ok")).group_by("qid").agg(
            pl.col("prop_score").max().alias("_tmax")
        )
        base_all = base_all.join(tail_max, on="qid", how="left")
        final_df = base_all.with_columns(
            scored_by_iso=pl.col("scored_by_iso").fill_null(False),
            score_raw=pl.col("score"),
            score=pl.when(pl.col("scored_by_iso").fill_null(False))
            .then(pl.col("score"))
            .when(pl.col("ok"))
            .then(pl.col("_qmin").fill_null(0.0) - 10.0 + (pl.col("prop_score") - pl.col("_tmax").fill_null(0.0)))
            .otherwise(None),
        ).select("qid", "ik14", "score", "score_raw", "ll_weighted", "r_iso", "w_ll", "scored_by_iso")
    else:
        final_df = (
            df.select("orig_idx", "qid", "ik14")
            .join(scored_df, on="orig_idx", how="left", maintain_order="left")
            .with_columns(scored_by_iso=pl.col("scored_by_iso").fill_null(False))
            .select("qid", "ik14", "score", "ll_weighted", "r_iso", "w_ll", "scored_by_iso")
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.write_parquet(out_path)
    print(f"Wrote {out_path} ({final_df.height:,} rows) in {time.perf_counter()-t0:.1f}s", flush=True)
    if owns_models and device.type == "cuda":
        del model, backbone
        torch.cuda.empty_cache()


def bag_absent_probabilities(scores: np.ndarray, bags: np.ndarray,
                             logits: Mapping[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """Finalize native routing in float64, preserving physical row order within each bag."""
    z = np.full(len(bags), np.nan, dtype=np.float64)
    p = np.full(len(bags), np.nan, dtype=np.float64)
    if not logits or not len(bags):
        return z, p
    order = np.argsort(bags, kind="stable")
    sorted_ids = bags[order]
    for rows in np.split(order, np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1):
        logit = logits.get(int(bags[rows[0]]))
        if logit is None:
            continue
        z[rows] = logit
        local_scores = scores[rows].astype(np.float64, copy=False)
        finite = local_scores[np.isfinite(local_scores)]
        if finite.size:
            maximum = float(np.max(finite))
            lse = maximum + float(np.log(np.sum(np.exp(finite - maximum))))
            p[rows] = 1.0 / (1.0 + np.exp(-np.clip(logit - lse, -40.0, 40.0)))
        else:
            p[rows] = 1.0
    return z, p


@torch.no_grad()
def score_bags(
    ckpt_path: Path,
    bags_dir: Path,
    table_map: dict[str, Path],
    out_path: Path,
    *,
    cands: int = 128,
    ctx_k: int = 32,
    max_units: int = 1,
    hits: int = 32,
    p_max_override: int = 0,
    library_map: dict[str, Path] | None = None,
    fp_map: dict[str, Path] | None = None,
    bag_lane: str | None = None,
    fixed_anchors: bool = False,
    bag_ids: Sequence[int] | None = None,
    backbone_ckpt: Path | None = None,
    backbone_sha256: str | None = None,
    also_norag_out: Path | None = None,
    loaded_models: tuple[IsoFormer, IsoFormerConfig, OmniModel, Path] | None = None,
) -> None:
    """Score a frozen Stage 3 eval view (`bags.parquet` + `lists_s3.parquet`) emitting `(bag_id, qid, ik14, score, ..., z_absent, p_absent)`.

    Defaults to `cands=128, max_units=1` so K<=128 views (`w1`, `np500-k128`, `h1-k128`) run as a SINGLE unchunked
    full bag with exact `ctx_mask`, `z_absent`, and `p_absent`. For wider views (`> cands`), bags are chunked into
    `[global top-ctx_k anchors + tail]` with `ctx_mask` explicitly pinned to the repeated top-`ctx_k` anchor slots so
    tail rows can NEVER displace global anchors across chunks.
    """
    from concurrent.futures import ThreadPoolExecutor

    from casmi.isoformer.fp_sidecar import FpSidecar
    from casmi.isoformer.library_data import LibrarySidecar, move_library, project_library
    from casmi.isoformer.library_route_plan import stage_native_routes

    torch._dynamo.config.recompile_limit = 32
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        require_fp32_matmul(device)
    t0 = time.perf_counter()

    bags_df = pl.read_parquet(bags_dir / "bags.parquet")
    lists_df = pl.read_parquet(bags_dir / "lists_s3.parquet")
    if bag_lane is not None:
        if "lane" not in bags_df.columns:
            raise ValueError("held bag scoring requires signed selection/calibration lanes")
        bags_df = bags_df.filter(lane=bag_lane)
        if not bags_df.height:
            raise ValueError(f"no bags in held lane {bag_lane!r}")
    if bag_ids is not None:
        bags_df = bags_df.filter(pl.col("bag_id").is_in(pl.Series(bag_ids, dtype=bags_df.schema["bag_id"]).implode()))
        if not len(bag_ids) or bags_df.height != len(bag_ids):
            raise ValueError("the scoring sample must name distinct existing bags")
    if bag_lane is not None or bag_ids is not None:
        lists_df = lists_df.join(bags_df.select("bag_id"), on="bag_id", how="semi", maintain_order="left")
    if bag_lane is not None and int(lists_df.filter("ok").group_by("bag_id").len()["len"].max() or 0) > cands:
        raise ValueError("held lane scoring requires an unchunked candidate list for each bag")
    lists_df = lists_df.with_row_index("_row_id")
    if also_norag_out is not None and not library_map:
        raise ValueError("--also-norag-out requires --library-sidecar")
    owns_models = loaded_models is None
    if loaded_models is None:
        if (backbone_ckpt is None) != (backbone_sha256 is None):
            raise ValueError("a relocated backbone requires a verified SHA-256")
        model, mcfg, backbone, bb_path = _load_compiled_scoring_bundle(
            ckpt_path, device, backbone_ckpt=backbone_ckpt, backbone_sha256=backbone_sha256
        )
    else:
        model, mcfg, backbone, bb_path = loaded_models
    if library_map and (not mcfg.library_analog or mcfg.use_cand_ev):
        raise ValueError("library sidecars require the peak-evidence model with scalar evidence disabled")
    amp_dt = device_amp_dtype(device) if device.type == "cuda" else torch.float32
    carrier = adduct_carrier_array(backbone) if mcfg.use_subformula_ann else None
    eff_p_max = p_max_override if p_max_override > 0 else mcfg.p_max

    ev_cols = ("ana_wmean", "lib_sim_max", "writer_pmi", "s1p_xe")[: mcfg.n_ev_channels]
    has_any_ev = mcfg.use_cand_ev and any(c in lists_df.columns for c in ev_cols)
    anchor_slots = torch.arange(cands, device=device) < ctx_k if fixed_anchors else None

    n_total = lists_df.height
    out_score = np.full(n_total, np.nan, dtype=np.float64)
    out_ll = np.full(n_total, np.nan, dtype=np.float64)
    out_r = np.full(n_total, np.nan, dtype=np.float64)
    out_wll = np.full(n_total, np.nan, dtype=np.float64)
    bag_z_abs: dict[int, float] = {}
    if also_norag_out is not None:
        out_score_nr = np.full(n_total, np.nan, dtype=np.float64)
        out_ll_nr = np.full(n_total, np.nan, dtype=np.float64)
        out_r_nr = np.full(n_total, np.nan, dtype=np.float64)
        out_wll_nr = np.full(n_total, np.nan, dtype=np.float64)
        bag_z_abs_nr: dict[int, float] = {}
    read_bindings = {"checkpoint": ckpt_path, "bags": bags_dir / "bags.parquet",
                     "candidates": bags_dir / "lists_s3.parquet", "backbone": bb_path}
    read_bindings_nr = dict(read_bindings) if also_norag_out is not None else None

    sources = lists_df["source"].unique().to_list() if "source" in lists_df.columns else ["default"]
    for src in sources:
        tdir = table_map.get(src) or table_map.get("default")
        if tdir is None:
            raise ValueError(f"No table directory provided for source={src!r} (got keys {list(table_map)})")
        read_bindings[f"{src}/table"] = tdir / "build.json"
        if read_bindings_nr is not None:
            read_bindings_nr[f"{src}/table"] = tdir / "build.json"
        loaded = oeval.load_table(tdir)
        if isinstance(loaded, pl.DataFrame):
            raise ValueError(f"{tdir} has no scorable cells")
        _t, _cells_all, _q_tab, store, spectra, raw_peaks, _base = loaded
        orig_local_idx = None
        denoise_mode = str(getattr(mcfg, "denoise_mode", "raw"))
        if denoise_mode != "raw":
            spectra, orig_local_idx, raw_peaks, _dn_stats = denoise_packed_spectra_with_raw_peaks(
                spectra, raw_peaks, denoise_mode
            )
        sidecar = None
        if library_map:
            sidecar_path = library_map.get(src) or library_map.get("default")
            if sidecar_path is None:
                raise ValueError(f"no library sidecar provided for source {src!r}")
            sidecar = LibrarySidecar.open(sidecar_path, bags_dir, tdir / "spectra", tdir / "packed",
                                          donor_readout=mcfg.library_donor_readout, flash_analog=mcfg.library_flash_analog,
                                          topology=mcfg.library_topology)
            read_bindings[f"{src}/library"] = sidecar_path / "manifest.json"
            if mcfg.library_topology:
                read_bindings[f"{src}/library_topology"] = sidecar_path / "topology" / "manifest.json"
        ep = tdir / "edges.npz"
        if bag_lane is not None:
            read_bindings[f"{src}/edges"] = ep
            if read_bindings_nr is not None:
                read_bindings_nr[f"{src}/edges"] = ep
            if not ep.is_file():
                raise ValueError("held lane scoring requires counted native geometry")
        ct = CostTables(store, spectra, ep if ep.exists() else None)

        sub_l = lists_df.filter((pl.col("source") == src) & pl.col("ok")) if "source" in lists_df.columns else lists_df.filter(pl.col("ok"))
        if sub_l.height == 0:
            continue

        # Assign compact formula IDs per row for Stage 3 `same_formula_bias`
        if "formula" in sub_l.columns:
            f_vocab = sub_l.select("formula").unique().with_row_index("_fid")
            sub_l = sub_l.join(f_vocab, on="formula", how="left", maintain_order="left")
        else:
            sub_l = sub_l.with_columns(pl.lit(-1, dtype=pl.Int64).alias("_fid"))

        rk_col = "rank" if "rank" in sub_l.columns else "_row_id"
        sub_for_chunk = sub_l.select(
            pl.col("_row_id").alias("orig_idx"),
            pl.col("bag_id").alias("qid"),
            "row",
            "ok",
            pl.col(rk_col).cast(pl.Float64).alias("_rk"),
        )
        sel = _build_full_ctx_selection(sub_for_chunk, ctx_k=ctx_k, cands=cands).rename({"qid": "bag_id"})
        bag_n_chunks = sel.group_by("bag_id").agg(pl.col("unit_q").n_unique().alias("_nchk"))
        # Track chunk 0 per bag_id for `z_absent` and whether a bag was chunked (pin ctx_mask to anchor prefix!)
        first_uq = sel.group_by("bag_id").agg(pl.col("unit_q").min().alias("_first_uq"))
        sel = sel.join(first_uq, on="bag_id", how="left").join(bag_n_chunks, on="bag_id", how="left").with_columns(
            (pl.col("unit_q") == pl.col("_first_uq")).alias("_is_first_chunk"),
            (pl.col("_nchk") > 1).alias("_is_chunked"),
        )
        sel = sel.with_row_index("sel_cell")

        b_spec = bags_df.select("bag_id", "spectra").filter(pl.col("spectra").list.len() > 0)
        uq_stats = (
            sel.group_by("unit_q")
            .agg(
                pl.col("bag_id").first().alias("bag_id"),
                pl.len().alias("_nc"),
                pl.col("_is_first_chunk").first().alias("_fc"),
                pl.col("_is_chunked").first().alias("_chk"),
            )
            .join(b_spec.select("bag_id", pl.col("spectra").list.len().alias("_ns")), on="bag_id", how="inner")
            .sort(["_ns", "_nc", "unit_q"])
            .with_row_index("q_compact")
        )
        uq_bag_id = uq_stats["bag_id"].to_numpy()
        uq_is_first = uq_stats["_fc"].to_numpy()
        uq_is_chunked = uq_stats["_chk"].to_numpy()
        sel_q = sel.select("sel_cell", "bag_id", "row", "unit_q").join(
            uq_stats.select("unit_q", "q_compact"), on="unit_q", how="inner"
        )
        terms = sel_q.join(b_spec, on="bag_id", how="inner").explode("spectra", empty_as_null=False)
        cells = odata.QueryCells.of_terms(
            terms["sel_cell"].to_numpy(), terms["q_compact"].to_numpy(), terms["row"].to_numpy(), terms["spectra"].to_numpy()
        )

        # Build per-sel_cell metadata lookup arrays for `cand_formula_id` and `cand_ev`
        row_meta = sel.select("sel_cell", "orig_idx").join(
            sub_l.select(
                pl.col("_row_id").alias("orig_idx"),
                pl.col("_fid").cast(pl.Int64),
                *[
                    (pl.col(c).cast(pl.Float32) if c in sub_l.columns else pl.lit(None, dtype=pl.Float32).alias(c))
                    for c in ev_cols
                ],
            ),
            on="orig_idx",
            how="left",
            maintain_order="left",
        )
        cell_fid = row_meta["_fid"].fill_null(-1).to_numpy().astype(np.int64)
        cell_ev = np.zeros((sel.height, mcfg.n_ev_channels), dtype=np.float32)
        cell_ev_v = np.zeros((sel.height, mcfg.n_ev_channels), dtype=bool)
        if has_any_ev:
            for ci, cname in enumerate(ev_cols):
                arr = row_meta[cname].to_numpy().astype(np.float32)
                ok_v = np.isfinite(arr)
                cell_ev[:, ci] = np.where(ok_v, arr, 0.0)
                cell_ev_v[:, ci] = ok_v

        rs = odata.QueryReadSet(f"{bags_dir.name}:{src}", store, spectra, cells, cands=cands)
        instance_edges = (ct.instance_edges(rs.i_mol, rs.i_spec)
                          if mcfg.library_route_events != "none" and sidecar is not None else None)
        shapes, bucket = _pack_read_batches(rs, ct, cands=cands, max_units=max_units, eval_pairs=1_100_000, n_buckets=3,
                                            edge_counts=instance_edges)
        colls = [odata.QueryReadCollator(store, spectra, sh, raw_peaks=raw_peaks) for sh in shapes]
        layouts = [sh.layout()[0] for sh in shapes]
        n_batches = len(rs.ends)
        print(
            f"Scoring {bags_dir.name}[{src}] ({sub_l.height:,} rows, {len(rs)} chunks in {n_batches} batches, p_max={eff_p_max})...",
            flush=True,
        )

        fp_dir = (fp_map or {}).get(src) or (fp_map or {}).get("default")
        if mcfg.mol_contrastive_fp and fp_dir is None:
            raise ValueError(f"checkpoint requires --fp-sidecar for source={src!r} because mol_contrastive_fp is enabled")
        fp_sc = FpSidecar(fp_dir) if fp_dir is not None else None
        if fp_dir is not None:
            read_bindings[f"{src}/fp_sidecar"] = fp_dir / "manifest.json"
            if read_bindings_nr is not None:
                read_bindings_nr[f"{src}/fp_sidecar"] = fp_dir / "manifest.json"

        def _collate(bi: int, *, bucket=bucket, colls=colls, rs=rs, shapes=shapes,
                     layouts=layouts, sidecar=sidecar, uq_bag_id=uq_bag_id, fp_sc=fp_sc,
                     instance_edges=instance_edges, orig_local_idx=orig_local_idx, spectra_off=spectra.off):
            bk = int(bucket[bi])
            collated = colls[bk](rs, bi, include_physical_slots=sidecar is not None, include_mols=fp_sc is not None)
            buf_cpu = collated["buf"]
            pre = precompute_peak_bag_cpu(
                buf_cpu,
                shapes[bk],
                p_max=eff_p_max,
                s_max=mcfg.s_max,
                peak_dropout=0.0,
                compute_ann=mcfg.use_subformula_ann,
                adduct_carrier=carrier,
                layout=layouts[bk],
                fp_sidecar=fp_sc,
                mol_rows=collated.get("mols"),
            )
            evidence = None if sidecar is None else project_library(
                sidecar, rs, bi, uq_bag_id, collated["slot_spec"], pre,
                orig_local_idx=orig_local_idx, spectra_off=spectra_off if orig_local_idx is not None else None,
            )
            if mcfg.library_route_events != "none" and evidence is not None:
                a, z = rs.instances(bi)
                counts = instance_edges[a:z] if instance_edges is not None else None
                pre = pre._replace(route_plan=stage_native_routes(
                    views(buf_cpu, layouts[bk]), shapes[bk], pre, evidence, instance_edges=counts,
                ))
            return bk, buf_cpu, pre, evidence

        sel_orig = sel["orig_idx"].to_numpy()
        sel_pri = sel["is_primary"].to_numpy()
        starts_u = np.r_[0, rs.ends[:-1]]

        with ThreadPoolExecutor(max_workers=2) as pool_ex:
            futs = [pool_ex.submit(_collate, bi) for bi in range(min(4, n_batches))]
            for b in range(n_batches):
                bk, buf_cpu, pre_cpu, evidence = futs.pop(0).result()
                buf = buf_cpu.to(device, non_blocking=True)
                pre = transfer_precomputed(pre_cpu, device)
                evidence = move_library(evidence, device)
                if b + 4 < n_batches:
                    futs.append(pool_ex.submit(_collate, b + 4))
                sh = shapes[bk]
                v = views(buf, layouts[bk])
                cids, gpos = rs.cells_of(b)
                B_q = sh.units * sh.members
                fid_grid = np.full((B_q * cands,), -1, dtype=np.int64)
                fid_grid[gpos] = cell_fid[cids]
                fid_t = torch.from_numpy(fid_grid.reshape(B_q, cands)).to(device, non_blocking=True)
                ev_t = ev_v_t = None
                if has_any_ev:
                    ev_g = np.zeros((B_q * cands, mcfg.n_ev_channels), dtype=np.float32)
                    ev_vg = np.zeros((B_q * cands, mcfg.n_ev_channels), dtype=bool)
                    ev_g[gpos] = cell_ev[cids]
                    ev_vg[gpos] = cell_ev_v[cids]
                    ev_t = torch.from_numpy(ev_g.reshape(B_q, cands, mcfg.n_ev_channels)).to(device, non_blocking=True)
                    ev_v_t = torch.from_numpy(ev_vg.reshape(B_q, cands, mcfg.n_ev_channels)).to(device, non_blocking=True)

                with torch.autocast(device.type, dtype=amp_dt, enabled=device.type == "cuda"):
                    bb = extract_backbone(backbone, v, sh, hits, read=True, carrier_product=mcfg.use_carrier_product,
                                          intensity_physics=mcfg.intensity_physics, omni_readout=mcfg.use_omni_readout)
                    bag, _u = build_peak_bag(
                        v,
                        bb,
                        sh,
                        p_max=eff_p_max,
                        s_max=mcfg.s_max,
                        ctx_k=mcfg.ctx_k,
                        peak_dropout=0.0,
                        compute_ann=mcfg.use_subformula_ann,
                        pre=pre,
                    )
                    bag = bag._replace(cand_formula_id=fid_t, cand_ev=ev_t, cand_ev_valid=ev_v_t)
                    # For chunked >cands bags, pin ctx_mask strictly to the repeated top-ctx_k anchor prefix so tail rows
                    # cannot displace global anchors across chunks.
                    u_a, u_e = int(starts_u[b]), int(rs.ends[b])
                    if anchor_slots is not None:
                        bag = bag._replace(ctx_mask=bag.cand_valid & anchor_slots[None, :])
                    elif any(uq_is_chunked[u_a:u_e]):
                        pinned = bag.ctx_mask.clone()
                        for loc_u, u_idx in enumerate(range(u_a, u_e)):
                            if uq_is_chunked[u_idx]:
                                pinned[loc_u, :] = False
                                pinned[loc_u, : min(ctx_k, cands)] = bag.cand_valid[loc_u, : min(ctx_k, cands)]
                        bag = bag._replace(ctx_mask=pinned)
                    res = model(bb, bag, library_features=evidence, route_plan=pre.route_plan)
                    res_nr = (
                        model(bb, bag, library_features=None, route_plan=None)
                        if also_norag_out is not None
                        else None
                    )

                s_flat, l_flat, r_flat, w_flat, za_np = _transfer_scores(res, cands)
                pri_m = sel_pri[cids]
                oid = sel_orig[cids[pri_m]]
                gp = gpos[pri_m]
                out_score[oid] = s_flat[gp]
                out_ll[oid] = l_flat[gp]
                out_r[oid] = r_flat[gp]
                out_wll[oid] = w_flat[gp]
                if za_np is not None:
                    u_a, u_e = int(starts_u[b]), int(rs.ends[b])
                    for loc_u, u_idx in enumerate(range(u_a, u_e)):
                        if uq_is_first[u_idx]:
                            bid = int(uq_bag_id[u_idx])
                            bag_z_abs[bid] = float(za_np[loc_u])
                if res_nr is not None:
                    sn, ln, rn, wn, zan = _transfer_scores(res_nr, cands)
                    out_score_nr[oid] = sn[gp]
                    out_ll_nr[oid] = ln[gp]
                    out_r_nr[oid] = rn[gp]
                    out_wll_nr[oid] = wn[gp]
                    if zan is not None:
                        u_a, u_e = int(starts_u[b]), int(rs.ends[b])
                        for loc_u, u_idx in enumerate(range(u_a, u_e)):
                            if uq_is_first[u_idx]:
                                bid = int(uq_bag_id[u_idx])
                                bag_z_abs_nr[bid] = float(zan[loc_u])
                if (b + 1) % 200 == 0 or (b + 1) == n_batches:
                    release_random()
                    print(f"  [{src}] batch {b+1}/{n_batches} ({time.perf_counter()-t0:.1f}s)", flush=True)

    def _emit_bags(path: Path, scores_a: np.ndarray, ll_a: np.ndarray, r_a: np.ndarray, w_a: np.ndarray,
                   z_map: dict[int, float], bindings: dict[str, Path], *, ablated: bool) -> None:
        out_zabs, out_pabs = bag_absent_probabilities(scores_a, lists_df["bag_id"].to_numpy(), z_map)
        final_df = lists_df.select("bag_id", "qid", "ik14").with_columns(
            score=pl.Series(scores_a),
            ll_weighted=pl.Series(ll_a),
            r_iso=pl.Series(r_a),
            w_ll=pl.Series(w_a),
            z_absent=pl.Series(out_zabs),
            p_absent=pl.Series(out_pabs),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        final_df.write_parquet(path)
        if mcfg.library_analog or bag_lane is not None or fixed_anchors:
            report = receipt.receipt(bindings, {"candidates": cands, "ctx_k": ctx_k, "p_max": eff_p_max,
                                                "hits": hits, "library_ablated": ablated,
                                                "bag_lane": bag_lane, "fixed_anchors": fixed_anchors})
            report["output"] = receipt.file_digest(path)
            receipt.write(path.with_suffix(".receipt.json"), report)
        print(f"Wrote {path} ({final_df.height:,} rows, n_zabs={len(z_map)}) in {time.perf_counter()-t0:.1f}s", flush=True)

    _emit_bags(out_path, out_score, out_ll, out_r, out_wll, bag_z_abs, read_bindings, ablated=not bool(library_map))
    if also_norag_out is not None and read_bindings_nr is not None:
        _emit_bags(
            also_norag_out, out_score_nr, out_ll_nr, out_r_nr, out_wll_nr, bag_z_abs_nr,
            read_bindings_nr, ablated=True,
        )
    if owns_models and device.type == "cuda":
        del model, backbone
        torch.cuda.empty_cache()


@torch.no_grad()
def score_suite(
    ckpt_path: Path,
    jobs: Sequence[Mapping[str, object]],
    *,
    backbone_ckpt: Path | None = None,
    backbone_sha256: str | None = None,
) -> None:
    """Run multiple `score_bags` / `score_table` jobs in one process reusing compiled axial + backbone weights."""
    torch._dynamo.config.recompile_limit = 32
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        require_fp32_matmul(device)
    if (backbone_ckpt is None) != (backbone_sha256 is None) and backbone_sha256 is not None:
        raise ValueError("a relocated backbone requires both --backbone-ckpt and --backbone-sha256")
    bundle = _load_compiled_scoring_bundle(
        ckpt_path, device, backbone_ckpt=backbone_ckpt, backbone_sha256=backbone_sha256
    )
    try:
        for job in jobs:
            kind = str(job["kind"])
            if kind == "bags":
                out_p = Path(str(job["out"]))
                also_nr = Path(str(job["also_norag_out"])) if job.get("also_norag_out") else None
                if job.get("skip_existing"):
                    main_ok = out_p.is_file() and out_p.stat().st_size > 0
                    nr_ok = also_nr is None or (also_nr.is_file() and also_nr.stat().st_size > 0)
                    if main_ok and nr_ok:
                        continue
                tmap = {str(k): Path(str(v)) for k, v in dict(job.get("table_map", {})).items()}
                if job.get("table"):
                    tmap.setdefault("default", Path(str(job["table"])))
                lmap = {str(k): Path(str(v)) for k, v in dict(job.get("library_map", {})).items()} or None
                fmap = {str(k): Path(str(v)) for k, v in dict(job.get("fp_map", {})).items()} or None
                score_bags(
                    ckpt_path,
                    Path(str(job["bags_dir"])),
                    tmap,
                    out_p,
                    cands=int(job.get("cands", 128)),
                    ctx_k=int(job.get("ctx_k", 32)),
                    max_units=int(job.get("max_units", 1)),
                    hits=int(job.get("hits", 32)),
                    p_max_override=int(job.get("p_max_eval", 0)),
                    library_map=lmap,
                    fp_map=fmap,
                    bag_lane=str(job["bag_lane"]) if job.get("bag_lane") else None,
                    fixed_anchors=bool(job.get("fixed_anchors", False)),
                    also_norag_out=also_nr,
                    loaded_models=bundle,
                )
            elif kind == "table":
                out_p = Path(str(job["out"]))
                if job.get("skip_existing") and out_p.is_file() and out_p.stat().st_size > 0:
                    continue
                score_table(
                    ckpt_path,
                    Path(str(job["table"])),
                    out_p,
                    pool=str(job.get("pool", "")),
                    mode=str(job.get("mode", "full")),
                    proposal_path=Path(str(job["proposal"])) if job.get("proposal") else None,
                    partner_proposal_path=Path(str(job["partner_proposal"])) if job.get("partner_proposal") else None,
                    nomination_path=Path(str(job["nomination"])) if job.get("nomination") else None,
                    topk=int(job.get("topk", 64)),
                    extra_random=int(job.get("extra_random", 0)),
                    max_units=int(job.get("max_units", 2)),
                    hits=int(job.get("hits", 32)),
                    p_max_override=int(job.get("p_max_eval", 0)),
                    seed=int(job.get("seed", 0)),
                    fp_sidecar_path=Path(str(job["fp_sidecar"])) if job.get("fp_sidecar") else None,
                    loaded_models=bundle,
                )
            else:
                raise ValueError(f"unknown score-suite job kind {kind!r}")
    finally:
        if device.type == "cuda":
            del bundle
            torch.cuda.empty_cache()


def merge_w1(w1_path: Path, w1_rest_path: Path, out_path: Path) -> None:
    """Merge `w1` (truth-formula) and `w1-rest` (non-truth-formula) score parquets 1:1 for `lab.py`."""
    d1 = pl.read_parquet(w1_path)
    dr = pl.read_parquet(w1_rest_path)
    merged = pl.concat([d1, dr], how="vertical_relaxed").unique(subset=["qid", "ik14"], keep="first", maintain_order=True)
    n_null = int(merged["score"].is_null().sum())
    n_nan = int(merged["score"].is_nan().sum()) if merged["score"].dtype.is_float() else 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(out_path)
    print(
        f"Merged w1 ({d1.height:,}) + w1-rest ({dr.height:,}) -> {out_path} ({merged.height:,} unique rows; null={n_null}, nan={n_nan})",
        flush=True,
    )


def _eval_rr_per_query(df: pl.DataFrame, score_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict metric-key deduped `grouped_rr` per query -> `(qids, rr, rank)`."""
    d = df.sort("qid")
    qids = d["qid"].to_numpy()
    is_true = d["is_true"].to_numpy().astype(bool)
    scores = np.nan_to_num(d[score_col].to_numpy().astype(np.float64), nan=-1e9)
    keys = d["ik14"].to_numpy().astype(str)
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    rr = np.nan_to_num(grouped_rr(starts, is_true, scores, keys=keys), nan=0.0)
    # Exact expected rank for bands
    ranks = np.where(rr > 0, np.round(1.0 / np.maximum(rr, 1e-12)), 999.0)
    return qids[starts], rr, ranks


def _paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    return {"mean": float(diff.mean()), "ci90_lo": float(lo), "ci90_hi": float(hi)}


def _calibration_metrics(df: pl.DataFrame, score_col: str, n_bins: int = 10) -> dict:
    """Cross-list calibration of top-1 softmax probability across queries (ECE, Brier, AUROC, acc@conf).

    Uses 2-fold out-of-fold temperature scaling (`tau`) fitted by NLL over each query's candidate list so
    different scorers' raw logit scales compare fairly for pseudo-labelling confidence (`data/raw/gems`).
    """
    from scipy.optimize import minimize_scalar
    from sklearn.metrics import roc_auc_score

    # Pre-extract per-query arrays (deduped by metric_key `ik14` taking max score per key, matching scorer)
    queries_s: list[np.ndarray] = []
    queries_y: list[np.ndarray] = []
    for _, grp in df.sort("qid").group_by("qid", maintain_order=True):
        agg = grp.group_by("ik14").agg(
            pl.col(score_col).max().alias("s"),
            pl.col("is_true").any().alias("y"),
        )
        s = np.nan_to_num(agg["s"].to_numpy().astype(np.float64), nan=-1e9)
        y = agg["y"].to_numpy().astype(bool)
        if y.any() and len(s) >= 2:
            queries_s.append(s)
            queries_y.append(y)

    n_q = len(queries_s)
    if n_q < 4:
        return {}

    def _nll(tau: float, idxs: np.ndarray) -> float:
        tot = 0.0
        for i in idxs:
            x = queries_s[i] * tau
            x = x - np.max(x)
            lse = np.log(np.sum(np.exp(x)))
            tot += float(lse - np.max(x[queries_y[i]]))
        return tot / max(len(idxs), 1)

    oof_p = np.zeros(n_q, dtype=np.float64)
    oof_hit = np.zeros(n_q, dtype=np.float64)
    taus = []
    for fold in (0, 1):
        tr_idx = np.arange(n_q)[np.arange(n_q) % 2 != fold]
        va_idx = np.arange(n_q)[np.arange(n_q) % 2 == fold]
        res = minimize_scalar(_nll, args=(tr_idx,), bounds=(0.05, 5.0), method="bounded")
        tau = float(res.x)
        taus.append(tau)
        for i in va_idx:
            x = queries_s[i] * tau
            x = x - np.max(x)
            p = np.exp(x) / np.sum(np.exp(x))
            top = int(np.argmax(x))
            oof_p[i] = float(p[top])
            oof_hit[i] = float(queries_y[i][top])

    # Expected Calibration Error (equal-width bins on [0, 1]) + Brier + selective accuracy
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (oof_p >= lo) & (oof_p < hi if hi < 1.0 else oof_p <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(oof_hit[m].mean()) - float(oof_p[m].mean()))
    brier = float(np.mean((oof_p - oof_hit) ** 2))
    auroc = float(roc_auc_score(oof_hit, oof_p)) if len(np.unique(oof_hit)) == 2 else float("nan")
    sel = {}
    for thr in (0.5, 0.7, 0.9):
        m = oof_p >= thr
        sel[f"cov_p>={thr}"] = round(float(m.mean()), 4)
        sel[f"acc_p>={thr}"] = round(float(oof_hit[m].mean()), 4) if m.any() else None
    return {
        "oof_tau_mean": round(float(np.mean(taus)), 4),
        "top1_ece": round(ece, 4),
        "top1_brier": round(brier, 4),
        "top1_conf_auroc": round(auroc, 4),
        **sel,
    }


def report_np500(
    scores_path: Path,
    perm_path: Path | None = None,
    out_json: Path | None = None,
    lists_audit_path: Path | None = None,
    max_perm_mrr: float | None = 0.11,
) -> None:
    """Comprehensive report on `np500` (standalone, tan>=0.8, heavy>=40, perm control, seen-rival audit)."""
    from scipy.stats import spearmanr

    rows = pl.read_parquet(NP500 / "rows.parquet").filter(pl.col("pool") == "db")
    nn = (
        pl.read_parquet(NP500 / "nn.parquet")
        .filter(pl.col("pool") == "db")
        .select("qid", pl.col("nn_tanimoto").alias("nn_db"))
    )
    k2 = pl.read_parquet(NP500 / "table/scores/kin2.parquet", columns=["qid", "ik14", "score"]).rename(
        {"score": "k2_score"}
    )
    sc = pl.read_parquet(scores_path)
    if "r_iso" not in sc.columns:
        sc = sc.with_columns(pl.col("score").alias("r_iso"))
    df = rows.join(k2, on=["qid", "ik14"], how="left").join(sc, on=["qid", "ik14"], how="left")

    qids, rr_iso, rk_iso = _eval_rr_per_query(df, "score")
    _, rr_k2, rk_k2 = _eval_rr_per_query(df, "k2_score")
    _, rr_r_only, _ = _eval_rr_per_query(df, "r_iso")

    # Join query-level attributes (nn_db tan, heavy, n_scans)
    q_meta = (
        rows.filter(pl.col("is_true"))
        .select("qid", "heavy")
        .unique("qid")
        .join(nn.select("qid", "nn_db"), on="qid", how="left")
        .join(
            pl.read_parquet(NP500 / "table/queries.parquet").select("qid", pl.col("spectra").list.len().alias("n_scans")),
            on="qid",
            how="left",
        )
    )
    qdf = pl.DataFrame({"qid": qids, "rr_iso": rr_iso, "rk_iso": rk_iso, "rr_k2": rr_k2, "rk_k2": rk_k2, "rr_r_only": rr_r_only}).join(
        q_meta, on="qid", how="left"
    )

    def _stats(sub: pl.DataFrame) -> dict:
        a = sub["rr_iso"].to_numpy()
        b = sub["rr_k2"].to_numpy()
        rka = sub["rk_iso"].to_numpy()
        return {
            "n": len(a),
            "iso_mrr25": round(float(a.mean()), 4),
            "k2_mrr25": round(float(b.mean()), 4),
            "delta": _paired_boot(a, b),
            "iso_top1": round(float((rka == 1).mean()), 4),
            "k2_top1": round(float((sub["rk_k2"].to_numpy() == 1).mean()), 4),
            "iso_r2_5": round(float(((rka >= 2) & (rka <= 5)).mean()), 4),
            "iso_r6_25": round(float(((rka >= 6) & (rka <= 25)).mean()), 4),
            "iso_r26p": round(float((rka > 25).mean()), 4),
            "r_only_mrr25": round(float(sub["rr_r_only"].to_numpy().mean()), 4),
        }

    rep: dict = {
        "overall": _stats(qdf),
        "calibration_iso": _calibration_metrics(df, "score"),
        "calibration_k2": _calibration_metrics(df, "k2_score"),
        "tan_ge_0.8": _stats(qdf.filter(pl.col("nn_db") >= 0.8)),
        "tan_0.6_0.8": _stats(qdf.filter((pl.col("nn_db") >= 0.6) & (pl.col("nn_db") < 0.8))),
        "tan_lt_0.6": _stats(qdf.filter(pl.col("nn_db") < 0.6)),
        "heavy_ge_40": _stats(qdf.filter(pl.col("heavy") >= 40)),
        "heavy_lt_40": _stats(qdf.filter(pl.col("heavy") < 40)),
        "scans_1": _stats(qdf.filter(pl.col("n_scans") == 1)),
        "scans_2_4": _stats(qdf.filter((pl.col("n_scans") >= 2) & (pl.col("n_scans") <= 4))),
        "scans_5p": _stats(qdf.filter(pl.col("n_scans") >= 5)),
    }

    # Seen-vs-unseen DB rival leak audit (red-team P0 check against training list keys)
    audit_lp = lists_audit_path if lists_audit_path is not None else (KMINE2 / "lists_r0.parquet")
    r0_keys = set(pl.read_parquet(audit_lp, columns=["key"])["key"].drop_nulls().unique().to_list())
    neg = df.filter((~pl.col("is_true")) & pl.col("r_iso").is_not_null())
    seen_flag = neg["ik14"].is_in(list(r0_keys)).to_numpy()
    r_vals = neg["r_iso"].to_numpy()
    r_sd = float(np.std(r_vals)) + 1e-12
    rep["seen_rival_audit"] = {
        "n_seen": int(seen_flag.sum()),
        "n_unseen": int((~seen_flag).sum()),
        "mean_r_seen": round(float(r_vals[seen_flag].mean()), 5) if seen_flag.any() else None,
        "mean_r_unseen": round(float(r_vals[~seen_flag].mean()), 5) if (~seen_flag).any() else None,
        "diff_in_sd": round(float((r_vals[seen_flag].mean() - r_vals[~seen_flag].mean()) / r_sd), 4) if seen_flag.any() else None,
    }

    # Permuted spectrum control (rho_perm & spectrum_info)
    if perm_path is not None and perm_path.exists():
        psc = pl.read_parquet(perm_path)
        if "r_iso" not in psc.columns:
            psc = psc.with_columns(pl.col("score").alias("r_iso"))
        psc = psc.rename({"score": "perm_score", "r_iso": "perm_r_iso"})
        j = df.join(psc.select("qid", "ik14", "perm_score", "perm_r_iso"), on=["qid", "ik14"], how="inner")
        rhos_s, rhos_r = [], []
        info_nats = []
        for _, grp in j.group_by("qid"):
            s1 = grp["score"].to_numpy()
            s2 = grp["perm_score"].to_numpy()
            ok = np.isfinite(s1) & np.isfinite(s2)
            if ok.sum() >= 5 and np.std(s1[ok]) > 1e-8 and np.std(s2[ok]) > 1e-8:
                rhos_s.append(float(spearmanr(s1[ok], s2[ok]).statistic))
            r1 = grp["r_iso"].to_numpy()
            r2 = grp["perm_r_iso"].to_numpy()
            okr = np.isfinite(r1) & np.isfinite(r2)
            if okr.sum() >= 5 and np.std(r1[okr]) > 1e-8 and np.std(r2[okr]) > 1e-8:
                rhos_r.append(float(spearmanr(r1[okr], r2[okr]).statistic))
            # Softmax log-prob of truth under right vs perm (unit temperature)
            tr = grp["is_true"].to_numpy().astype(bool)
            if tr.any() and ok.sum() >= 2:
                x1 = s1[ok] - np.max(s1[ok])
                lp1 = np.max(x1[tr[ok]]) - np.log(np.sum(np.exp(x1)))
                x2 = s2[ok] - np.max(s2[ok])
                lp2 = np.max(x2[tr[ok]]) - np.log(np.sum(np.exp(x2)))
                info_nats.append(float(lp1 - lp2))
        _, rr_perm, _ = _eval_rr_per_query(j, "perm_score")
        perm_mrr = float(rr_perm.mean())
        gate_lim = max_perm_mrr if (max_perm_mrr is not None and max_perm_mrr > 0.0) else None
        gate_passed = True if gate_lim is None else bool(perm_mrr <= gate_lim)
        rep["perm_control"] = {
            "perm_mrr25": round(perm_mrr, 4),
            "median_rho_score": round(float(np.median(rhos_s)), 4) if rhos_s else None,
            "median_rho_r_iso": round(float(np.median(rhos_r)), 4) if rhos_r else None,
            "mean_info_nats_tau1": round(float(np.mean(info_nats)), 4) if info_nats else None,
            "gate_max_mrr": gate_lim,
            "gate_passed": gate_passed,
        }

    print(json.dumps(rep, indent=2), flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, indent=2) + "\n")
    if "perm_control" in rep and not rep["perm_control"]["gate_passed"]:
        raise RuntimeError(
            f"PERM GATE FAILED: perm_mrr25={rep['perm_control']['perm_mrr25']:.4f} "
            f"> max_perm_mrr={rep['perm_control']['gate_max_mrr']:.4f} (pos-0 or non-spectral leak suspected!)"
        )


def report_w1(scores_path: Path, out_json: Path | None = None) -> None:
    """Standalone same-formula report on `data/e2s/omni/w1` by `(pool, class)` and mass band (`>=650 Da`)."""
    t = pl.read_parquet(W1 / "table.parquet", columns=["qid", "ik14", "formula", "is_true", "ok"])
    k2 = pl.read_parquet(W1 / "scores/omni-kin2.parquet", columns=["qid", "ik14", "score"]).rename({"score": "k2_score"})
    sc = pl.read_parquet(scores_path)
    if "r_iso" not in sc.columns:
        sc = sc.with_columns(pl.col("score").alias("r_iso"))

    # Query metadata (pool, cls, member, truth_formula -> exact monoisotopic mass) from ranker lab queries table
    from casmi.chem import formula_mass, parse_formula

    q_meta = pl.read_parquet(
        ROOT / "data/tmp/ranker_20261121/queries.parquet",
        columns=["qid", "pool", "cls", "member", "truth_formula"],
    ).with_columns(pl.col("qid").cast(pl.UInt32))
    masses = [formula_mass(parse_formula(f)) if f else float("nan") for f in q_meta["truth_formula"].to_list()]
    q_meta = q_meta.with_columns(pl.Series("query_mass", masses, dtype=pl.Float64))

    # Dedup per (qid, ik14) and evaluate within truth-present formula groups (t already holds truth-present formula rows!)
    df = t.join(k2, on=["qid", "ik14"], how="left").join(
        sc.select("qid", "ik14", "score", "r_iso"), on=["qid", "ik14"], how="left"
    )
    qids, rr_iso, rk_iso = _eval_rr_per_query(df, "score")
    _, rr_k2, rk_k2 = _eval_rr_per_query(df, "k2_score")
    _, rr_r, _ = _eval_rr_per_query(df, "r_iso")

    qdf = pl.DataFrame(
        {"qid": qids, "rr_iso": rr_iso, "rk_iso": rk_iso, "rr_k2": rr_k2, "rk_k2": rk_k2, "rr_r": rr_r}
    ).join(q_meta, on="qid", how="left")

    def _stats(sub: pl.DataFrame) -> dict:
        if sub.height == 0:
            return {"n": 0}
        a = sub["rr_iso"].to_numpy()
        b = sub["rr_k2"].to_numpy()
        return {
            "n": len(a),
            "iso_mrr25": round(float(a.mean()), 4),
            "k2_mrr25": round(float(b.mean()), 4),
            "delta": _paired_boot(a, b),
            "iso_top1": round(float((sub["rk_iso"].to_numpy() == 1).mean()), 4),
            "k2_top1": round(float((sub["rk_k2"].to_numpy() == 1).mean()), 4),
            "r_only_mrr25": round(float(sub["rr_r"].to_numpy().mean()), 4),
        }

    rep: dict = {
        "overall": _stats(qdf),
        "np_non": _stats(qdf.filter((pl.col("pool") == "np") & (~pl.col("member").fill_null(True)))),
        "np_pub_C2_C3": _stats(qdf.filter(pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]))),
        "np_pub_ge650": _stats(
            qdf.filter(
                pl.col("pool").is_in(["np", "pub"])
                & pl.col("cls").is_in(["C2", "C3"])
                & (pl.col("query_mass") >= 650.0)
            )
        ),
        "np_pub_lt650": _stats(
            qdf.filter(
                pl.col("pool").is_in(["np", "pub"])
                & pl.col("cls").is_in(["C2", "C3"])
                & (pl.col("query_mass") < 650.0)
            )
        ),
        "by_cell": {},
    }
    for pool_name in ("np", "pub", "e180"):
        for cls_name in ("C1", "C2", "C3"):
            sub = qdf.filter((pl.col("pool") == pool_name) & (pl.col("cls") == cls_name))
            if sub.height > 0:
                rep["by_cell"][f"{pool_name}/{cls_name}"] = _stats(sub)

    print(json.dumps(rep, indent=2), flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, indent=2) + "\n")


def report_h1(scores_path: Path, bags_dir: Path, out_json: Path | None = None) -> None:
    """Report IsoFormer standalone performance on frozen `h1-k128` / `h1-full` (primary multi-formula + same_formula,
    >=550 Da, minor adducts) against `omni_total`, `h1_release_stage2_2q`, and `stage2_score`."""
    bags = pl.read_parquet(bags_dir / "bags.parquet")
    lists = pl.read_parquet(bags_dir / "lists_s3.parquet")
    base = pl.read_parquet(bags_dir / "baselines.parquet")
    sc = pl.read_parquet(scores_path)

    df = (
        lists.select("bag_id", "qid", "ik14", "key", "is_true")
        .join(base.select("bag_id", "ik14", "omni_total", "h1_release_stage2_2q", "stage2_score"), on=["bag_id", "ik14"], how="left")
        .join(sc.select("bag_id", "ik14", "score", "r_iso"), on=["bag_id", "ik14"], how="left")
        .join(bags.select("bag_id", "variant", "mass", "minor_adduct", "nn_tanimoto"), on="bag_id", how="left")
    )

    def _bag_rr(sub: pl.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = sub.sort("bag_id")
        bids = d["bag_id"].to_numpy()
        is_t = d["is_true"].to_numpy().astype(bool)
        vals = d[col].to_numpy().astype(np.float64)
        keys = d["key"].to_numpy().astype(str)
        starts = np.flatnonzero(np.r_[True, bids[1:] != bids[:-1]])
        rr = np.nan_to_num(grouped_rr(starts, is_t, vals, keys=keys), nan=0.0)
        rks = np.where(rr > 0, np.round(1.0 / np.maximum(rr, 1e-12)), 999.0)
        return bids[starts], rr, rks

    rep: dict = {}
    for var in ("primary", "same_formula"):
        sub = df.filter(pl.col("variant") == var)
        if sub.height == 0:
            continue
        bids, rr_iso, rk_iso = _bag_rr(sub, "score")
        _, rr_r, _ = _bag_rr(sub, "r_iso")
        _, rr_omni, _ = _bag_rr(sub, "omni_total")
        _, rr_rel, _ = _bag_rr(sub, "h1_release_stage2_2q")
        _, rr_st2, _ = _bag_rr(sub, "stage2_score")
        qdf = pl.DataFrame({
            "bag_id": bids,
            "rr_iso": rr_iso,
            "rk_iso": rk_iso,
            "rr_r": rr_r,
            "rr_omni": rr_omni,
            "rr_rel": rr_rel,
            "rr_st2": rr_st2,
        }).join(bags.select("bag_id", "mass", "minor_adduct", "nn_tanimoto"), on="bag_id", how="left")

        def _blk(s: pl.DataFrame) -> dict:
            if s.height == 0:
                return {"n": 0}
            a = s["rr_iso"].to_numpy()
            return {
                "n": len(a),
                "iso_mrr25": round(float(a.mean()), 4),
                "iso_top1": round(float((s["rk_iso"].to_numpy() == 1).mean()), 4),
                "r_only_mrr25": round(float(s["rr_r"].to_numpy().mean()), 4),
                "omni_total_mrr25": round(float(s["rr_omni"].to_numpy().mean()), 4),
                "h1_rel_2q_mrr25": round(float(s["rr_rel"].to_numpy().mean()), 4),
                "stage2_score_mrr25": round(float(s["rr_st2"].to_numpy().mean()), 4),
                "delta_vs_omni": _paired_boot(a, s["rr_omni"].to_numpy()),
                "delta_vs_rel2q": _paired_boot(a, s["rr_rel"].to_numpy()),
                "delta_vs_stage2": _paired_boot(a, s["rr_st2"].to_numpy()),
            }

        rep[var] = {
            "overall": _blk(qdf),
            "mass_ge_550": _blk(qdf.filter(pl.col("mass") >= 550.0)),
            "mass_lt_550": _blk(qdf.filter(pl.col("mass") < 550.0)),
            "minor_adduct": _blk(qdf.filter(pl.col("minor_adduct").fill_null(False))),
            "major_adduct": _blk(qdf.filter(~pl.col("minor_adduct").fill_null(False))),
        }

    print(json.dumps(rep, indent=2), flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="IsoFormer evaluation & reporting")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("score-table")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--table", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--pool", default="")
    sp.add_argument("--mode", choices=("full", "full-ctx", *FIXED_CONTEXT_MODES, "topk", "topk-plus-random", "union-topk"),
                    default="full")
    sp.add_argument("--proposal", default="")
    sp.add_argument("--partner-proposal", default="")
    sp.add_argument("--backbone-ckpt", type=Path)
    sp.add_argument("--nomination", default="")
    sp.add_argument("--topk", type=int, default=64)
    sp.add_argument("--extra-random", type=int, default=0)
    sp.add_argument("--max-units", type=int, default=2)
    sp.add_argument("--hits", type=int, default=32)
    sp.add_argument("--p-max-eval", type=int, default=0)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--fp-sidecar", default="", help="optional CSR CountFP sidecar directory for MolContrastiveHead")

    mp = sub.add_parser("merge-w1")
    mp.add_argument("--w1", required=True)
    mp.add_argument("--w1-rest", required=True)
    mp.add_argument("--out", required=True)

    rp = sub.add_parser("report-np500")
    rp.add_argument("--scores", required=True)
    rp.add_argument("--perm", default="")
    rp.add_argument("--out-json", default="")
    rp.add_argument("--lists-audit", default="")
    rp.add_argument("--max-perm-mrr", type=float, default=0.11, help="Hard perm-MRR gate (<=0 disables)")

    wp = sub.add_parser("report-w1")
    wp.add_argument("--scores", required=True)
    wp.add_argument("--out-json", default="")

    hp = sub.add_parser("report-h1")
    hp.add_argument("--scores", required=True)
    hp.add_argument("--bags-dir", default="data/tmp/iso_unified_20261124/eval/h1-k128")
    hp.add_argument("--out-json", default="")

    bp = sub.add_parser("score-bags")
    bp.add_argument("--ckpt", required=True)
    bp.add_argument("--bags-dir", required=True)
    bp.add_argument("--table", default="")
    bp.add_argument("--source-map", default="", help="Comma-separated src=dir pairs for multi-source views (e.g. w1=...,w1-rest=...)")
    bp.add_argument("--out", required=True)
    bp.add_argument("--cands", type=int, default=128)
    bp.add_argument("--ctx-k", type=int, default=32)
    bp.add_argument("--max-units", type=int, default=1)
    bp.add_argument("--hits", type=int, default=32)
    bp.add_argument("--p-max-eval", type=int, default=0)
    bp.add_argument("--bag-lane", choices=("selection", "calibration"),
                    help="score only one signed held lane and issue its score receipt")
    bp.add_argument("--library-sidecar", action="append", default=[], metavar="SOURCE=DIR",
                    help="signed peak-evidence sidecar for this source (omit to ablate retrieval)")
    bp.add_argument("--fp-sidecar", action="append", default=[], metavar="[SOURCE=]DIR",
                    help="optional CSR CountFP sidecar directory (DIR or SOURCE=DIR)")
    bp.add_argument("--backbone-ckpt", type=Path, help="relocated frozen Omni checkpoint with matching SHA-256")
    bp.add_argument("--backbone-sha256", help="independently pinned SHA-256 for the relocated backbone")
    bp.add_argument("--also-norag-out", default="",
                    help="emit the matching library-ablated parquet + receipt reusing the same backbone extraction")

    su = sub.add_parser("score-suite")
    su.add_argument("--ckpt", required=True)
    su.add_argument("--spec", required=True, help="JSON file containing a list of score-bags/score-table job dicts")
    su.add_argument("--backbone-ckpt", type=Path)
    su.add_argument("--backbone-sha256")

    args = p.parse_args(argv)
    if args.cmd == "score-table":
        score_table(
            Path(args.ckpt),
            Path(args.table),
            Path(args.out),
            pool=args.pool,
            mode=args.mode,
            proposal_path=Path(args.proposal) if args.proposal else None,
            partner_proposal_path=Path(args.partner_proposal) if args.partner_proposal else None,
            nomination_path=Path(args.nomination) if args.nomination else None,
            topk=args.topk,
            extra_random=args.extra_random,
            max_units=args.max_units,
            hits=args.hits,
            p_max_override=args.p_max_eval,
            seed=args.seed,
            backbone_ckpt=args.backbone_ckpt,
            fp_sidecar_path=Path(args.fp_sidecar) if args.fp_sidecar else None,
        )
    elif args.cmd == "score-bags":
        tmap: dict[str, Path] = {}
        if args.table:
            tmap["default"] = Path(args.table)
        if args.source_map:
            for item in args.source_map.split(","):
                k, v = item.split("=", 1)
                tmap[k.strip()] = Path(v.strip())
        library_map = {}
        for item in args.library_sidecar:
            source, separator, directory = item.partition("=")
            if not separator or not source or not directory or source in library_map:
                p.error("--library-sidecar requires a unique SOURCE=DIR")
            library_map[source] = Path(directory)
        fp_map = {}
        for item in args.fp_sidecar:
            if "=" in item:
                source, _, directory = item.partition("=")
            else:
                source, directory = "default", item
            if not source or not directory or source in fp_map:
                p.error("--fp-sidecar requires unique [SOURCE=]DIR")
            fp_map[source] = Path(directory)
        score_bags(
            Path(args.ckpt),
            Path(args.bags_dir),
            tmap,
            Path(args.out),
            cands=args.cands,
            ctx_k=args.ctx_k,
            max_units=args.max_units,
            hits=args.hits,
            p_max_override=args.p_max_eval,
            library_map=library_map,
            fp_map=fp_map or None,
            bag_lane=args.bag_lane,
            backbone_ckpt=args.backbone_ckpt,
            backbone_sha256=args.backbone_sha256,
            also_norag_out=Path(args.also_norag_out) if args.also_norag_out else None,
        )
    elif args.cmd == "score-suite":
        jobs = json.loads(Path(args.spec).read_text())
        if not isinstance(jobs, list) or not jobs:
            p.error("--spec must contain a non-empty JSON list of jobs")
        score_suite(
            Path(args.ckpt),
            jobs,
            backbone_ckpt=args.backbone_ckpt,
            backbone_sha256=args.backbone_sha256,
        )
    elif args.cmd == "merge-w1":
        merge_w1(Path(args.w1), Path(args.w1_rest), Path(args.out))
    elif args.cmd == "report-np500":
        report_np500(
            Path(args.scores),
            Path(args.perm) if args.perm else None,
            Path(args.out_json) if args.out_json else None,
            Path(args.lists_audit) if args.lists_audit else None,
            max_perm_mrr=args.max_perm_mrr if args.max_perm_mrr > 0 else None,
        )
    elif args.cmd == "report-h1":
        report_h1(
            Path(args.scores),
            Path(args.bags_dir),
            Path(args.out_json) if args.out_json else None,
        )
    else:
        report_w1(
            Path(args.scores),
            Path(args.out_json) if args.out_json else None,
        )


if __name__ == "__main__":
    main()
