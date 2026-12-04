"""Train `IsoRefine v2` (Mixed-Batch Co-Trained Distill COCONUT+LOTUS + Real `WriterPack`, `ls=0.0`).

Fixes the 4 root causes diagnosed in Track H `IsoRefine v1.1`:
  1. True mixed-batch co-training (`MixedIsomerBatches`): EVERY micro-batch mixes BOTH distilled
     COCONUT+LOTUS `timsTOF` NPs (`source=1`) AND strictly V4-clean real `WriterPack` spectra (`source=0`)
     with anti-memorization per-bucket ratios (`b0: 48/48`, `b1: 40/24`, `b2: 28/4` -> ~59% distill / ~41% real).
  2. Calibrated `Atom-pLDDT` noise (`mu ~ U(0.25, 0.90)` -> exact AUROC `0.64..0.90` matching real `Atom-pLDDT`,
     logit shift jitter `N(0, 0.35)`), heavy-atom-only `c_feat` via `token_is_atom`, and query-level error-map
     dropout (`p=0.25`) + per-seed dropout (`p=0.15`) so ONE checkpoint excels BOTH `+Atom-pLDDT` AND `no_errmap`.
  3. Bucket-stratified `b0/b1/b2` exact `FindMCS` error maps (including heavy `b2` NPs!) + richer seed-difficulty
     mixing across all `NB_K=8` same-formula isomers (`hard_seed_mix_prob=0.35`).
  4. Strictly disjoint internal validation (`256` real + `256` distilled medium/heavy NPs excluded from training)
     for `best.pt` selection, keeping ALL 3 eval panels (`z_np`, `W1 C3/np`, `envnp_250`) 100% blind even to
     checkpoint selection (while passively logging `z_np` real/shuf/noseed NLL as a diagnostic).

Speed & Hygiene:
  - ZERO per-step CUDA->CPU `.item()` syncs (on-device loss accumulation).
  - Static 3-bucket shapes (`96/64/32`), `torch.compile`, `bf16` autocast, `AdamW(fused=True)`,
    EMA (`0.996`) via `torch._foreach_lerp_`, pinned async DataLoader prefetching.

ZERO NIST, ZERO `pc_sids`, ZERO sealed `H2` access, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import RDLogger
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.distill.isomer_pairs import DistillPairsStore, RealPairsStore  # noqa: E402
from casmi.distill.store import DEFAULT_DISTILL_DIR  # noqa: E402
from casmi.writer.isorefine import (  # noqa: E402
    ISOREFINE_BUCKETS,
    IsoBucket,
    IsoRefineShape,
    IsoRefineWriter,
    MixedIsomerBatches,
    apply_isorefine_perturbations,
)
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_SPECUNI_DATA10X,
    DEFAULT_WPACK,
    SpecUniTrunkWrapper,
    build_v4_clean_wpack_filter,
    gpu_buf_views,
)
from scripts.writer.train_isorefine_v1 import (  # noqa: E402
    DEFAULT_SPECGEN_V4_BEST,
    _build_znp_val_cache,
    eval_znp_isorefine_nll,
)

RDLogger.DisableLog("rdApp.*")


def _load_real_np_keys(data_root: Path) -> set[str]:
    """Load strictly allowed COCONUT+LOTUS ik14 keys (ZERO NIST, ZERO pc_sids) to upweight real NPs in wpack."""
    st_p = data_root / "data/db/structures.parquet"
    df = (
        pl.scan_parquet(st_p)
        .filter(pl.col("in_coconut") | pl.col("in_lotus"))
        .select("ik14")
        .unique()
        .collect()
    )
    return set(df["ik14"].to_list())


def _select_disjoint_internal_val(
    distill_pairs_dir: Path,
    real_pairs_dir: Path,
    pack: WriterPack,
    v4_filter_path: Path,
    *,
    real_np_keys: set[str] | None = None,
    seed: int = 20261204,
) -> tuple[list[int], list[int]]:
    """Deterministically pick strictly disjoint internal validation molecules (`256` distilled + `256` real).

    Stratifies across `b0/b1/b2` with preference for MCS-labeled NPs so internal validation measures BOTH
    error-map-guided AND `no_errmap` refinement across medium and heavy NPs without touching `z_np`/`W1`/`envnp`.
    """
    rng = np.random.default_rng(seed + 17)

    # 1. Distilled internal val: 64 b0 + 96 b1 + 96 b2 (preferring MCS-labeled NPs)
    dp = DistillPairsStore(distill_pairs_dir)
    mol_ok = np.asarray(dp.mol_ok, dtype=np.bool_)
    tlen = np.asarray(dp.tok_len, dtype=np.int32)
    has_nb = np.asarray(dp.nb_mol[:, 0], dtype=np.int32) >= 0
    has_mcs = (np.asarray(dp.mcs_off[1:]) - np.asarray(dp.mcs_off[:-1])) > 0
    elig_d = mol_ok & has_nb

    val_d: list[int] = []
    for (lo, hi, target) in ((1, 56, 64), (57, 88, 96), (89, 162, 96)):
        in_b = elig_d & (tlen >= lo) & (tlen <= hi)
        mcs_idx = np.flatnonzero(in_b & has_mcs)
        all_idx = np.flatnonzero(in_b & (~has_mcs))
        n_m = min(len(mcs_idx), int(target * 0.75))
        chosen = []
        if n_m > 0:
            chosen.extend(rng.choice(mcs_idx, size=n_m, replace=False).tolist())
        rem = target - len(chosen)
        if rem > 0 and len(all_idx) > 0:
            chosen.extend(rng.choice(all_idx, size=min(rem, len(all_idx)), replace=False).tolist())
        val_d.extend(int(x) for x in chosen)

    # 2. Real V4-clean internal val: 128 b0 + 112 b1 + 16 b2 (preferring MCS-labeled & e180 owners)
    rp = RealPairsStore(real_pairs_dir)
    filt = np.load(v4_filter_path)
    clean_mols = np.asarray(filt["mols"], dtype=np.int64)
    clean_off = np.asarray(filt["off"], dtype=np.int64)
    wmol_to_cpos = np.full(len(pack.m_formula), -1, dtype=np.int32)
    wmol_to_cpos[clean_mols] = np.arange(len(clean_mols), dtype=np.int32)

    sp0 = np.asarray(pack.m_sp[:-1], dtype=np.int64)
    can_len = (np.asarray(pack.sp_off[sp0 + 1]) - np.asarray(pack.sp_off[sp0])).astype(np.int32)
    mol_keys = pack.molecules["key"].to_list()
    np_keys = real_np_keys or set()
    owners = np.asarray(rp.owner_wpack_mol, dtype=np.int32)
    seed_off = np.asarray(rp.seed_off, dtype=np.int64)
    seed_mcs = np.asarray(rp.seed_mcs_idx, dtype=np.int32)

    # Prefer genuine real COCONUT+LOTUS NPs in internal validation so checkpoint selection tracks NP quality!
    real_by_b: dict[int, tuple[list[int], list[int]]] = {0: ([], []), 1: ([], []), 2: ([], [])}
    for oi, wm in enumerate(owners.tolist()):
        cpos = int(wmol_to_cpos[wm])
        if cpos < 0 or (clean_off[cpos + 1] - clean_off[cpos]) <= 0:
            continue
        s0, s1 = int(seed_off[oi]), int(seed_off[oi + 1])
        if s1 <= s0:
            continue
        ln = int(can_len[wm])
        if ln <= 56:
            bi = 0
        elif ln <= 88:
            bi = 1
        elif ln <= 162:
            bi = 2
        else:
            continue
        is_np = mol_keys[wm] in np_keys
        has_m = bool((seed_mcs[s0:s1] >= 0).any())
        real_by_b[bi][0 if (is_np or has_m) else 1].append(int(wm))

    val_r: list[int] = []
    for bi, target in ((0, 128), (1, 112), (2, 16)):
        mcs_l, nomcs_l = real_by_b[bi]
        # Keep <= 20% of tiny b2 pool in val so >=80% stays in training
        cap = min(target, max(4, (len(mcs_l) + len(nomcs_l)) // 5)) if bi == 2 else target
        n_m = min(len(mcs_l), int(cap * 0.75))
        chosen = []
        if n_m > 0:
            chosen.extend(rng.choice(mcs_l, size=n_m, replace=False).tolist())
        rem = cap - len(chosen)
        if rem > 0 and len(nomcs_l) > 0:
            chosen.extend(rng.choice(nomcs_l, size=min(rem, len(nomcs_l)), replace=False).tolist())
        val_r.extend(int(x) for x in chosen)

    return sorted(set(val_d)), sorted(set(val_r))


def _build_internal_val_batches(
    distill_dir: Path,
    distill_pairs_dir: Path,
    wpack_dir: Path,
    real_pairs_dir: Path,
    v4_filter_path: Path,
    config,
    val_d_mols: list[int],
    val_r_wmols: list[int],
    *,
    batch_size: int = 32,
    seed: int = 20261204,
) -> tuple[list[tuple[str, torch.Tensor]], dict]:
    """Pre-materialize deterministic internal validation batches (`distill` + `real`) ONCE at startup."""
    helper = MixedIsomerBatches(
        distill_dir,
        distill_pairs_dir,
        wpack_dir,
        real_pairs_dir,
        v4_filter_path,
        config,
        hard_seed_mix_prob=0.25,
        distill_source0_prob=1.0,  # Evaluate distilled NPs through the exact test-time source=0 pathway!
        seed=seed + 999,
        steps=1,
    )
    helper._prepare()
    assert helper._pack is not None and helper._rpairs is not None
    pad_id = helper._pack.vocab.pad
    val_bucket = IsoBucket(config.max_len, batch_size)
    shape = IsoRefineShape(val_bucket, config)
    layout = shape.layout()[0]
    rng = np.random.default_rng(seed + 555)

    w2o = np.asarray(helper._rpairs.wpack_to_owner, dtype=np.int32)
    val_r_oi = [int(w2o[wm]) for wm in val_r_wmols if 0 <= wm < len(w2o) and int(w2o[wm]) >= 0]

    batches: list[tuple[str, torch.Tensor]] = []
    for a in range(0, len(val_d_mols), batch_size):
        chunk = val_d_mols[a : a + batch_size]
        if len(chunk) < batch_size:
            continue
        buf, v = shape.empty(pad_id)
        for i, m in enumerate(chunk):
            helper._fill_distill_row(i, int(m), val_bucket, v, rng)
        batches.append(("distill", torch.from_numpy(buf)))

    for a in range(0, len(val_r_oi), batch_size):
        chunk = val_r_oi[a : a + batch_size]
        if len(chunk) < batch_size:
            continue
        buf, v = shape.empty(pad_id)
        for i, oi in enumerate(chunk):
            helper._fill_real_row(i, int(oi), val_bucket, v, rng)
        batches.append(("real", torch.from_numpy(buf)))

    return batches, layout


@torch.no_grad()
def eval_internal_val_nll(
    model: IsoRefineWriter,
    trunk: SpecUniTrunkWrapper,
    val_batches: list[tuple[str, torch.Tensor]],
    val_layout: dict,
    pad_id: int,
    device: torch.device,
    *,
    seed: int = 20261204,
) -> dict[str, float]:
    """Evaluate strictly disjoint internal val NLL on BOTH `real` and `distill`, BOTH `+errmap` and `no_errmap`."""
    model.eval()
    g_eval = torch.Generator(device=device).manual_seed(seed + 4242)
    token_is_atom = model.err_adapter.token_is_atom
    accs: dict[str, list[np.ndarray]] = {
        "real_err": [],
        "real_noerr": [],
        "distill_err": [],
        "distill_noerr": [],
    }
    for kind, raw_cpu in val_batches:
        raw_gpu = raw_cpu.to(device, non_blocking=True)
        views = gpu_buf_views(raw_gpu, val_layout)
        tokens = views["tokens"].long()
        formula = views["formula"]
        ev_base = {k: views[k] for k in views if k not in ("tokens", "formula")}

        ev_err = apply_isorefine_perturbations(
            ev_base,
            pad_id,
            err_drop_prob=0.0,
            query_err_drop_prob=0.0,
            seed_drop_prob=0.0,
            ce_drop_prob=0.0,
            calibrate_mcs_noise=True,
            mu_range=(0.40, 0.70),  # Mid-range matching real Atom-pLDDT AUROC ~0.72..0.84
            bias_jitter=0.20,
            token_is_atom=token_is_atom,
            generator=g_eval,
        )
        ev_noerr = dict(ev_base)
        ev_noerr["c_tok_err"] = torch.zeros_like(ev_base["c_tok_err"])
        ev_noerr["c_err_valid"] = torch.zeros_like(ev_base["c_err_valid"])
        if "c_feat" in ev_noerr:
            cf = ev_noerr["c_feat"].clone()
            cf[..., 0] = 0.5
            cf[..., 1] = 0.5
            ev_noerr["c_feat"] = cf

        targets = tokens[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            qp, pv = trunk.encode_writer_evidence(ev_base)
            lg_err = model.forward_v4(tokens[:, :-1], formula, ev_err, specuni_qp=qp, specuni_mask=pv)
            lg_noerr = model.forward_v4(tokens[:, :-1], formula, ev_noerr, specuni_qp=qp, specuni_mask=pv)

        for lg, sub in ((lg_err, f"{kind}_err"), (lg_noerr, f"{kind}_noerr")):
            el = F.cross_entropy(
                lg.float().reshape(-1, lg.shape[-1]),
                targets.reshape(-1),
                ignore_index=pad_id,
                reduction="none",
            ).view_as(targets)
            accs[sub].append(el.sum(dim=1).cpu().numpy())

    out: dict[str, float] = {}
    for k, lst in accs.items():
        arr = np.concatenate(lst) if lst else np.array([999.0])
        out[f"med_{k}"] = round(float(np.median(arr)), 4)
        out[f"mean_{k}"] = round(float(arr.mean()), 4)
    real_comb = 0.5 * (out["med_real_err"] + out["med_real_noerr"])
    dist_comb = 0.5 * (out["med_distill_err"] + out["med_distill_noerr"])
    out["select_nll"] = round(float(0.5 * real_comb + 0.5 * dist_comb), 4)
    out["err_gain_real"] = round(float(out["med_real_noerr"] - out["med_real_err"]), 4)
    out["err_gain_distill"] = round(float(out["med_distill_noerr"] - out["med_distill_err"]), 4)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train IsoRefine v2 (Mixed-Batch Co-Trained Distill+Real Refiner)")
    ap.add_argument("--init-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECGEN_V4_BEST)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--distill-dir", type=Path, default=DATA_ROOT / DEFAULT_DISTILL_DIR)
    ap.add_argument("--pairs-dir", type=Path, default=DATA_ROOT / "data/tmp/isorefine_v2_20261204/isomer_pairs")
    ap.add_argument("--specuni-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECUNI_DATA10X)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--analog-store", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_STORE)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--lr-err", type=float, default=3.5e-4)
    ap.add_argument("--lr-ctx", type=float, default=1.5e-4)
    ap.add_argument("--lr-decoder", type=float, default=5.0e-6)
    ap.add_argument("--lr-encoder", type=float, default=5.0e-6)
    ap.add_argument("--l2-sp", type=float, default=0.05, help="L2-SP anchor strength keeping enc/dec close to SpecGen v4 MaxRL calibration")
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--query-err-drop-prob", type=float, default=0.25)
    ap.add_argument("--err-drop-prob", type=float, default=0.15)
    ap.add_argument("--seed-drop-prob", type=float, default=0.20)
    ap.add_argument("--ce-drop-prob", type=float, default=0.25)
    ap.add_argument("--mu-lo", type=float, default=0.25)
    ap.add_argument("--mu-hi", type=float, default=0.90)
    ap.add_argument("--bias-jitter", type=float, default=0.35)
    ap.add_argument("--mcs-sample-prob", type=float, default=0.45)
    ap.add_argument("--hard-seed-mix-prob", type=float, default=0.35)
    ap.add_argument("--distill-source0-prob", type=float, default=0.50)
    ap.add_argument("--real-np-weight", type=float, default=8.0)
    ap.add_argument("--bucket-probs", type=str, default="0.35,0.35,0.30")
    ap.add_argument("--bucket-distill-rows", type=str, default="72,50,29")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    os.chdir(DATA_ROOT)
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    pack = WriterPack(args.pack)
    vocab = pack.vocab
    pad_id = vocab.pad

    # Strictly V4-clean real filter (asserts 0 overlap across all forbidden sets!)
    v4_filter_path = args.out / "v4_clean_filter.npz"
    _, _, _, v4_audit = build_v4_clean_wpack_filter(DATA_ROOT, pack, args.analog_store, save_path=v4_filter_path)
    (args.out / "v4_clean_audit.json").write_text(json.dumps(v4_audit, indent=2) + "\n")
    for k_ov, n_ov in v4_audit.get("overlap_counts", {}).items():
        if int(n_ov) != 0:
            raise RuntimeError(f"V4 clean audit FAILED: {k_ov}={n_ov}")

    model, _ = IsoRefineWriter.from_checkpoint(args.init_ckpt, device=device)
    trunk = SpecUniTrunkWrapper(args.specuni_ckpt).to(device).eval()

    # Parameter groups: higher LR for AtomErrorAdapter + ctx_*, gentle LR for pretrained enc/dec
    err_params, ctx_params, dec_params, enc_params = [], [], [], []
    seen: set[int] = set()
    dec_prefixes = ("token.", "position.", "remaining.", "decoder.", "decoder_norm.", "output.")
    for name, p in model.named_parameters():
        if name.startswith(("formula_head.", "se_adapter.")) or name == "formula_unknown":
            p.requires_grad_(False)
            continue
        is_err = name.startswith(("err_adapter.", "specuni_adapter."))
        is_ctx = name.startswith(("ctx_", "peak_analog_"))
        is_dec = name.startswith(dec_prefixes)
        p.requires_grad_(True)
        if id(p) in seen:
            continue
        seen.add(id(p))
        if is_err:
            err_params.append(p)
        elif is_ctx:
            ctx_params.append(p)
        elif is_dec:
            dec_params.append(p)
        else:
            enc_params.append(p)

    b_probs = tuple(float(x.strip()) for x in args.bucket_probs.split(",") if x.strip())
    b_drows = tuple(int(x.strip()) for x in args.bucket_distill_rows.split(",") if x.strip())
    assert len(b_probs) == len(ISOREFINE_BUCKETS) and len(b_drows) == len(ISOREFINE_BUCKETS)

    print(
        f"[IsoRefine v2 (cotrain)] init={args.init_ckpt} | steps={args.steps} accum={args.grad_accum} | "
        f"ls={args.label_smoothing} | b_probs={b_probs} b_distill_rows={b_drows} | "
        f"mu=({args.mu_lo},{args.mu_hi}) q_err_drop={args.query_err_drop_prob} | "
        f"err={sum(p.numel() for p in err_params):,} ctx={sum(p.numel() for p in ctx_params):,} "
        f"dec={sum(p.numel() for p in dec_params):,} enc={sum(p.numel() for p in enc_params):,}",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_params = list(ema_model.parameters())
    src_params = list(model.parameters())

    # L2-SP anchor snapshot of pretrained SpecGen v4 enc+dec weights (prevents MaxRL calibration drift on OOD z_np!)
    sp_anchor_params: list[torch.nn.Parameter] = dec_params + enc_params
    sp_anchor_init: list[torch.Tensor] = (
        [p.detach().clone() for p in sp_anchor_params] if args.l2_sp > 0.0 else []
    )

    param_groups = []
    for params, lr in (
        (err_params, args.lr_err),
        (ctx_params, args.lr_ctx),
        (dec_params, args.lr_decoder),
        (enc_params, args.lr_encoder),
    ):
        if params:
            param_groups.append({"params": params, "lr": lr, "base_lr": lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, betas=(0.9, 0.95), fused=True)

    # Load real COCONUT+LOTUS NP keys to upweight genuine real NPs (4.7% of wpack) instead of synthetic e180!
    real_np_keys = _load_real_np_keys(DATA_ROOT)
    print(f"[IsoRefine v2] Loaded {len(real_np_keys):,} COCONUT+LOTUS NP keys for real-NP weighting ({args.real_np_weight}x)", flush=True)

    # Disjoint internal validation split (excluded from training!) + passive z_np diagnostic
    val_d_mols, val_r_wmols = _select_disjoint_internal_val(
        args.pairs_dir / "distill_pairs",
        args.pairs_dir / "real_pairs",
        pack,
        v4_filter_path,
        real_np_keys=real_np_keys,
        seed=args.seed,
    )
    print(
        f"[IsoRefine v2] Disjoint internal val: {len(val_d_mols)} distill NPs + {len(val_r_wmols)} real V4-clean mols",
        flush=True,
    )
    int_val_batches, int_val_layout = _build_internal_val_batches(
        args.distill_dir,
        args.pairs_dir / "distill_pairs",
        args.pack,
        args.pairs_dir / "real_pairs",
        v4_filter_path,
        model.config,
        val_d_mols,
        val_r_wmols,
        seed=args.seed,
    )
    znp_val_cache = _build_znp_val_cache(pack, vocab)

    init_int_m = eval_internal_val_nll(model, trunk, int_val_batches, int_val_layout, pad_id, device, seed=args.seed)
    init_znp_m = eval_znp_isorefine_nll(model, trunk, pack, znp_val_cache, device)
    print(f"[IsoRefine v2 step=0] int_val={json.dumps(init_int_m)}", flush=True)
    print(f"[IsoRefine v2 step=0] z_np_diag={json.dumps(init_znp_m)}", flush=True)

    # Mixed-batch co-training dataset (disjoint from internal val!)
    total_micro = args.steps * args.grad_accum
    shapes = tuple(IsoRefineShape(b, model.config) for b in ISOREFINE_BUCKETS)
    layouts = tuple(s.layout()[0] for s in shapes)
    dataset = MixedIsomerBatches(
        args.distill_dir,
        args.pairs_dir / "distill_pairs",
        args.pack,
        args.pairs_dir / "real_pairs",
        v4_filter_path,
        model.config,
        buckets=ISOREFINE_BUCKETS,
        bucket_probs=b_probs,
        bucket_distill_rows=b_drows,
        mcs_sample_prob=args.mcs_sample_prob,
        hard_seed_mix_prob=args.hard_seed_mix_prob,
        distill_source0_prob=args.distill_source0_prob,
        real_np_keys=real_np_keys,
        real_np_weight=args.real_np_weight,
        val_distill_mols=set(val_d_mols),
        val_real_wmols=set(val_r_wmols),
        seed=args.seed,
        steps=total_micro,
    )

    loader_kw: dict = {"batch_size": None, "shuffle": False, "num_workers": max(0, args.workers), "pin_memory": True}
    if args.workers > 0:
        loader_kw["multiprocessing_context"] = "spawn"
        loader_kw["prefetch_factor"] = 2
        loader_kw["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kw)

    if args.compile:
        trunk.compile_trunk(mode="default", dynamic=False)
        train_forward = torch.compile(model.forward_v4, mode="default", dynamic=False)
    else:
        train_forward = model.forward_v4
    gpu_gen = torch.Generator(device=device).manual_seed(args.seed + 777)
    token_is_atom = model.err_adapter.token_is_atom

    best_select_nll = float("inf")
    best_step = 0
    history: list[dict] = [{"step": 0, "int_val": init_int_m, "z_np_diag": init_znp_m}]

    def _save_ckpt(path: Path, m_obj: IsoRefineWriter, step_i: int, int_m: dict, znp_m: dict) -> None:
        torch.save(
            {
                "model": m_obj.state_dict(),
                "config": vars(m_obj.config),
                "vocab": vocab.tokens,
                "d_specuni": m_obj.d_specuni,
                "d_se": m_obj.d_se,
                "specuni_ckpt": str(args.specuni_ckpt),
                "init_ckpt": str(args.init_ckpt),
                "mode": "cotrain_v2",
                "step": int(step_i),
                "int_val_metrics": int_m,
                "z_np_diag_metrics": znp_m,
                "train_args": {
                    "steps": args.steps,
                    "grad_accum": args.grad_accum,
                    "bucket_probs": list(b_probs),
                    "bucket_distill_rows": list(b_drows),
                    "mu_range": [args.mu_lo, args.mu_hi],
                    "bias_jitter": args.bias_jitter,
                    "query_err_drop_prob": args.query_err_drop_prob,
                    "err_drop_prob": args.err_drop_prob,
                    "label_smoothing": args.label_smoothing,
                },
            },
            path,
        )

    _save_ckpt(args.out / "best.pt", ema_model, 0, init_int_m, init_znp_m)

    model.train()
    opt.zero_grad(set_to_none=True)
    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    tok_acc = torch.zeros((), device=device, dtype=torch.float32)
    step = 0
    micro_in_step = 0
    t_log = time.monotonic()

    with usage.Scope(whole=True) as scope:
        for b_idx, raw_cpu in loader:
            raw_gpu = raw_cpu.to(device, non_blocking=True)
            views = gpu_buf_views(raw_gpu, layouts[int(b_idx)])
            tokens = views["tokens"].long()
            formula = views["formula"]
            ev = {k: views[k] for k in views if k not in ("tokens", "formula")}

            ev = apply_isorefine_perturbations(
                ev,
                pad_id,
                err_drop_prob=args.err_drop_prob,
                query_err_drop_prob=args.query_err_drop_prob,
                seed_drop_prob=args.seed_drop_prob,
                ce_drop_prob=args.ce_drop_prob,
                calibrate_mcs_noise=True,
                mu_range=(args.mu_lo, args.mu_hi),
                bias_jitter=args.bias_jitter,
                token_is_atom=token_is_atom,
                generator=gpu_gen,
            )

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                qp, pv = trunk.encode_writer_evidence(ev)

            inp_tok = tokens[:, :-1]
            tgt_tok = tokens[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                logits = train_forward(inp_tok, formula, ev, specuni_qp=qp, specuni_mask=pv)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    tgt_tok.reshape(-1),
                    ignore_index=pad_id,
                    label_smoothing=float(args.label_smoothing),
                    reduction="mean",
                )

            (loss / float(args.grad_accum)).backward()
            n_valid_tok = (tgt_tok != pad_id).sum().float()
            loss_acc.add_(loss.detach() * n_valid_tok)
            tok_acc.add_(n_valid_tok)
            micro_in_step += 1

            if micro_in_step < args.grad_accum:
                continue

            step += 1
            micro_in_step = 0

            # Cosine LR schedule
            if step <= args.warmup:
                scale = float(step) / float(max(1, args.warmup))
            else:
                prog = float(step - args.warmup) / float(max(1, args.steps - args.warmup))
                scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale

            torch.nn.utils.clip_grad_norm_(
                [p for pg in opt.param_groups for p in pg["params"]], 1.0
            )
            opt.step()
            # Decoupled L2-SP anchor pull toward pretrained SpecGen v4 enc/dec (zero extra forward/backward cost!)
            if args.l2_sp > 0.0 and sp_anchor_params:
                with torch.no_grad():
                    # Pull proportional to backbone lr * l2_sp (decoupled weight decay toward theta_v4)
                    sp_step = min(0.05, float(args.l2_sp) * float(max(args.lr_decoder, args.lr_encoder)) * scale * 100.0)
                    if sp_step > 0.0:
                        torch._foreach_lerp_(sp_anchor_params, sp_anchor_init, sp_step)
            opt.zero_grad(set_to_none=True)

            # Fast EMA update (zero sync!)
            with torch.no_grad():
                d_ema = min(args.ema_decay, 1.0 - 1.0 / float(step + 10))
                torch._foreach_lerp_(ema_params, src_params, 1.0 - d_ema)

            if step == 10 or step % args.log_every == 0 or step == args.steps:
                mean_tok_nll = float((loss_acc / tok_acc.clamp(min=1.0)).item())
                loss_acc.zero_()
                tok_acc.zero_()
                dt = time.monotonic() - t_log
                t_log = time.monotonic()
                n_s = 10 if step == 10 else args.log_every
                print(
                    f"[IsoRefine v2 step {step:4d}/{args.steps}] "
                    f"tok_nll={mean_tok_nll:.4f} | lr_scale={scale:.3f} | "
                    f"{n_s / max(dt, 1e-6):.2f} step/s | wall={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                int_m = eval_internal_val_nll(
                    ema_model, trunk, int_val_batches, int_val_layout, pad_id, device, seed=args.seed
                )
                znp_m = eval_znp_isorefine_nll(ema_model, trunk, pack, znp_val_cache, device)
                history.append({"step": step, "int_val": int_m, "z_np_diag": znp_m})
                print(f"[IsoRefine v2 EVAL step={step}] int_val={json.dumps(int_m)}", flush=True)
                print(f"[IsoRefine v2 EVAL step={step}] z_np_diag={json.dumps(znp_m)}", flush=True)
                if int_m["select_nll"] < best_select_nll:
                    best_select_nll = float(int_m["select_nll"])
                    best_step = step
                    _save_ckpt(args.out / "best.pt", ema_model, step, int_m, znp_m)
                if step in (500, args.steps // 2):
                    _save_ckpt(args.out / f"step_{step}.pt", ema_model, step, int_m, znp_m)
                _save_ckpt(args.out / "last.pt", ema_model, step, int_m, znp_m)
                model.train()

            if step >= args.steps:
                break

    peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
    summary = {
        "mode": "cotrain_v2",
        "init_ckpt": str(args.init_ckpt),
        "steps": int(step),
        "best_step": int(best_step),
        "best_select_nll": round(best_select_nll, 4),
        "peak_vram_gib": peak_vram,
        "total_wall_s": round(time.monotonic() - t0, 2),
        "history": history,
        "scope": scope.report(),
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[IsoRefine v2] DONE: best_step={best_step} best_select_nll={best_select_nll:.4f} | "
        f"VRAM {peak_vram:.2f} GiB | wall {summary['total_wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
