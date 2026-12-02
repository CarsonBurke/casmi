"""SpecGen v3: Centered MaxRL + Frozen `SpecUni`-Verifier RIPO on Formula-Constrained Rollouts (Zero DPO).

Warm-starts from `SpecGen v2` `best.pt` (`data/tmp/specgen_v2_20261201/train/best.pt`) and optimizes
directly on its own `FormulaConstrainedGrammar` v2 rollouts (`G = 16` draws/query) over strictly
V4-clean real MS/MS queries (`50%` general `<450 Da` + `50%` heavy `>=450 Da`, `0` overlap across
all 8 forbidden sets, NEVER touching sealed H2):
  1. Centered MaxRL advantage (`arXiv 2602.02710` Algorithm 1) on binary exact-match or
     high-Tanimoto (`Tan >= 0.85`) discovery (zero-mean per query, no std normalization).
  2. Dense frozen `SpecUni` (`ll_fwd + r_cross`, `runs/specuni/data10x_v1_c1rag/ema_stage2b.pt`,
     `NoRAG`, `SpecDenoise ABC`) within-query z-normalized physics advantage with invalid-rollout
     and duplicate-wrong-key penalties, zero-disk in-memory scoring.
  3. RIPO Fisher-isometric probability-dependent clipping (`arXiv 2607.10169`, `delta = 0.05`,
     2 optimizer passes per rollout batch) + exact full-vocab categorical KL anchor (`beta_kl = 0.05`)
     to frozen `SpecGen v2` `best.pt`.

ZERO DPO, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.wdata import hypothesis_rows  # noqa: E402
from casmi.aligned.writer import evidence_fields  # noqa: E402
from casmi.chem import ELEMENT_INDEX  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.denovo.fast_decode import GuidedDecodeWorkspace  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.writer.maxrl import (  # noqa: E402
    SpecUniRolloutVerifier,
    V4CleanRLQueryPool,
    centered_maxrl_advantage,
    dense_physics_advantage,
    ripo_kl_loss,
    supervised_ce_replay_loss,
)
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_SPECUNI_DATA10X,
    DEFAULT_WPACK,
    SpecGenWriter,
    SpecUniTrunkWrapper,
    apply_analog_dropout,
)
from scripts.aligned.stage1_guided_decode import CHUNK, _fill_context_chunk  # noqa: E402
from scripts.writer.train_specgen_v2 import _eval_znp_cond_nll  # noqa: E402

DEFAULT_INIT_CKPT = Path("data/tmp/specgen_v2_20261201/train/best.pt")
DEFAULT_CORPUS_SPECTRA = Path("data/corpus/spectra_store")


def _encode_batch_for_rl(
    model: SpecGenWriter,
    counts: torch.Tensor,
    ev_t: dict[str, torch.Tensor],
    ctx_t: dict[str, torch.Tensor] | None,
    qp: torch.Tensor,
    pv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Encode `B` queries ONCE (`O(B)`) into `(mem_cond, mask_cond, ctx_mem, ctx_mask)`."""
    peaks_start = 1 + model.config.spectra
    if ctx_t is not None:
        c_tok = ctx_t["c_tok"]
        c_f = ctx_t["c_formula"]
        c_feat = ctx_t["c_feat"]
        p_an = ctx_t["p_analog"]
        c_present = (c_tok != model.config.pad).any(-1)
        mc, mkc = model.encode(counts, **ev_t, p_analog=p_an, c_present=c_present)
        cm, cmk = model.encode_context(counts, mc[:, peaks_start:], c_tok, c_f, c_feat, p_an, p_w=ev_t["p_w"])
    else:
        mc, mkc = model.encode(counts, **ev_t)
        cm, cmk = None, None
    extra_mem, extra_mk = model.specuni_extra_memory(qp, pv)
    mc = torch.cat((mc, extra_mem.to(mc.dtype)), dim=1)
    mkc = torch.cat((mkc, extra_mk), dim=1)
    return mc, mkc, cm, cmk


def _decode_logits_for_rollouts(
    model: SpecGenWriter,
    rollout_ids: torch.Tensor,
    owner: torch.Tensor,
    counts: torch.Tensor,
    mem_cond: torch.Tensor,
    mask_cond: torch.Tensor,
    ctx_mem: torch.Tensor | None,
    ctx_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Compute teacher-forced logits `(B*G, L-1, V)` for rollouts against query memory via `owner`."""
    tok_in = rollout_ids[:, :-1].long()
    remaining = model.heavy(counts)[owner][:, None] - model.token_atoms[tok_in].cumsum(1)
    return model.decode(tok_in, remaining, mem_cond[owner], mask_cond[owner], ctx_mem, ctx_mask, None, owner)


def _trim_rollout_length(ids: torch.Tensor, pad_id: int) -> int:
    """Find max active sequence length in `(N, L)` rollouts (at least 4, capped at `L`) to save decoder FLOPs."""
    non_pad = ids != pad_id
    if not non_pad.any():
        return min(8, int(ids.shape[1]))
    last_pos = int(non_pad.any(dim=0).nonzero(as_tuple=False)[-1].item()) + 1
    return max(4, min(int(ids.shape[1]), last_pos))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init-ckpt", type=Path, default=DATA_ROOT / DEFAULT_INIT_CKPT)
    ap.add_argument("--specuni-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECUNI_DATA10X)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--analog-store", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_STORE)
    ap.add_argument("--spectra-store", type=Path, default=DATA_ROOT / DEFAULT_CORPUS_SPECTRA)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-queries", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--rollout-temp", type=float, default=1.0)
    ap.add_argument("--heavy-mass-da", type=float, default=450.0)
    ap.add_argument("--heavy-share", type=float, default=0.50)
    ap.add_argument("--tan-thresh", type=float, default=0.85)
    ap.add_argument("--w-maxrl", type=float, default=1.0)
    ap.add_argument("--w-phys", type=float, default=0.35)
    ap.add_argument("--ripo-delta", type=float, default=0.05)
    ap.add_argument("--beta-kl", type=float, default=0.05)
    ap.add_argument(
        "--alpha-ce",
        type=float,
        default=0.0,
        help="Supervised hard CE replay weight on ground-truth V4-clean SMILES (e.g. 0.12 for v3.1)",
    )
    ap.add_argument("--invalid-penalty-z", type=float, default=1.25)
    ap.add_argument("--dup-wrong-penalty", type=float, default=0.25)
    ap.add_argument("--analog-drop-prob", type=float, default=0.40)
    ap.add_argument("--lr-adapter", type=float, default=3.0e-5)
    ap.add_argument("--lr-decoder", type=float, default=1.5e-5)
    ap.add_argument("--lr-encoder", type=float, default=7.5e-6)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)
    spectra_store = SpectrumStore(args.spectra_store)

    # 1. Build strictly V4-clean RL query pool (0 overlap across all 8 forbidden sets, NEVER touches H2)
    v4_filter_path = args.out / "v4_clean_filter.npz"
    pool = V4CleanRLQueryPool(
        DATA_ROOT,
        pack,
        args.analog_store,
        heavy_mass_da=args.heavy_mass_da,
        heavy_share=args.heavy_share,
        seed=args.seed,
        save_filter_path=v4_filter_path,
    )
    (args.out / "v4_clean_audit.json").write_text(json.dumps(pool.audit, indent=2) + "\n")
    print(
        f"[SpecGen v3 MaxRL] V4-clean RL pool: {len(pool.mols):,} owners "
        f"(heavy>={args.heavy_mass_da:.0f}Da={len(pool.heavy_idx):,}, general={len(pool.general_idx):,}), "
        f"zero-exposure overlaps={pool.audit['overlap_counts']}",
        flush=True,
    )

    # 2. Load trainable policy, frozen reference (best.pt), EMA shadow, SpecUni trunk & SpecUni verifier
    model, init_state = SpecGenWriter.from_checkpoint(args.init_ckpt, device=device)
    model.eval()  # Keep dropout disabled for exact on-policy ratio=1.0 & zero-noise KL in RL!

    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_params = list(ema_model.parameters())
    src_params = list(model.parameters())

    trunk = SpecUniTrunkWrapper(args.specuni_ckpt).to(device).eval()
    trunk.compile_trunk(mode="default", dynamic=False)

    verifier = SpecUniRolloutVerifier(
        args.specuni_ckpt,
        spectra_store,
        device,
        workers=args.workers,
    )
    vocab = pack.vocab
    pad_id = vocab.pad
    ev_fields = evidence_fields(model.config)
    has_ctx = model.config.context > 0

    # Parameter groups (matching SpecGen v2 structure, excluding unused formula_head)
    adapter_params, dec_params, enc_params = [], [], []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if name.startswith("formula_head.") or name == "formula_unknown":
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if id(p) in seen:
            continue
        seen.add(id(p))
        if name.startswith("specuni_adapter."):
            adapter_params.append(p)
        elif name.startswith(
            ("token.", "position.", "remaining.", "decoder.", "decoder_norm.", "ctx_attn.", "output.")
        ):
            dec_params.append(p)
        else:
            enc_params.append(p)

    all_train_params = adapter_params + dec_params + enc_params
    opt = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": args.lr_adapter, "base_lr": args.lr_adapter},
            {"params": dec_params, "lr": args.lr_decoder, "base_lr": args.lr_decoder},
            {"params": enc_params, "lr": args.lr_encoder, "base_lr": args.lr_encoder},
        ],
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=True,
    )

    def lr_scale(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / max(args.warmup, 1)
        prog = float(step - args.warmup) / max(args.steps - args.warmup, 1)
        return args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    # Step 0 diagnostic
    base_znp = _eval_znp_cond_nll(ema_model, trunk, pack, an_store, args.analog_store, device)
    print(f"[SpecGen v3 step 0] z_np_cond={base_znp}", flush=True)

    B = int(args.batch_queries)
    G = int(args.group_size)
    L = int(model.config.max_len)
    owner = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(G)
    gt_owner = torch.arange(B, device=device, dtype=torch.long)
    drop_gen = torch.Generator(device=device).manual_seed(args.seed + 77)

    gws: GuidedDecodeWorkspace | None = None
    history: list[dict] = []
    eval_history: list[dict] = [{"step": 0, "z_np_cond": base_znp}]
    best_score = -1e9
    best_step = 0

    # Running telemetry accumulators
    acc = {
        "n": 0,
        "valid": 0.0,
        "exact_q": 0.0,
        "hit_q": 0.0,
        "mean_tan": 0.0,
        "mean_r_phys": 0.0,
        "pg_loss": 0.0,
        "kl_loss": 0.0,
        "ce_loss": 0.0,
        "clip_frac": 0.0,
        "decode_ms": 0.0,
        "verify_ms": 0.0,
        "update_ms": 0.0,
        "step_ms": 0.0,
    }

    def _save_ckpt(path: Path, step: int, save_model: SpecGenWriter) -> None:
        torch.save(
            {
                "model": save_model.state_dict(),
                "config": init_state["config"],
                "vocab": init_state["vocab"],
                "d_specuni": int(save_model.d_specuni),
                "specuni_ckpt": str(args.specuni_ckpt),
                "step": int(step),
                "init_ckpt": str(args.init_ckpt),
                "alpha_ce": float(args.alpha_ce),
                "rl_recipe": (
                    "specgen_v31_centered_maxrl_specuni_ripo_cereplay"
                    if args.alpha_ce > 0.0
                    else "specgen_v3_centered_maxrl_specuni_ripo"
                ),
            },
            path,
        )

    with usage.Scope() as scope:
        for step in range(1, args.steps + 1):
            ts = time.monotonic()
            scale = lr_scale(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale

            # 1. Sample B strictly V4-clean real MS/MS queries (50% general + 50% heavy >=450 Da)
            qbatch = pool.sample_batch(B, max_scans=model.config.spectra)
            formula_np = qbatch["formula"]
            wpack_scans = qbatch["wpack_scans"]
            mol_ids = qbatch["mol_ids"]

            rows = hypothesis_rows(pack, model.config, wpack_scans, formula_np)
            ev_t = {k: torch.as_tensor(rows[k], device=device) for k in ev_fields}
            counts = torch.as_tensor(formula_np, device=device)
            heavy = model.heavy(counts).to(torch.int32)
            hydrogens = counts[:, ELEMENT_INDEX["H"]]

            ctx_t: dict[str, torch.Tensor] | None = None
            if has_ctx:
                an_list = [
                    (np.asarray(an_store.train_nb[int(m)]), np.asarray(an_store.train_sim[int(m)]))
                    for m in mol_ids.tolist()
                ]
                ctx_np = _fill_context_chunk(rows, model.config, formula_np, an_store, an_list, pack)
                ctx_t = {k: torch.as_tensor(ctx_np[k], device=device) for k in ("c_tok", "c_formula", "c_feat", "p_analog")}
                if args.analog_drop_prob > 0.0:
                    ctx_t = apply_analog_dropout(ctx_t, args.analog_drop_prob, pad_id, generator=drop_gen)

            # 2. Encode spectra with frozen SpecUni trunk + current policy, then draw G=16 constrained rollouts
            t_dec = time.monotonic()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                qp, pv = trunk.encode_writer_evidence(ev_t)
                mc, mkc, cm, cmk = _encode_batch_for_rl(model, counts, ev_t, ctx_t, qp, pv)

                if gws is None:
                    gws = GuidedDecodeWorkspace(
                        model,
                        vocab,
                        mc,
                        mkc,
                        None,
                        None,
                        model.token_atoms,
                        width=G,
                        length=L,
                        guidance=0.0,
                        temperature=args.rollout_temp,
                        graph_chunk=CHUNK,
                        ctx_mem=cm,
                        ctx_mask=cmk,
                        use_prior=False,
                        compact_cross=(B > 1),
                        grouped_cross=(B > 1),
                        strict_smiles="constrained",
                    )
                    gws.rng.manual_seed(args.seed + 1001)
                else:
                    gws.update_memory(mc, mkc, None, None, cm, cmk)

                ids_cpu, _sc_c, _sc_p, done_cpu = gws.sample_rounds(heavy, 1, hydrogens=hydrogens)
            decode_ms = 1000.0 * (time.monotonic() - t_dec)

            ids_np = ids_cpu.numpy().reshape(B, G, L)
            done_np = done_cpu.numpy().reshape(B, G)

            # Decode token IDs -> SMILES strings
            rollout_smiles: list[list[str]] = []
            for b in range(B):
                row_s: list[str] = []
                for g in range(G):
                    if done_np[b, g]:
                        row_s.append(vocab.decode(ids_np[b, g].tolist()))
                    else:
                        row_s.append("")
                rollout_smiles.append(row_s)

            # 3. Verify rollouts with frozen SpecUni (ll_fwd + r_cross) + exact hit & Tanimoto
            t_ver = time.monotonic()
            ver = verifier.score_rollouts(
                rollout_smiles,
                done_np,
                qbatch["corpus_spec_ids"],
                qbatch["truth_keys"],
                qbatch["truth_smiles"],
            )
            verify_ms = 1000.0 * (time.monotonic() - t_ver)

            # 4. Compute Centered MaxRL + Dense SpecUni Physics Advantages (strictly zero-mean per query!)
            hits_np = ver["exact_hit"] | (ver["tanimoto"] >= args.tan_thresh)
            hits_t = torch.from_numpy(hits_np).to(device=device, dtype=torch.float32)
            r_phys_t = torch.from_numpy(ver["r_phys"]).to(device=device, dtype=torch.float32)
            valid_t = torch.from_numpy(ver["valid"]).to(device=device, dtype=torch.bool)
            dup_wrong_t = torch.from_numpy(ver["dup_wrong"]).to(device=device, dtype=torch.bool)

            adv_maxrl = centered_maxrl_advantage(hits_t)
            adv_phys = dense_physics_advantage(
                r_phys_t,
                valid_t,
                dup_wrong_t,
                invalid_penalty_z=args.invalid_penalty_z,
                dup_wrong_penalty=args.dup_wrong_penalty,
            )
            adv_total = (args.w_maxrl * adv_maxrl + args.w_phys * adv_phys).reshape(B * G)

            # 5. Trim rollout length to max active token and precompute frozen log_p_old & ref_logits ONCE
            t_upd = time.monotonic()
            rollout_ids = torch.from_numpy(ids_np.reshape(B * G, L)).to(device=device)
            eff_len = _trim_rollout_length(rollout_ids, pad_id)
            rollout_ids = rollout_ids[:, :eff_len]
            targets = rollout_ids[:, 1:].long()

            gt_ids: torch.Tensor | None = None
            gt_targets: torch.Tensor | None = None
            if args.alpha_ce > 0.0:
                gt_raw = torch.from_numpy(qbatch["truth_tokens"]).to(device=device)
                gt_eff_len = _trim_rollout_length(gt_raw, pad_id)
                gt_ids = gt_raw[:, :gt_eff_len]
                gt_targets = gt_ids[:, 1:].long()

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                old_logits = _decode_logits_for_rollouts(model, rollout_ids, owner, counts, mc, mkc, cm, cmk)
                old_lp_all = torch.log_softmax(old_logits.float(), dim=-1)
                safe_tgt = torch.where(targets != pad_id, targets, torch.zeros_like(targets))
                log_p_old = old_lp_all.gather(-1, safe_tgt[..., None]).squeeze(-1)

                ref_mc, ref_mkc, ref_cm, ref_cmk = _encode_batch_for_rl(ref_model, counts, ev_t, ctx_t, qp, pv)
                ref_logits = _decode_logits_for_rollouts(
                    ref_model, rollout_ids, owner, counts, ref_mc, ref_mkc, ref_cm, ref_cmk
                )

            # 6. RIPO Fisher-isometric clipped policy updates + optional GT CE replay (2 optimizer passes)
            last_metrics = {"pg_loss": 0.0, "kl_loss": 0.0, "ce_loss": 0.0, "clip_frac": 0.0}
            for _ppo_ep in range(args.ppo_epochs):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    cur_mc, cur_mkc, cur_cm, cur_cmk = _encode_batch_for_rl(model, counts, ev_t, ctx_t, qp, pv)
                    cur_logits = _decode_logits_for_rollouts(
                        model, rollout_ids, owner, counts, cur_mc, cur_mkc, cur_cm, cur_cmk
                    )
                    gt_logits = (
                        _decode_logits_for_rollouts(
                            model, gt_ids, gt_owner, counts, cur_mc, cur_mkc, cur_cm, cur_cmk
                        )
                        if gt_ids is not None
                        else None
                    )
                loss, last_metrics = ripo_kl_loss(
                    cur_logits,
                    log_p_old,
                    ref_logits,
                    targets,
                    adv_total,
                    pad_id,
                    delta=args.ripo_delta,
                    beta_kl=args.beta_kl,
                )
                if gt_logits is not None and gt_targets is not None:
                    ce_loss = supervised_ce_replay_loss(gt_logits, gt_targets, pad_id)
                    loss = loss + float(args.alpha_ce) * ce_loss
                    last_metrics["ce_loss"] = float(ce_loss.item())
                else:
                    last_metrics["ce_loss"] = 0.0
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_train_params, args.grad_clip)
                    opt.step()

            # EMA update via fast _foreach
            with torch.no_grad():
                torch._foreach_mul_(ema_params, args.ema_decay)
                torch._foreach_add_(ema_params, src_params, alpha=1.0 - args.ema_decay)
            update_ms = 1000.0 * (time.monotonic() - t_upd)
            step_ms = 1000.0 * (time.monotonic() - ts)

            # Telemetry
            v_rate = float(ver["valid"].mean())
            ex_q = float(ver["exact_hit"].any(axis=1).mean())
            ht_q = float(hits_np.any(axis=1).mean())
            m_tan = float(ver["tanimoto"][ver["valid"]].mean()) if ver["valid"].any() else 0.0
            m_rp = float(ver["r_phys"][ver["valid"]].mean()) if ver["valid"].any() else 0.0

            acc["n"] += 1
            acc["valid"] += v_rate
            acc["exact_q"] += ex_q
            acc["hit_q"] += ht_q
            acc["mean_tan"] += m_tan
            acc["mean_r_phys"] += m_rp
            acc["pg_loss"] += last_metrics["pg_loss"]
            acc["kl_loss"] += last_metrics["kl_loss"]
            acc["ce_loss"] += last_metrics["ce_loss"]
            acc["clip_frac"] += last_metrics["clip_frac"]
            acc["decode_ms"] += decode_ms
            acc["verify_ms"] += verify_ms
            acc["update_ms"] += update_ms
            acc["step_ms"] += step_ms

            if step % args.log_every == 0 or step == 1 or step == args.steps:
                d = max(acc["n"], 1)
                row_log = {
                    "step": step,
                    "lr_dec": round(opt.param_groups[1]["lr"], 8),
                    "valid": round(acc["valid"] / d, 4),
                    "exact_q": round(acc["exact_q"] / d, 4),
                    "hit_q": round(acc["hit_q"] / d, 4),
                    "mean_tan": round(acc["mean_tan"] / d, 4),
                    "mean_r_phys": round(acc["mean_r_phys"] / d, 3),
                    "pg_loss": round(acc["pg_loss"] / d, 5),
                    "kl_loss": round(acc["kl_loss"] / d, 5),
                    "ce_loss": round(acc["ce_loss"] / d, 5),
                    "clip_frac": round(acc["clip_frac"] / d, 4),
                    "decode_ms": round(acc["decode_ms"] / d, 1),
                    "verify_ms": round(acc["verify_ms"] / d, 1),
                    "update_ms": round(acc["update_ms"] / d, 1),
                    "step_ms": round(acc["step_ms"] / d, 1),
                    "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
                history.append(row_log)
                print(
                    f"[step {step:4d}/{args.steps}] valid={row_log['valid']:.3f} "
                    f"exact_q={row_log['exact_q']:.3f} hit_q={row_log['hit_q']:.3f} "
                    f"tan={row_log['mean_tan']:.3f} r_phys={row_log['mean_r_phys']:.2f} "
                    f"kl={row_log['kl_loss']:.4f} ce={row_log['ce_loss']:.4f} clip={row_log['clip_frac']:.3f} "
                    f"ms={row_log['step_ms']:.0f} (dec={row_log['decode_ms']:.0f} "
                    f"ver={row_log['verify_ms']:.0f} upd={row_log['update_ms']:.0f}) "
                    f"vram={row_log['vram_gb']:.2f}G",
                    flush=True,
                )
                for k in acc:
                    acc[k] = 0 if k == "n" else 0.0

            if step == args.steps // 2:
                _save_ckpt(args.out / "mid.pt", step, ema_model)

            if step % args.eval_every == 0 or step == args.steps:
                znp_ev = _eval_znp_cond_nll(ema_model, trunk, pack, an_store, args.analog_store, device)
                eval_history.append({"step": step, "z_np_cond": znp_ev})
                print(f"[SpecGen v3 eval step {step}] z_np_cond={znp_ev}", flush=True)
                # Save milestone & track best checkpoint (lower z_np NLL with healthy RL progress)
                sc = -float(znp_ev["med_seq_nll_mixed"])
                if sc > best_score:
                    best_score = sc
                    best_step = step
                    _save_ckpt(args.out / "best.pt", step, ema_model)

        _save_ckpt(args.out / "last.pt", args.steps, ema_model)
        if gws is not None:
            gws.close()
        verifier.close()

    wall_s = round(time.monotonic() - t0, 2)
    summary = {
        "init_ckpt": str(args.init_ckpt),
        "specuni_ckpt": str(args.specuni_ckpt),
        "steps": args.steps,
        "batch_queries": B,
        "group_size": G,
        "ppo_epochs": args.ppo_epochs,
        "ripo_delta": args.ripo_delta,
        "beta_kl": args.beta_kl,
        "alpha_ce": args.alpha_ce,
        "w_maxrl": args.w_maxrl,
        "w_phys": args.w_phys,
        "best_step": best_step,
        "wall_s": wall_s,
        "sec_per_step": round(wall_s / max(args.steps, 1), 3),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "scope": scope.report(),
        "eval_history": eval_history,
        "history_tail": history[-10:],
    }
    (args.out / "specgen_v3_maxrl_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[SpecGen v3 MaxRL DONE] wall={wall_s}s ({summary['sec_per_step']} s/step) peak_vram={summary['gpu_peak_gb']}G best_step={best_step}", flush=True)


if __name__ == "__main__":
    main()
