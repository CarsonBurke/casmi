"""SpecGen v4 Stage-2: Centered MaxRL + Dual-Clip RIPO + Jeffreys KL + NLL-Pinned CE Replay (`alpha_ce=1.0`).

Warm-starts from `SpecGen v4 Stage-1 best.pt` and optimizes directly on its own `FormulaConstrainedGrammar` v2
rollouts (`G = 16` draws/query) conditioned on strictly V4-clean `SpecEmbed-ANN v2` 380k donors (`p_drop = 0.35`):
  1. Centered MaxRL (`arXiv 2602.02710`) on binary exact-match / `Tan >= 0.85` discovery (`w_maxrl = 0.25`).
  2. Dense frozen `SpecUni` (`data10x_v1_c1rag`, `ll_fwd + r_cross`, zero-disk in-memory verifier) within-query
     z-normalized advantage with duplicate-wrong-key penalty (`w_phys = 0.25`, `dup_wrong = 0.25`).
  3. Dual-Clip RIPO Fisher-isometric clipping (`delta = 0.05`, `ppo_epochs = 2`) + symmetric Jeffreys KL
     (`beta_kl = 0.50`) + NLL-pinned supervised GT CE replay (`alpha_ce = 1.0`, proven in `v3.1b` to keep
     held-out `z_np` NLL pinned `<= 31.8`).

ZERO DPO, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, NEVER touches sealed H2.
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
    SpecUniTrunkWrapper,
)
from casmi.writer.specgen_v4 import (  # noqa: E402
    DEFAULT_DONOR_STORE,
    SpecEmbedDonorStore,
    SpecGenWriterV4,
    apply_se_donor_dropout,
    fill_se_context_chunk,
)
from scripts.aligned.stage1_guided_decode import CHUNK  # noqa: E402
from scripts.writer.train_specgen_v3_maxrl import (  # noqa: E402
    _decode_logits_for_rollouts,
    _trim_rollout_length,
)
from scripts.writer.train_specgen_v4 import eval_znp_v4_nll  # noqa: E402

DEFAULT_CORPUS_SPECTRA = Path("data/corpus/spectra_store")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--donor-store", type=Path, default=DATA_ROOT / DEFAULT_DONOR_STORE)
    ap.add_argument("--specuni-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECUNI_DATA10X)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--analog-store", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_STORE)
    ap.add_argument("--spectra-store", type=Path, default=DATA_ROOT / DEFAULT_CORPUS_SPECTRA)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-queries", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--rollout-temp", type=float, default=1.0)
    ap.add_argument("--heavy-mass-da", type=float, default=450.0)
    ap.add_argument("--heavy-share", type=float, default=0.50)
    ap.add_argument("--tan-thresh", type=float, default=0.85)
    ap.add_argument("--w-maxrl", type=float, default=0.25)
    ap.add_argument("--w-phys", type=float, default=0.25)
    ap.add_argument("--ripo-delta", type=float, default=0.05)
    ap.add_argument("--beta-kl", type=float, default=0.50)
    ap.add_argument("--alpha-ce", type=float, default=1.0)
    ap.add_argument("--invalid-penalty-z", type=float, default=0.0)
    ap.add_argument("--dup-wrong-penalty", type=float, default=0.25)
    ap.add_argument("--donor-drop-prob", type=float, default=0.35)
    ap.add_argument("--lr-adapter", type=float, default=2.0e-5)
    ap.add_argument("--lr-decoder", type=float, default=6.0e-6)
    ap.add_argument("--lr-encoder", type=float, default=3.0e-6)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.985)
    ap.add_argument("--max-nll-ceiling", type=float, default=31.8)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    pack = WriterPack(args.pack)
    donor_store = SpecEmbedDonorStore(args.donor_store)
    spectra_store = SpectrumStore(args.spectra_store)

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
        f"[SpecGen v4 Stage-2 MaxRL] pool={len(pool.mols):,} owners "
        f"(heavy={len(pool.heavy_idx):,}, gen={len(pool.general_idx):,}), "
        f"donors={donor_store.n_donors:,}, overlaps={pool.audit['overlap_counts']}",
        flush=True,
    )

    model, init_state = SpecGenWriterV4.from_checkpoint(args.init_ckpt, device=device, d_se=donor_store.d_emb)
    model.eval()  # Keep dropout disabled for exact on-policy ratio=1.0 & zero-noise KL in RL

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

    verifier = SpecUniRolloutVerifier(args.specuni_ckpt, spectra_store, device, workers=args.workers)
    vocab = pack.vocab
    pad_id = vocab.pad
    ev_fields = evidence_fields(model.config)
    ctx_keys = (
        "c_idx", "c_tok", "c_formula", "c_feat", "p_analog",
        "se_q", "se_q_valid", "se_d", "se_sim", "se_dm", "se_d_valid",
    )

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
        if name.startswith(("se_adapter.", "specuni_adapter.", "ctx_", "peak_analog_")):
            adapter_params.append(p)
        elif name.startswith(("token.", "position.", "remaining.", "decoder.", "decoder_norm.", "output.")):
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

    base_znp = eval_znp_v4_nll(ema_model, trunk, pack, donor_store, device)
    print(f"[SpecGen v4 Stage-2 step 0] z_np_cond={base_znp}", flush=True)

    B = int(args.batch_queries)
    G = int(args.group_size)
    L = int(model.config.max_len)
    owner = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(G)
    gt_owner = torch.arange(B, device=device, dtype=torch.long)
    drop_gen = torch.Generator(device=device).manual_seed(args.seed + 77)

    gws: GuidedDecodeWorkspace | None = None
    history: list[dict] = []
    eval_history: list[dict] = [{"step": 0, "z_np_cond": base_znp}]
    best_step = 0
    best_eval_score = -1e9
    nll_cap = min(float(args.max_nll_ceiling), float(base_znp["med_seq_nll_se_analog"]) + 0.75)

    acc = {
        "n": 0, "valid": 0.0, "exact_q": 0.0, "hit_q": 0.0, "mean_tan": 0.0,
        "mean_r_phys": 0.0, "pg_loss": 0.0, "kl_loss": 0.0, "ce_loss": 0.0,
        "clip_frac": 0.0, "decode_ms": 0.0, "verify_ms": 0.0, "update_ms": 0.0, "step_ms": 0.0,
    }
    win_valid = 0.0
    win_r_phys = 0.0
    win_n = 0

    def _save_ckpt(path: Path, step: int, save_model: SpecGenWriterV4, metrics: dict) -> None:
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in save_model.state_dict().items()},
                "config": init_state["config"],
                "vocab": init_state["vocab"],
                "d_specuni": int(save_model.d_specuni),
                "d_se": int(save_model.d_se),
                "specuni_ckpt": str(args.specuni_ckpt),
                "donor_store": str(args.donor_store),
                "denoise_mode": trunk.denoise_cfg.name,
                "step": int(step),
                "init_ckpt": str(args.init_ckpt),
                "alpha_ce": float(args.alpha_ce),
                "beta_kl": float(args.beta_kl),
                "stage": "specgen_v4_stage2_maxrl",
                "metrics": metrics,
            },
            path,
        )

    _save_ckpt(args.out / "best.pt", 0, ema_model, {"step": 0, "z_np_cond": base_znp})

    with usage.Scope() as scope:
        for step in range(1, args.steps + 1):
            ts = time.monotonic()
            scale = lr_scale(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale

            qbatch = pool.sample_batch(B, max_scans=model.config.spectra)
            formula_np = qbatch["formula"]
            wpack_scans = qbatch["wpack_scans"]
            mol_ids = qbatch["mol_ids"]

            rows = hypothesis_rows(pack, model.config, wpack_scans, formula_np)
            ev_t = {k: torch.as_tensor(rows[k], device=device) for k in ev_fields}
            counts = torch.as_tensor(formula_np, device=device)
            heavy = model.heavy(counts).to(torch.int32)
            hydrogens = counts[:, ELEMENT_INDEX["H"]]

            # Populate strictly V4-clean SpecEmbed-ANN v2 donors for each RL query
            q_embs = np.zeros((B, donor_store.d_emb), dtype=np.float32)
            nb_arr = np.full((B, donor_store.k_train), -1, dtype=np.int32)
            sim_arr = np.zeros((B, donor_store.k_train), dtype=np.float32)
            for i, m in enumerate(mol_ids.tolist()):
                se_i = int(donor_store.train_wpack_to_se[int(m)])
                if se_i >= 0:
                    q_embs[i] = np.asarray(donor_store.donor_emb[se_i], dtype=np.float32)
                nb_arr[i] = np.asarray(donor_store.train_nb[int(m)], dtype=np.int32)
                sim_arr[i] = np.asarray(donor_store.train_sim[int(m)], dtype=np.float32)

            ctx_np = fill_se_context_chunk(rows, model.config, formula_np, donor_store, q_embs, nb_arr, sim_arr)
            ctx_t = {k: torch.as_tensor(ctx_np[k], device=device) for k in ctx_keys}
            if args.donor_drop_prob > 0.0:
                ctx_t = apply_se_donor_dropout(ctx_t, args.donor_drop_prob, pad_id, generator=drop_gen)

            # 2. Encode & draw G=16 formula-constrained rollouts
            t_dec = time.monotonic()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                qp, pv = trunk.encode_writer_evidence(ev_t)
                mc, mkc, cm, cmk = model.encode_v4(counts, ev_t, ctx_t, qp, pv)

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
            rollout_smiles = [
                [vocab.decode(ids_np[b, g].tolist()) if done_np[b, g] else "" for g in range(G)]
                for b in range(B)
            ]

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

            # 4. Centered MaxRL + Dense Physics Advantage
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

            # 5. Precompute frozen log_p_old & ref_logits ONCE
            t_upd = time.monotonic()
            rollout_ids = torch.from_numpy(ids_np.reshape(B * G, L)).to(device=device)
            eff_len = _trim_rollout_length(rollout_ids, pad_id)
            rollout_ids = rollout_ids[:, :eff_len]
            targets = rollout_ids[:, 1:].long()

            gt_ids = gt_targets = None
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

                ref_mc, ref_mkc, ref_cm, ref_cmk = ref_model.encode_v4(counts, ev_t, ctx_t, qp, pv)
                ref_logits = _decode_logits_for_rollouts(
                    ref_model, rollout_ids, owner, counts, ref_mc, ref_mkc, ref_cm, ref_cmk
                )

            # 6. Dual-Clip RIPO + Jeffreys KL + NLL-Pinned GT CE Replay (2 PPO epochs)
            last_metrics = {"pg_loss": 0.0, "kl_loss": 0.0, "ce_loss": 0.0, "clip_frac": 0.0}
            for _ppo_ep in range(args.ppo_epochs):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    cur_mc, cur_mkc, cur_cm, cur_cmk = model.encode_v4(counts, ev_t, ctx_t, qp, pv)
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

            with torch.no_grad():
                torch._foreach_mul_(ema_params, args.ema_decay)
                torch._foreach_add_(ema_params, src_params, alpha=1.0 - args.ema_decay)
            update_ms = 1000.0 * (time.monotonic() - t_upd)
            step_ms = 1000.0 * (time.monotonic() - ts)

            v_rate = float(ver["valid"].mean())
            ex_q = float(ver["exact_hit"].any(axis=1).mean())
            ht_q = float(hits_np.any(axis=1).mean())
            m_tan = float(ver["tanimoto"][ver["valid"]].mean()) if ver["valid"].any() else 0.0
            m_rp = float(ver["r_phys"][ver["valid"]].mean()) if ver["valid"].any() else 0.0

            win_valid += v_rate
            win_r_phys += m_rp
            win_n += 1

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
                    "valid": round(acc["valid"] / d, 4),
                    "exact_q": round(acc["exact_q"] / d, 4),
                    "hit_q": round(acc["hit_q"] / d, 4),
                    "mean_tan": round(acc["mean_tan"] / d, 4),
                    "mean_r_phys": round(acc["mean_r_phys"] / d, 3),
                    "pg_loss": round(acc["pg_loss"] / d, 5),
                    "kl_loss": round(acc["kl_loss"] / d, 5),
                    "ce_loss": round(acc["ce_loss"] / d, 5),
                    "clip_frac": round(acc["clip_frac"] / d, 4),
                    "step_ms": round(acc["step_ms"] / d, 1),
                    "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
                history.append(row_log)
                print(
                    f"[v4 RL step {step:4d}/{args.steps}] valid={row_log['valid']:.3f} "
                    f"exact_q={row_log['exact_q']:.3f} hit_q={row_log['hit_q']:.3f} "
                    f"tan={row_log['mean_tan']:.3f} r_phys={row_log['mean_r_phys']:.2f} "
                    f"kl={row_log['kl_loss']:.4f} ce={row_log['ce_loss']:.4f} clip={row_log['clip_frac']:.3f} "
                    f"ms={row_log['step_ms']:.0f} vram={row_log['vram_gb']:.2f}G",
                    flush=True,
                )
                for k in acc:
                    acc[k] = 0 if k == "n" else 0.0

            if step % args.eval_every == 0 or step == args.steps:
                znp_ev = eval_znp_v4_nll(ema_model, trunk, pack, donor_store, device)
                wv = win_valid / max(win_n, 1)
                wrp = win_r_phys / max(win_n, 1)
                win_valid = win_r_phys = 0.0
                win_n = 0
                ev_rec = {"step": step, "z_np_cond": znp_ev, "win_valid": round(wv, 4), "win_r_phys": round(wrp, 3)}
                eval_history.append(ev_rec)
                print(f"[SpecGen v4 Stage-2 eval step {step}] {ev_rec} (nll_cap={nll_cap:.2f})", flush=True)
                # Prefer highest RL progress (r_phys + 5*valid) among NLL-pinned checkpoints (<= nll_cap)
                nll_now = float(znp_ev["med_seq_nll_se_analog"])
                if nll_now <= nll_cap:
                    sc = wrp + 5.0 * wv - 0.1 * max(0.0, nll_now - float(base_znp["med_seq_nll_se_analog"]))
                    if sc > best_eval_score:
                        best_eval_score = sc
                        best_step = step
                        _save_ckpt(args.out / "best.pt", step, ema_model, ev_rec)
                _save_ckpt(args.out / f"step_{step}.pt", step, ema_model, ev_rec)

        _save_ckpt(args.out / "last.pt", args.steps, ema_model, eval_history[-1])
        if gws is not None:
            gws.close()
        verifier.close()

    wall_s = round(time.monotonic() - t0, 2)
    summary = {
        "stage": "specgen_v4_stage2_maxrl",
        "init_ckpt": str(args.init_ckpt),
        "donor_store": str(args.donor_store),
        "specuni_ckpt": str(args.specuni_ckpt),
        "steps": args.steps,
        "alpha_ce": args.alpha_ce,
        "beta_kl": args.beta_kl,
        "w_maxrl": args.w_maxrl,
        "w_phys": args.w_phys,
        "nll_cap": round(nll_cap, 4),
        "best_step": best_step,
        "wall_s": wall_s,
        "sec_per_step": round(wall_s / max(args.steps, 1), 3),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "scope": scope.report(),
        "eval_history": eval_history,
        "history_tail": history[-10:],
    }
    (args.out / "specgen_v4_maxrl_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[SpecGen v4 Stage-2 DONE] wall={wall_s}s ({summary['sec_per_step']} s/step) "
        f"peak_vram={summary['gpu_peak_gb']}G best_step={best_step}",
        flush=True,
    )


if __name__ == "__main__":
    main()
