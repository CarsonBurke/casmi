"""Training loop for TreeCrossFormer v3 (BF16, torch.compile, NorMuon/AdamW, EMA, Q=2048 bi queue, checkpointed perm)."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from casmi.optim import Muon
from casmi.training import EMA, device_lrs, set_lr_scale
from casmi.treecross.data import (
    DEFAULT_MOLS0,
    DEFAULT_MOLS1,
    DEFAULT_MOLS5,
    DEFAULT_MOLS6,
    DEFAULT_S1P_EXCL,
    DEFAULT_SPECTRA_PART,
    DEFAULT_V4_COPY_SCANS,
    GpuFragmentAssembler,
    GpuMoleculeStore,
    TreeCrossBatchDataset,
    build_corpus_index,
)
from casmi.treecross.losses import SymmetricBiQueue, compute_treecross_loss
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer, TreeCrossOut, load_warm_start
from casmi.usage import Scope


def _patch_inductor_sdpa_bias_constraint() -> None:
    """Fix PyTorch Inductor sdpa_constraint bug where aligned transposed attn_bias skips stride[-1]==1."""
    import torch._inductor.ir as ir
    import torch._inductor.lowering as L
    from torch._inductor.virtualized import V

    op = torch.ops.aten._scaled_dot_product_efficient_attention.default
    orig = L._maybe_layout_constraints.get(op)
    if orig is None or getattr(orig, "_casmi_bias_dense_patched", False):
        return

    def _wrapped(fx_node, *args, **kwargs):
        out_args, out_kwargs = orig(fx_node, *args, **kwargs)
        if len(out_args) > 3 and isinstance(out_args[3], ir.IRNode):
            b = out_args[3]
            if hasattr(b, "get_size") and len(b.get_size()) in (3, 4):
                st = b.maybe_get_stride()
                has_zero = st is not None and any(V.graph.sizevars.statically_known_equals(s, 0) for s in st)
                if not has_zero:
                    out_args = list(out_args)
                    out_args[3] = ir.ExternKernel.require_contiguous(b)
                    out_args = tuple(out_args)
                elif not V.graph.sizevars.statically_known_equals(st[-1], 1):
                    out_args = list(out_args)
                    out_args[3] = ir.ExternKernel.require_stride_order(
                        b, list(reversed(range(len(b.get_size()))))
                    )
                    out_args = tuple(out_args)
        return out_args, out_kwargs

    _wrapped._casmi_bias_dense_patched = True
    L._maybe_layout_constraints[op] = _wrapped


@dataclass
class TreeCrossTrainConfig:
    run_dir: str = "runs/treecross/v3-clean"
    mols0_dir: str = str(DEFAULT_MOLS0)
    mols1_dir: str = str(DEFAULT_MOLS1)
    mols5_dir: str = str(DEFAULT_MOLS5)
    mols6_dir: str = str(DEFAULT_MOLS6)
    spectra_part_dir: str = str(DEFAULT_SPECTRA_PART)
    s1p_excl_path: str = str(DEFAULT_S1P_EXCL)

    # Batch & sampling (U=24 [18 MO + 6 SO], K=2, C=16 -> N_pair=768, P=96, A=80, S=6!)
    u_groups: int = 24
    u_single_owner: int = 6
    k_mem: int = 2
    cands: int = 16
    p_max: int = 96
    s_max: int = 6
    a_max: int = 80
    perm_queries: int = 20
    single_scan_prob: float = 0.35
    ce_dropout: float = 0.50
    trunc_prob: float = 0.40
    max_corpus_rivals: int = 4
    include_hard_rivals: bool = True
    include_single_owners: bool = True
    mass_balanced: bool = True
    mo_mass_bin_probs: tuple[float, float, float, float] = (0.70, 0.20, 0.035, 0.065)
    so_mass_bin_probs: tuple[float, float, float, float] = (0.38, 0.32, 0.13, 0.17)
    minor_adduct_boost: float = 2.0
    domain_rebalance: bool = False
    tanimoto_hard_frac: float = 0.0
    xform_cand_prob: float = 0.0
    xform_f_max: int = 4
    xform_tol_ppm: float = 20.0
    n_switch_per_owner: int = 2
    n_gen_per_owner: int = 1
    n_switch_so: int = 4
    n_gen_so: int = 2
    e180_weight: float = 0.25
    bridge_pairs: int = 0
    bridge_s_max: int = 3
    cv_groups: int = 0

    # Model knobs
    d_spec: int = 384
    spec_layers: int = 6
    d_mol: int = 256
    mol_layers: int = 6
    mol_hidden: int = 1024
    d_cross: int = 256
    cross_layers: int = 3
    use_fp_seed: bool = True
    fp_bit_dropout: float = 0.30
    use_tree_bias: bool = True
    use_mist_bias: bool = True
    use_atom_update: bool = True
    use_comparative: bool = False
    use_peak_comp: bool = False
    comp_same_formula_only: bool | None = None
    use_cleaved_bond: bool = True
    use_intensity_budget: bool = True
    use_yield_head: bool = True
    use_ssmax: bool = False
    use_p2a_hit_bias: bool = False
    use_stepped_flag: bool = False
    grass_tau: float = 0.0
    use_dead_scan_veto: bool = False
    dead_scan_min_expl: float = 0.10
    dead_scan_good_thresh: float = 0.25
    use_nl_pair_bias: bool = False
    use_nl_triangle: bool = False
    use_latent_ce: bool = False
    use_yield_latent_ce: bool = False
    denoise_mode: str = "raw"
    perm_scale_norm: bool = False
    perm_sd_floor: float = 0.02
    perm_var_cap: float = 0.0
    frag_dropout: float | None = None
    use_v4_copy_veto: bool = True
    dropout: float = 0.10

    # Loss weights (v6: full-corpus MO+SO, mass-balanced, un-muted heavy scale, closest-pmz bi_perm, YieldHead+quartet)
    ce_cent_frac: float = 0.50
    ce_adj_formula_size_prior: bool = False
    qce_weight: float = 0.50
    offdiag_gauge_weight: float = 0.20
    truth_gauge_weight: float = 0.35
    poe_weight: float = 0.50
    perm_var_weight: float = 0.05
    perm_pair_weight: float = 0.40
    perm_cov_weight: float = 0.25
    bi_weight: float = 0.60
    bi_iso_frac: float = 0.60
    bi_perm_weight: float = 0.40
    xform_weight: float = 0.15
    xform_margin: float = 2.5
    yield_kl_weight: float = 0.35
    yield_quartet_weight: float = 0.20
    bi_queue_size: int = 0
    bi_queue_start_step: int = 400
    aux_peak_weight: float = 0.10
    ce_aux_weight: float = 0.0
    view_bridge_weight: float = 0.0
    cv_ce_weight: float = 0.0
    cv_kl_weight: float = 0.0
    cv_kl_temp: float = 1.5
    max_log_tau: float = math.log(25.0)

    # Optimization & budget
    steps: int = 28000
    warmup_steps: int = 1000
    lr: float = 5e-4
    muon_lr: float = 4e-3
    weight_decay: float = 0.03
    muon_wd: float = 0.03
    min_lr_frac: float = 0.05
    max_grad_norm: float = 1.0
    ema_decay: float = 0.998
    workers: int = 2
    log_every: int = 100
    save_every: int = 3000
    stop_after_sec: float = 0.0
    profile_steps: int = 0
    resume: str = ""
    init_from: str = ""
    l2sp_weight: float = 0.0
    compile: bool = True
    seed: int = 0


def _build_optimizers(model: TreeCrossFormer, cfg: TreeCrossTrainConfig):
    muon_p: list[torch.nn.Parameter] = []
    adam_decay: list[torch.nn.Parameter] = []
    adam_nodecay: list[torch.nn.Parameter] = []
    skip_sub = (
        "emb", "fp_weight", "embed_out", "score_head", "poe_head", "aux_peak_head",
        "budget_proj", "cleaved_in", "yield_head", "yield_res_in", "peak_coord",
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and min(p.shape) >= 32 and not any(s in name for s in skip_sub):
            muon_p.append(p)
        elif p.ndim >= 2 and not any(t in name for t in ("emb", "fp_weight", "hit_bias", "bond_bias")):
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)
    opts: list[torch.optim.Optimizer] = []
    if muon_p:
        opt_m = Muon(
            muon_p,
            lr=cfg.muon_lr,
            momentum=0.95,
            normuon=True,
            weight_decay=cfg.muon_wd,
            stacked=torch.cuda.is_available(),
        )
        opts.append(opt_m)
    adam_groups = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay})
    if adam_nodecay:
        adam_groups.append({"params": adam_nodecay, "lr": cfg.lr, "weight_decay": 0.0})
    if adam_groups:
        use_cuda = torch.cuda.is_available()
        opts.append(torch.optim.AdamW(adam_groups, lr=cfg.lr, betas=(0.9, 0.98), fused=use_cuda, capturable=use_cuda))
    device_lrs(opts)
    return opts


def _lr_scale(step: int, cfg: TreeCrossTrainConfig) -> float:
    if step < cfg.warmup_steps:
        return float(step + 1) / float(max(1, cfg.warmup_steps))
    prog = float(step - cfg.warmup_steps) / float(max(1, cfg.steps - cfg.warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return cfg.min_lr_frac + 0.5 * (1.0 - cfg.min_lr_frac) * (1.0 + math.cos(math.pi * prog))


def _collate_identity(items):
    return items[0]


def _l2sp(anchors: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    return sum((p - p0).square().sum() for p, p0 in anchors) * 0.5


def run_train(cfg: TreeCrossTrainConfig) -> None:
    if not math.isfinite(cfg.l2sp_weight) or cfg.l2sp_weight < 0:
        raise ValueError("l2sp_weight must be finite and nonnegative")
    if cfg.l2sp_weight and not cfg.init_from:
        raise ValueError("L2-SP requires --init-from pointing to the pretrained checkpoint")
    initial = torch.load(cfg.init_from, map_location="cpu", weights_only=False) if cfg.init_from else None
    resume = (
        torch.load(cfg.resume, map_location="cpu", weights_only=False)
        if cfg.resume and Path(cfg.resume).is_file() else None
    )
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"

    mcfg = TreeCrossConfig(
        d_spec=cfg.d_spec,
        spec_layers=cfg.spec_layers,
        p_max=cfg.p_max,
        s_max=cfg.s_max,
        d_mol=cfg.d_mol,
        mol_layers=cfg.mol_layers,
        mol_hidden=cfg.mol_hidden,
        a_max=cfg.a_max,
        use_fp_seed=cfg.use_fp_seed,
        fp_bit_dropout=cfg.fp_bit_dropout,
        d_cross=cfg.d_cross,
        cross_layers=cfg.cross_layers,
        use_tree_bias=cfg.use_tree_bias,
        use_mist_bias=cfg.use_mist_bias,
        use_atom_update=cfg.use_atom_update,
        use_comparative=cfg.use_comparative,
        use_peak_comp=cfg.use_peak_comp,
        comp_same_formula_only=cfg.comp_same_formula_only if cfg.comp_same_formula_only is not None else True,
        use_cleaved_bond=cfg.use_cleaved_bond,
        use_intensity_budget=cfg.use_intensity_budget,
        use_yield_head=cfg.use_yield_head,
        use_view_bridge=(cfg.bridge_pairs > 0 or cfg.cv_groups > 0 or cfg.view_bridge_weight > 0.0),
        use_ssmax=cfg.use_ssmax,
        use_p2a_hit_bias=cfg.use_p2a_hit_bias,
        use_stepped_flag=cfg.use_stepped_flag,
        grass_tau=cfg.grass_tau,
        use_dead_scan_veto=cfg.use_dead_scan_veto,
        dead_scan_min_expl=cfg.dead_scan_min_expl,
        dead_scan_good_thresh=cfg.dead_scan_good_thresh,
        use_nl_pair_bias=cfg.use_nl_pair_bias,
        use_nl_triangle=cfg.use_nl_triangle,
        use_latent_ce=cfg.use_latent_ce,
        use_yield_latent_ce=cfg.use_yield_latent_ce,
        denoise_mode=cfg.denoise_mode,
        frag_dropout=0.08 if cfg.frag_dropout is None else cfg.frag_dropout,
        dropout=cfg.dropout,
    )
    checkpoint = resume if resume is not None else initial
    if checkpoint is not None:
        base = TreeCrossConfig.from_checkpoint(checkpoint["model_config"])
        mcfg = replace(
            base,
            a_max=mcfg.a_max,
            p_max=mcfg.p_max,
            s_max=mcfg.s_max,
            frag_dropout=base.frag_dropout if cfg.frag_dropout is None else cfg.frag_dropout,
            use_comparative=mcfg.use_comparative if resume is None else base.use_comparative,
            use_peak_comp=mcfg.use_peak_comp if resume is None else base.use_peak_comp,
            comp_same_formula_only=mcfg.comp_same_formula_only if resume is None else base.comp_same_formula_only,
            use_stepped_flag=mcfg.use_stepped_flag if resume is None else base.use_stepped_flag,
            grass_tau=mcfg.grass_tau if resume is None else base.grass_tau,
            use_dead_scan_veto=mcfg.use_dead_scan_veto if resume is None else base.use_dead_scan_veto,
            dead_scan_min_expl=mcfg.dead_scan_min_expl if resume is None else base.dead_scan_min_expl,
            dead_scan_good_thresh=mcfg.dead_scan_good_thresh if resume is None else base.dead_scan_good_thresh,
            use_nl_pair_bias=mcfg.use_nl_pair_bias if resume is None else base.use_nl_pair_bias,
            use_nl_triangle=mcfg.use_nl_triangle if resume is None else base.use_nl_triangle,
            use_latent_ce=mcfg.use_latent_ce if resume is None else base.use_latent_ce,
            use_yield_latent_ce=mcfg.use_yield_latent_ce if resume is None else base.use_yield_latent_ce,
            denoise_mode=mcfg.denoise_mode if resume is None else base.denoise_mode,
        )
    del checkpoint

    with Scope() as scope:
        t0 = time.monotonic()
        index = build_corpus_index(
            Path(cfg.mols0_dir),
            Path(cfg.mols1_dir),
            Path(cfg.spectra_part_dir),
            Path(cfg.s1p_excl_path),
            mols5_dir=Path(cfg.mols5_dir) if cfg.include_hard_rivals else None,
            mols6_dir=Path(cfg.mols6_dir) if cfg.include_hard_rivals else None,
            include_hard_rivals=cfg.include_hard_rivals,
            include_single_owners=cfg.include_single_owners,
            e180_weight=cfg.e180_weight,
            mo_mass_bin_probs=tuple(cfg.mo_mass_bin_probs) if cfg.mass_balanced else None,
            so_mass_bin_probs=tuple(cfg.so_mass_bin_probs) if cfg.mass_balanced else None,
            minor_adduct_boost=cfg.minor_adduct_boost,
            domain_rebalance=cfg.domain_rebalance,
            mine_hard_db_decoys=cfg.tanimoto_hard_frac > 0.0,
            use_clean_series_guard=True,
            v4_copy_scans_path=DEFAULT_V4_COPY_SCANS if cfg.use_v4_copy_veto else None,
        )
        print("TREECROSS CORPUS RECEIPT:", json.dumps(index.receipt), flush=True)
        (run_dir / "config.json").write_text(
            json.dumps({"train": asdict(cfg), "model": asdict(mcfg), "corpus": index.receipt}, indent=2) + "\n"
        )

        model = TreeCrossFormer(mcfg).to(device)
        anchors = []
        if initial is not None:
            source = initial["model"]
            load_warm_start(model, source)
            if cfg.l2sp_weight:
                anchors = [
                    (p, source[name].to(device=p.device, dtype=p.dtype, copy=True))
                    for name, p in model.named_parameters() if p.requires_grad and name in source
                ]
            del source, initial
        n_params = sum(p.numel() for p in model.parameters())
        print(f"TreeCrossFormer params={n_params:,} device={device}", flush=True)
        opts = _build_optimizers(model, cfg)
        ema = EMA(list(model.parameters()), decay=cfg.ema_decay)
        bi_queue = SymmetricBiQueue(cfg.bi_queue_size, mcfg.d_embed, device) if cfg.bi_queue_size > 0 else None

        start_step = 0
        if resume is not None:
            ck = resume
            model.load_state_dict(ck["model"])
            if "ema" in ck:
                ema.load_state_dict(ck["ema"])
            if "opts" in ck and len(ck["opts"]) == len(opts):
                for o, sd in zip(opts, ck["opts"], strict=True):
                    o.load_state_dict(sd)
            if bi_queue is not None and "bi_queue" in ck:
                bi_queue.load_state_dict(ck["bi_queue"])
            start_step = int(ck.get("step", 0))
            print(f"Resumed cleanly from {cfg.resume} at step {start_step}/{cfg.steps}", flush=True)
            del ck, resume

        if cfg.compile and device.type == "cuda":
            _patch_inductor_sdpa_bias_constraint()
        train_model = torch.compile(model) if (cfg.compile and device.type == "cuda") else model
        l2sp_penalty = torch.compile(_l2sp, fullgraph=True) if anchors and cfg.compile and device.type == "cuda" else _l2sp

        use_perm = cfg.perm_queries > 0 and (
            cfg.perm_var_weight > 0.0
            or cfg.perm_pair_weight > 0.0
            or cfg.perm_cov_weight > 0.0
            or cfg.xform_weight > 0.0
        )
        ds = TreeCrossBatchDataset(
            index,
            Path(cfg.mols0_dir),
            Path(cfg.mols1_dir),
            Path(cfg.spectra_part_dir),
            u_groups=cfg.u_groups,
            u_single_owner=cfg.u_single_owner if cfg.include_single_owners else 0,
            k_mem=cfg.k_mem,
            cands=cfg.cands,
            p_max=cfg.p_max,
            s_max=cfg.s_max,
            a_max=cfg.a_max,
            single_scan_prob=cfg.single_scan_prob,
            ce_dropout=cfg.ce_dropout,
            trunc_prob=cfg.trunc_prob,
            max_corpus_rivals=cfg.max_corpus_rivals,
            n_switch_per_owner=cfg.n_switch_per_owner if cfg.include_hard_rivals else 0,
            n_gen_per_owner=cfg.n_gen_per_owner if cfg.include_hard_rivals else 0,
            n_switch_so=cfg.n_switch_so if cfg.include_hard_rivals else 0,
            n_gen_so=cfg.n_gen_so if cfg.include_hard_rivals else 0,
            perm_queries=cfg.perm_queries if use_perm else 0,
            bridge_pairs=cfg.bridge_pairs,
            bridge_s_max=cfg.bridge_s_max,
            cv_groups=cfg.cv_groups,
            smart_so_split=(cfg.bridge_pairs > 0 or cfg.cv_groups > 0 or cfg.view_bridge_weight > 0.0 or cfg.cv_kl_weight > 0.0),
            denoise_mode=mcfg.denoise_mode,
            tanimoto_hard_frac=cfg.tanimoto_hard_frac,
            xform_cand_prob=cfg.xform_cand_prob,
            xform_f_max=cfg.xform_f_max,
            xform_tol_ppm=cfg.xform_tol_ppm,
            seed=cfg.seed + start_step,
        )
        loader = DataLoader(
            ds,
            batch_size=1,
            num_workers=cfg.workers,
            collate_fn=_collate_identity,
            prefetch_factor=4 if cfg.workers > 0 else None,
        )
        t_st = time.monotonic()
        mol_store = GpuMoleculeStore(
            index,
            Path(cfg.mols0_dir),
            Path(cfg.mols1_dir),
            device,
            mols5_dir=Path(cfg.mols5_dir) if cfg.include_hard_rivals else None,
            mols6_dir=Path(cfg.mols6_dir) if cfg.include_hard_rivals else None,
        )
        print(
            f"GpuMoleculeStore loaded: n_mols={mol_store.n:,} vram={mol_store.nbytes() / (1024**3):.2f}GiB in {time.monotonic() - t_st:.1f}s",
            flush=True,
        )
        static_mols = cfg.u_groups * cfg.cands
        # Generous static caps for heavy-NP mass-balanced batches so torch.compile NEVER recompiles!
        static_rows = max(160, ((static_mols * 52) // 136 + 31) // 32 * 32)
        static_fp = max(131072, static_mols * 680)
        assembler = GpuFragmentAssembler(
            device,
            mol_store=mol_store,
            a_max=cfg.a_max,
            static_n_mols=static_mols,
            static_n_rows=static_rows,
            static_fp_cap=static_fp,
            perm_queries=cfg.perm_queries if use_perm else 0,
            k_mem=cfg.k_mem,
        )

        def save_ckpt(step_now: int, *, final: bool = False) -> None:
            payload = {
                "step": step_now,
                "model_config": asdict(mcfg),
                "train_config": asdict(cfg),
                "fit_exclusion_receipt": index.receipt,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema": ema.state_dict(),
                "opts": [o.state_dict() for o in opts],
            }
            if bi_queue is not None:
                payload["bi_queue"] = bi_queue.state_dict()
            tmp = run_dir / ".ckpt_last.tmp"
            torch.save(payload, tmp)
            tmp.replace(run_dir / "ckpt_last.pt")
            if final:
                with ema.applied():
                    ema_payload = {
                        "step": step_now,
                        "model_config": asdict(mcfg),
                        "train_config": asdict(cfg),
                        "fit_exclusion_receipt": index.receipt,
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    }
                    tmp_e = run_dir / ".ema_fixed.tmp"
                    torch.save(ema_payload, tmp_e)
                    tmp_e.replace(run_dir / "ema_fixed.pt")

        target_steps = start_step + cfg.profile_steps if cfg.profile_steps > 0 else cfg.steps
        acc = {
            k: 0.0
            for k in (
                "total", "ce_match", "qce", "gauge", "poe_ce",
                "perm_var", "perm_pair", "perm_cov", "xform",
                "bi", "bi_perm", "yield_kl", "yield_quartet",
                "aux_peak", "ce_aux", "view_bridge", "cv_ce", "cv_kl", "br_dom_cos", "br_pol_cos",
                "top1_raw", "top1_cent", "tau_bi", "gnorm",
            )
        }
        acc_n = 0
        step_times: list[float] = []
        comp_times: dict[str, list[float]] = {k: [] for k in ("data", "asm", "fwd", "bwd", "opt")}
        last_step = start_step

        base_model_keys = (
            "mz", "pmz", "w", "peak_valid", "scan_idx", "adduct", "polarity", "ce",
            "s_valid", "s_add", "s_pol", "s_ce", "s_energy", "ann",
            "fp_idx", "fp_val", "fp_row", "g_feat", "g_kind", "g_mol",
            "g_bond_pos", "g_bond", "g_mol_tok", "g_tok", "g_len", "mol_bond_adj", "mol_n_frags",
            "cand_mol", "cand_valid", "frag_code", "frag_stat", "frag_atoms", "truth_slot",
        )
        perm_keys = ("perm_q_idx", "perm_ann", "perm_f_ann", "perm_frag_code", "perm_frag_stat", "perm_frag_atoms")
        br_keys = (
            "br_mz", "br_pmz", "br_w", "br_peak_valid", "br_scan_idx", "br_adduct", "br_polarity", "br_ce",
            "br_s_valid", "br_s_add", "br_s_pol", "br_s_ce", "br_s_energy",
        )
        cv_keys = (
            "cv_q_idx", "cv_mz", "cv_pmz", "cv_w", "cv_peak_valid", "cv_scan_idx", "cv_adduct", "cv_polarity", "cv_ce",
            "cv_s_valid", "cv_s_add", "cv_s_pol", "cv_s_ce", "cv_s_energy", "cv_ann", "cv_bag_f_ann",
            "cv_frag_code", "cv_frag_stat", "cv_frag_atoms",
        )

        it = iter(loader)
        for step in range(start_step + 1, target_steps + 1):
            is_prof = cfg.profile_steps > 0
            t_s0 = time.perf_counter()
            host_batch = next(it)
            t_d1 = time.perf_counter()
            batch = assembler.assemble(host_batch)
            if is_prof and device.type == "cuda":
                torch.cuda.synchronize()
            t_a1 = time.perf_counter()
            n_mols_real = int(batch["n_mols"])
            model_batch = {k: batch[k] for k in base_model_keys}
            if "bag_f_ann" in batch:
                model_batch["bag_f_ann"] = batch["bag_f_ann"]
            if "cand_formula_id" in batch:
                model_batch["cand_formula_id"] = batch["cand_formula_id"]
            if use_perm and "perm_q_idx" in batch:
                for pk in perm_keys:
                    if pk in batch:
                        model_batch[pk] = batch[pk]
            if "br_mz" in batch:
                for bk in br_keys:
                    if bk in batch:
                        model_batch[bk] = batch[bk]
            if "cv_mz" in batch:
                for ck_k in cv_keys:
                    if ck_k in batch:
                        model_batch[ck_k] = batch[ck_k]

            lrs = _lr_scale(step - 1, cfg)
            set_lr_scale(opts, lrs)
            for o in opts:
                o.zero_grad(set_to_none=True)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = train_model(
                    model_batch,
                    cand_formula_id=batch.get("cand_formula_id"),
                    compute_aux=cfg.aux_peak_weight > 0.0,
                    compute_perm=use_perm and ("perm_q_idx" in model_batch),
                    k_mem=cfg.k_mem,
                )
            if out.z_mol.shape[0] != n_mols_real:
                out = TreeCrossOut(
                    score=out.score,
                    poe_bias=out.poe_bias,
                    z_spec=out.z_spec,
                    z_mol=out.z_mol[:n_mols_real],
                    log_tau_bi=out.log_tau_bi,
                    aux_peak_pred=out.aux_peak_pred,
                    score_perm=out.score_perm,
                    yield_logits=out.yield_logits,
                    frag_dropped=out.frag_dropped,
                    z_bridge_a=out.z_bridge_a,
                    z_bridge_b=out.z_bridge_b,
                    z_spec_cv=out.z_spec_cv,
                    score_cv=out.score_cv,
                    log_tau_view=out.log_tau_view,
                    ce_hat=out.ce_hat,
                )
            active_q = bi_queue if (bi_queue is not None and step >= cfg.bi_queue_start_step) else None
            loss_out = compute_treecross_loss(
                out,
                batch,
                u_groups=cfg.u_groups,
                k_mem=cfg.k_mem,
                ce_cent_frac=cfg.ce_cent_frac,
                ce_adj_formula_size_prior=cfg.ce_adj_formula_size_prior,
                qce_weight=cfg.qce_weight,
                offdiag_gauge_weight=cfg.offdiag_gauge_weight,
                truth_gauge_weight=cfg.truth_gauge_weight,
                poe_weight=cfg.poe_weight,
                perm_var_weight=cfg.perm_var_weight,
                perm_var_cap=cfg.perm_var_cap,
                perm_pair_weight=cfg.perm_pair_weight,
                perm_cov_weight=cfg.perm_cov_weight,
                perm_scale_norm=cfg.perm_scale_norm,
                perm_sd_floor=cfg.perm_sd_floor,
                bi_weight=cfg.bi_weight,
                bi_iso_frac=cfg.bi_iso_frac,
                bi_perm_weight=cfg.bi_perm_weight,
                xform_weight=cfg.xform_weight,
                xform_margin=cfg.xform_margin,
                yield_kl_weight=cfg.yield_kl_weight,
                yield_quartet_weight=cfg.yield_quartet_weight,
                aux_peak_weight=cfg.aux_peak_weight,
                ce_aux_weight=cfg.ce_aux_weight,
                view_bridge_weight=cfg.view_bridge_weight,
                cv_ce_weight=cfg.cv_ce_weight,
                cv_kl_weight=cfg.cv_kl_weight,
                cv_kl_temp=cfg.cv_kl_temp,
                max_log_tau=cfg.max_log_tau,
                bi_queue=active_q,
            )
            total = loss_out.total
            if anchors:
                total = total + cfg.l2sp_weight * l2sp_penalty(anchors)
            if is_prof and device.type == "cuda":
                torch.cuda.synchronize()
            t_f1 = time.perf_counter()
            total.backward()
            if is_prof and device.type == "cuda":
                torch.cuda.synchronize()
            t_b1 = time.perf_counter()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            for o in opts:
                o.step()
            ema.update()

            # Enqueue clean owners into FIFO ring buffer AFTER opt.step() once past early rapid drift
            if bi_queue is not None and step >= cfg.bi_queue_start_step:
                t_slot = batch["truth_slot"].long()
                pos_mol = batch["cand_mol"].long().gather(1, t_slot[:, None]).squeeze(1).clamp(0, n_mols_real - 1)
                bi_queue.enqueue(out.z_spec, out.z_mol[pos_mol], batch["truth_hash"])

            last_step = step

            if is_prof:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_o1 = time.perf_counter()
                dt_ms = (t_o1 - t_s0) * 1000.0
                if step - start_step > 5:
                    step_times.append(dt_ms)
                    comp_times["data"].append((t_d1 - t_s0) * 1000.0)
                    comp_times["asm"].append((t_a1 - t_d1) * 1000.0)
                    comp_times["fwd"].append((t_f1 - t_a1) * 1000.0)
                    comp_times["bwd"].append((t_b1 - t_f1) * 1000.0)
                    comp_times["opt"].append((t_o1 - t_b1) * 1000.0)
                if (step - start_step) in (1, 5, 10, cfg.profile_steps):
                    vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    print(
                        f"profile step {step - start_step}/{cfg.profile_steps}: {dt_ms:.1f}ms "
                        f"(data={(t_d1-t_s0)*1e3:.1f} asm={(t_a1-t_d1)*1e3:.1f} fwd={(t_f1-t_a1)*1e3:.1f} bwd={(t_b1-t_f1)*1e3:.1f} opt={(t_o1-t_b1)*1e3:.1f}) "
                        f"tot={total.item():.3f} ce={loss_out.ce_match.item():.3f} pv={loss_out.perm_var.item():.3f} "
                        f"t1r={loss_out.top1_raw.item():.3f} t1c={loss_out.top1_cent.item():.3f} vram={vram:.2f}GiB",
                        flush=True,
                    )
                continue

            acc["total"] += float(total.item())
            acc["ce_match"] += float(loss_out.ce_match.item())
            acc["qce"] += float(loss_out.qce.item())
            acc["gauge"] += float(loss_out.gauge.item())
            acc["poe_ce"] += float(loss_out.poe_ce.item())
            acc["perm_var"] += float(loss_out.perm_var.item())
            acc["perm_pair"] += float(loss_out.perm_pair.item())
            acc["perm_cov"] += float(loss_out.perm_cov.item())
            acc["xform"] += float(loss_out.xform.item())
            acc["bi"] += float(loss_out.bi.item())
            acc["bi_perm"] += float(loss_out.bi_perm.item())
            acc["yield_kl"] += float(loss_out.yield_kl.item())
            acc["yield_quartet"] += float(loss_out.yield_quartet.item())
            acc["aux_peak"] += float(loss_out.aux_peak.item())
            acc["ce_aux"] += float(loss_out.ce_aux.item()) if loss_out.ce_aux is not None else 0.0
            acc["view_bridge"] += float(loss_out.view_bridge.item())
            acc["cv_ce"] += float(loss_out.cv_ce.item())
            acc["cv_kl"] += float(loss_out.cv_kl.item())
            acc["br_dom_cos"] += float(loss_out.br_dom_cos.item())
            acc["br_pol_cos"] += float(loss_out.br_pol_cos.item())
            acc["top1_raw"] += float(loss_out.top1_raw.item())
            acc["top1_cent"] += float(loss_out.top1_cent.item())
            acc["tau_bi"] += float(loss_out.tau_bi.item())
            acc["gnorm"] += float(gnorm.item())
            acc_n += 1

            if step % cfg.log_every == 0:
                rec = {
                    "step": step,
                    "lr_scale": round(lrs, 4),
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "q_fill": bi_queue.filled if bi_queue is not None else 0,
                    **{k: round(v / acc_n, 4) for k, v in acc.items()},
                }
                print(f"step {step}/{cfg.steps}: {json.dumps(rec)}", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                for k in acc:
                    acc[k] = 0.0
                acc_n = 0

            if cfg.save_every > 0 and step % cfg.save_every == 0 and step < cfg.steps:
                save_ckpt(step, final=False)

            if cfg.stop_after_sec > 0.0 and (time.monotonic() - t0) >= cfg.stop_after_sec and step < cfg.steps:
                save_ckpt(step, final=True)
                print(f"Stopped cleanly at step {step}/{cfg.steps} (stop_after_sec={cfg.stop_after_sec})", flush=True)
                return

        if cfg.profile_steps > 0:
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            med = float(np.median(step_times)) if step_times else 0.0
            print(
                "TREECROSS PROFILE SUMMARY:",
                json.dumps({
                    "profile_steps": cfg.profile_steps,
                    "median_step_ms": round(med, 2),
                    "mean_step_ms": round(float(np.mean(step_times)) if step_times else 0.0, 2),
                    "breakdown_med_ms": {k: round(float(np.median(v)), 2) if v else 0.0 for k, v in comp_times.items()},
                    "est_13k_min": round(med * 13000.0 / 60000.0, 2),
                    "peak_vram_gib": round(vram, 3),
                    "usage": scope.report(),
                }),
                flush=True,
            )
            return

        save_ckpt(last_step, final=True)
        res = {
            "step": last_step,
            "selection": "fixed_steps",
            "checkpoint": "ema_fixed.pt",
            "elapsed_s": round(time.monotonic() - t0, 1),
            "usage": scope.report(),
        }
        (run_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")
        print("TREECROSS DONE:", json.dumps(res), flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train TreeCrossFormer v3")
    p.add_argument("--run-dir", default="runs/treecross/v3-clean")
    p.add_argument("--steps", type=int, default=26000)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--u-groups", type=int, default=24)
    p.add_argument("--u-single-owner", type=int, default=6)
    p.add_argument("--no-single-owners", action="store_true")
    p.add_argument("--no-mass-balanced", action="store_true")
    p.add_argument("--minor-adduct-boost", type=float, default=2.0)
    p.add_argument("--domain-rebalance", action="store_true")
    p.add_argument("--tanimoto-hard-frac", type=float, default=0.0)
    p.add_argument("--xform-cand-prob", type=float, default=0.0)
    p.add_argument("--xform-f-max", type=int, default=4)
    p.add_argument("--xform-tol-ppm", type=float, default=20.0)
    p.add_argument("--k-mem", type=int, default=2)
    p.add_argument("--cands", type=int, default=16)
    p.add_argument("--p-max", type=int, default=96)
    p.add_argument("--s-max", type=int, default=6)
    p.add_argument("--a-max", type=int, default=80)
    p.add_argument("--perm-queries", type=int, default=20)
    p.add_argument("--mol-hidden", type=int, default=1024)
    p.add_argument("--no-fp-seed", action="store_true")
    p.add_argument("--fp-bit-dropout", type=float, default=0.30)
    p.add_argument("--no-tree-bias", action="store_true")
    p.add_argument("--no-mist-bias", action="store_true")
    p.add_argument("--no-atom-update", action="store_true")
    p.add_argument("--use-comparative", action="store_true")
    p.add_argument("--no-comparative", action="store_true")
    p.add_argument("--use-peak-comp", action="store_true")
    p.add_argument("--comp-same-formula-only", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--no-cleaved-bond", action="store_true")
    p.add_argument("--no-intensity-budget", action="store_true")
    p.add_argument("--no-yield-head", action="store_true")
    p.add_argument("--use-ssmax", action="store_true")
    p.add_argument("--use-p2a-hit-bias", action="store_true")
    p.add_argument("--use-stepped-flag", action="store_true")
    p.add_argument("--grass-tau", type=float, default=0.0)
    p.add_argument("--use-dead-scan-veto", action="store_true")
    p.add_argument("--dead-scan-min-expl", type=float, default=0.10)
    p.add_argument("--dead-scan-good-thresh", type=float, default=0.25)
    p.add_argument("--use-nl-pair-bias", action="store_true")
    p.add_argument("--use-nl-triangle", action="store_true")
    p.add_argument("--use-latent-ce", action="store_true")
    p.add_argument("--use-yield-latent-ce", action="store_true")
    p.add_argument("--denoise-mode", type=str, default="raw")
    p.add_argument("--perm-scale-norm", action="store_true")
    p.add_argument("--perm-sd-floor", type=float, default=0.02)
    p.add_argument("--perm-var-cap", type=float, default=0.0)
    p.add_argument("--ce-dropout", type=float, default=0.50)
    p.add_argument("--mo-mass-probs", type=str, default="0.70,0.20,0.035,0.065")
    p.add_argument("--so-mass-probs", type=str, default="0.38,0.32,0.13,0.17")
    p.add_argument("--frag-dropout", type=float, default=None, help="Default: pretrained value, or 0.08 for a fresh run")
    p.add_argument("--no-v4-copy-veto", action="store_true")
    p.add_argument("--no-hard-rivals", action="store_true")
    p.add_argument("--n-switch-per-owner", type=int, default=2)
    p.add_argument("--n-gen-per-owner", type=int, default=1)
    p.add_argument("--n-switch-so", type=int, default=4)
    p.add_argument("--n-gen-so", type=int, default=2)
    p.add_argument("--max-corpus-rivals", type=int, default=4)
    p.add_argument("--e180-weight", type=float, default=0.25)
    p.add_argument("--ce-cent-frac", type=float, default=0.50)
    p.add_argument("--ce-adj-formula-size-prior", action="store_true")
    p.add_argument("--qce-weight", type=float, default=0.50)
    p.add_argument("--offdiag-gauge-weight", type=float, default=0.20)
    p.add_argument("--truth-gauge-weight", type=float, default=0.35)
    p.add_argument("--poe-weight", type=float, default=0.50)
    p.add_argument("--perm-var-weight", type=float, default=0.05)
    p.add_argument("--perm-pair-weight", type=float, default=0.40)
    p.add_argument("--perm-cov-weight", type=float, default=0.25)
    p.add_argument("--bi-weight", type=float, default=0.60)
    p.add_argument("--bi-iso-frac", type=float, default=0.60)
    p.add_argument("--bi-perm-weight", type=float, default=0.40)
    p.add_argument("--xform-weight", type=float, default=0.15)
    p.add_argument("--xform-margin", type=float, default=2.5)
    p.add_argument("--yield-kl-weight", type=float, default=0.35)
    p.add_argument("--yield-quartet-weight", type=float, default=0.20)
    p.add_argument("--bi-queue-size", type=int, default=0)
    p.add_argument("--bi-queue-start-step", type=int, default=400)
    p.add_argument("--aux-peak-weight", type=float, default=0.10)
    p.add_argument("--ce-aux-weight", type=float, default=0.0)
    p.add_argument("--bridge-pairs", type=int, default=0)
    p.add_argument("--bridge-s-max", type=int, default=3)
    p.add_argument("--cv-groups", type=int, default=0)
    p.add_argument("--view-bridge-weight", type=float, default=0.0)
    p.add_argument("--cv-ce-weight", type=float, default=0.0)
    p.add_argument("--cv-kl-weight", type=float, default=0.0)
    p.add_argument("--cv-kl-temp", type=float, default=1.5)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--muon-lr", type=float, default=4e-3)
    p.add_argument("--weight-decay", type=float, default=0.03)
    p.add_argument("--muon-wd", type=float, default=0.03)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=3000)
    p.add_argument("--stop-after-sec", type=float, default=0.0)
    p.add_argument("--profile-steps", type=int, default=0)
    p.add_argument("--resume", default="")
    p.add_argument("--init-from", default="", help="Warm-start from a pretrained TreeCross checkpoint")
    p.add_argument("--l2sp-weight", type=float, default=0.0, help="Weight on half the squared distance to pretrained weights")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    use_comp = bool(args.use_comparative and not args.no_comparative)
    cfg = TreeCrossTrainConfig(
        run_dir=args.run_dir,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        u_groups=args.u_groups,
        u_single_owner=args.u_single_owner,
        include_single_owners=not args.no_single_owners,
        mass_balanced=not args.no_mass_balanced,
        minor_adduct_boost=args.minor_adduct_boost,
        domain_rebalance=args.domain_rebalance,
        tanimoto_hard_frac=args.tanimoto_hard_frac,
        xform_cand_prob=args.xform_cand_prob,
        xform_f_max=args.xform_f_max,
        xform_tol_ppm=args.xform_tol_ppm,
        k_mem=args.k_mem,
        cands=args.cands,
        p_max=args.p_max,
        s_max=args.s_max,
        a_max=args.a_max,
        perm_queries=args.perm_queries,
        mol_hidden=args.mol_hidden,
        use_fp_seed=not args.no_fp_seed,
        fp_bit_dropout=args.fp_bit_dropout,
        use_tree_bias=not args.no_tree_bias,
        use_mist_bias=not args.no_mist_bias,
        use_atom_update=not args.no_atom_update,
        use_comparative=use_comp,
        use_peak_comp=args.use_peak_comp,
        comp_same_formula_only=args.comp_same_formula_only,
        use_cleaved_bond=not args.no_cleaved_bond,
        use_intensity_budget=not args.no_intensity_budget,
        use_yield_head=not args.no_yield_head,
        use_ssmax=args.use_ssmax,
        use_p2a_hit_bias=args.use_p2a_hit_bias,
        use_stepped_flag=args.use_stepped_flag,
        grass_tau=args.grass_tau,
        use_dead_scan_veto=args.use_dead_scan_veto,
        dead_scan_min_expl=args.dead_scan_min_expl,
        dead_scan_good_thresh=args.dead_scan_good_thresh,
        use_nl_pair_bias=args.use_nl_pair_bias,
        use_nl_triangle=args.use_nl_triangle,
        use_latent_ce=args.use_latent_ce,
        use_yield_latent_ce=args.use_yield_latent_ce,
        denoise_mode=args.denoise_mode,
        perm_scale_norm=args.perm_scale_norm,
        perm_sd_floor=args.perm_sd_floor,
        perm_var_cap=args.perm_var_cap,
        ce_dropout=args.ce_dropout,
        mo_mass_bin_probs=tuple(float(x) for x in args.mo_mass_probs.split(",")),
        so_mass_bin_probs=tuple(float(x) for x in args.so_mass_probs.split(",")),
        frag_dropout=args.frag_dropout,
        use_v4_copy_veto=not args.no_v4_copy_veto,
        include_hard_rivals=not args.no_hard_rivals,
        n_switch_per_owner=args.n_switch_per_owner,
        n_gen_per_owner=args.n_gen_per_owner,
        n_switch_so=args.n_switch_so,
        n_gen_so=args.n_gen_so,
        max_corpus_rivals=args.max_corpus_rivals,
        e180_weight=args.e180_weight,
        ce_cent_frac=args.ce_cent_frac,
        ce_adj_formula_size_prior=args.ce_adj_formula_size_prior,
        qce_weight=args.qce_weight,
        offdiag_gauge_weight=args.offdiag_gauge_weight,
        truth_gauge_weight=args.truth_gauge_weight,
        poe_weight=args.poe_weight,
        perm_var_weight=args.perm_var_weight,
        perm_pair_weight=args.perm_pair_weight,
        perm_cov_weight=args.perm_cov_weight,
        bi_weight=args.bi_weight,
        bi_iso_frac=args.bi_iso_frac,
        bi_perm_weight=args.bi_perm_weight,
        xform_weight=args.xform_weight,
        xform_margin=args.xform_margin,
        yield_kl_weight=args.yield_kl_weight,
        yield_quartet_weight=args.yield_quartet_weight,
        bi_queue_size=args.bi_queue_size,
        bi_queue_start_step=args.bi_queue_start_step,
        aux_peak_weight=args.aux_peak_weight,
        ce_aux_weight=args.ce_aux_weight,
        bridge_pairs=args.bridge_pairs,
        bridge_s_max=args.bridge_s_max,
        cv_groups=args.cv_groups,
        view_bridge_weight=args.view_bridge_weight,
        cv_ce_weight=args.cv_ce_weight,
        cv_kl_weight=args.cv_kl_weight,
        cv_kl_temp=args.cv_kl_temp,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        muon_wd=args.muon_wd,
        workers=args.workers,
        log_every=args.log_every,
        save_every=args.save_every,
        stop_after_sec=args.stop_after_sec,
        profile_steps=args.profile_steps,
        resume=args.resume,
        init_from=args.init_from,
        l2sp_weight=args.l2sp_weight,
        compile=not args.no_compile,
        seed=args.seed,
    )
    run_train(cfg)


if __name__ == "__main__":
    main()
