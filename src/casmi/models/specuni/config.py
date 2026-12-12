"""Configuration for SpecUni v1."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from casmi.forward.physics_v5 import PhysicsV5Config
from casmi.treecross.model import TreeCrossConfig


@dataclass
class SpecUniConfig:
    """Complete configuration for SpecUni v1 (~27.8M params, 100% domain-free chemistry)."""

    # Shared pure-graph MoleculeEncoder + FragmentCascade (matches Forward-v5-Physics-v3)
    d_mol: int = 256
    mol_layers: int = 6
    mol_heads: int = 8
    mol_ffn_mult: int = 4
    d_pair: int = 128
    frag_layers: int = 2
    frag_heads: int = 4
    frag_cascade_dag: bool | str = False
    n_adducts: int = 22
    n_energies: int = 3
    noise_dim: int = 128
    noise_layers: int = 2
    noise_ffn: int = 4
    absence_weight: float = 0.15
    absence_floor_nats: float = -6.0
    ce_param_temp: float = 4.0
    fwd_grass_tau: float = 0.0005
    no_ce_quadrature: bool = True
    learned_stepped_weights: bool = True
    ce_noise_summary: bool = True
    censored_floor: bool = False
    energy_before_hidden: bool = True
    checkpoint_energies: bool = True

    # IonizeBayes sub-head on shared A_states + 54 zero-RDKit physchem descriptors
    n_physchem: int = 54
    d_ion_phys: int = 128
    d_ion_trunk: int = 256
    ion_attn_heads: int = 4
    ion_hetero_clamp: float = 1.5
    ion_coupled_latent: bool = True
    ion_dropout: float = 0.10
    n_train_libs: int = 10

    # Shared Multi-Scan Spectrum Trunk (O(B_q))
    d_spec: int = 384
    spec_layers: int = 6
    spec_heads: int = 8
    spec_ffn_mult: int = 4
    n_fourier: int = 64
    s_max: int = 12
    p_max: int = 160
    a_max: int = 80
    use_stepped_flag: bool = True
    use_dead_scan_veto: bool = True
    dead_scan_min_expl: float = 0.10
    dead_scan_good_thresh: float = 0.25
    cross_grass_tau: float = 0.01

    # Head 2: TreeCross-v8-phys Bidirectional Cross-Attention + Flash v3 RAG
    d_cross: int = 256
    cross_layers: int = 3
    cross_heads: int = 8
    cross_ffn_mult: int = 4
    use_mist_bias: bool = True
    use_atom_update: bool = True
    use_comparative: bool = True
    use_peak_comp: bool = True
    comp_same_formula_only: bool = True
    use_cleaved_bond: bool = True
    use_intensity_budget: bool = True
    use_ssmax: bool = True
    use_p2a_hit_bias: bool = True
    use_library_rag: bool = False
    rag_dropout: float = 0.35
    rag_direct_gate_scale: float = 2.0
    use_exact_flash_feat: bool = False
    use_c1_readout: bool = False
    c1_dropout: float = 0.35
    c1_gate_scale: float = 5.0
    use_regio_donor_refiner: bool = False  # Same-formula FormulaDonorDiffRefiner (default False for 100% compat)
    regio_refiner_dim: int = 64
    regio_refiner_heads: int = 4
    use_in_context_library: bool = False
    in_ctx_drop_prob: float = 0.45
    grad_checkpoint_layers: bool = True
    dropout: float = 0.10
    layerscale_init: float = 0.0  # >0 enables per-channel learnable LayerScale in TreeCrossAxialLayer & SpecDuel

    # SpecUni v7-arch upgrades (all default False for 100% v1..v6 checkpoint backward compatibility)
    use_real_frag_atoms: bool = False  # Upgrade 0: project real Head-1 fragment atom bitmasks onto (B, C, P, A)
    use_nl_pair_bias: bool = False  # Upgrade 1: FP64 neutral-loss bank + Fourier + complementarity pair bias
    use_nl_triangle: bool = False  # Upgrade 1b: Rank-8 soft triangle update inside NeutralLossPairBias
    use_attn_pooling: bool = False  # Upgrade 2: Cross-Scan Transformer + 2-slot PMA + 4-head obs/abs/atom + 4-slot peak PMA + emission-weighted form_emb

    # SpecUni v8-recycle: 1-Step Analysis-by-Synthesis Recycling (default False for 100% v1..v7 backward compat)
    use_recycle: bool = False
    recycle_eval_k: int = 16
    recycle_temp: float = 1.0
    recycle_aux_w: float = 0.25

    # SpecUni v10-graphformer: Global Atom Graph-Transformer on top of local MPNN atom states (O(N_mol))
    use_mol_graphormer: bool = False
    mol_graphormer_layers: int = 2

    # SpecUni v9-obs upgrades (all default False for 100% v1..v7 checkpoint backward compatibility)
    use_latent_ce: bool = False  # Amortized latent CE_eff inference from per-scan observable breakdown statistics
    use_prec_iso_obs: bool = False  # Zero-init Precursor & M+1/M+2 Isotope + BPI summary in spec trunk & duel head
    ce_drop_prob: float = 0.0  # Training-only CE=NaN dropout probability on known-CE scans
    bag_ce_drop_prob: float = 0.0  # Training-only whole-bag 0%-CE dropout probability (masks ALL scans in dropped bags)
    ce_drop_head1_only: bool = False  # Apply CE dropout only to Head-1 (keep MultiScanBagEncoder s_ce intact)
    ce_aux_weight: float = 0.0  # Auxiliary Huber loss weight supervising latent CE_hat against calibrated CE_eff
    # SpecUni v34-ZeroCE-PeakDiff: training-only cross-instrument power-law intensity warp (gamma in [lo, hi])
    intensity_warp_prob: float = 0.0
    intensity_warp_gamma_lo: float = 0.6
    intensity_warp_gamma_hi: float = 1.6
    # SpecUni v34-ZeroCE-PeakDiff: remove >=1.0 beta_fwd floor & add learnable beta_duel so s_duel is never drowned
    free_score_scales: bool = False
    # SpecUni v36-RegimeAware: 4-regime acquisition-conditioned (has_ce, is_multiscan) beta_fwd & beta_duel
    use_regime_score_scales: bool = False

    # SpecUni v11-grammarfree: Grammar-Free Peak-to-Atom & Neutral-Loss Scoring Channel (default False for 100% compat)
    use_grammar_free_nl: bool = False
    grammar_free_dim: int = 128
    grammar_free_heads: int = 4
    gf_unexplained_only: bool = False  # Gate delta_ll_gf onto 2-cut-unexplained peaks ((1 - supported) * w_norm_p)

    # SpecUni v14-masscal: Per-Scan Signed-PPM Mass-Error Self-Calibration (default False for 100% compat)
    use_mass_self_cal: bool = False

    # SpecUni v18-stepchange: AtomPeak cross-attention + PeakDuel per-peak competitive differential (default False for 100% compat)
    use_atom_peak: bool = False
    atom_peak_dim: int = 128
    atom_peak_heads: int = 4
    atom_peak_gate_init: float = 0.0
    use_peak_duel: bool = False
    peak_duel_dim: int = 64

    # SpecUni v35-Unfrozen-PeakXAttn: 2-Layer Peak-to-Atom Cross-Attention over Top-K peaks (m/z, log_int, neutral_loss, unexplained residual)
    use_peak_atom_xattn: bool = False
    peak_atom_xattn_layers: int = 2
    peak_atom_xattn_dim: int = 128
    peak_atom_xattn_heads: int = 4
    peak_atom_xattn_topk: int = 48
    peak_atom_xattn_gate_init: float = 0.05

    # SpecUni v26-PhysicsUpgrade (all default False for 100% v1..v25 checkpoint backward compatibility)
    use_bilat_unmatched: bool = False  # Explicit bilateral unexplained-peak penalty log(1 - unmatched_obs + eps)
    use_zeroce_multice_head1: bool = False  # Eval-only Head-1 Multi-CE {10,20,40,60} eV Bayesian TTA when CE=NaN/0
    use_frag_tree_pair_bias: bool = False  # Candidate-specific FragTree parent-child + NL-cascade pairwise peak edges
    use_peak_residual_duel: bool = False  # PeakDuel v2: O(K x P) per-peak explanation-residual cross-candidate attention

    # SpecUni v29-CleanMath (default False for exact 0.0 ULP v1..v28 checkpoint backward compatibility):
    #   1. Exact `item_valid` (`iv`) energy combination BEFORE `match_likelihood` (removes `all_bits` mixture warp).
    #   2. Per-row `(spec, formula)` emission-weighted `row_emb` pooling over strictly real pairs, live energies,
    #      and valid items (eliminates `slot_max_logit` cross-bag/perm leak and padding/dead-slot pollution).
    #   3. Keep `_head1_post`'s trainable `duel_frag_proj` outside `freeze_head1()`'s `torch.no_grad()`.
    clean_head1_math: bool = False

    # Pure-physics MS/MS spectrum denoising mode ("raw", "A", "B", "C", "AB", "AC", "BC", "ABC")
    # Persisted in checkpoint config so Stage-2a, Stage-2b, and Eval always maintain exact parity!
    denoise_mode: str = "raw"

    # C1 exact-eligible gate policy persisted in checkpoint config so eval/serve enforce it fail-closed.
    c1_gate_exact_eligible: bool = False

    # Head 3: SpecDuel Antisymmetric Pairwise Arbitrator
    d_duel: int = 128
    d_frag_emb: int = 32
    d_h_proj: int = 64
    duel_axial_layers: int = 2
    duel_heads: int = 4
    top_ions: int = 32
    absent_per_cand: int = 5
    absent_prob_floor: float = 0.005
    absent_tol_ppm: float = 15.0
    absent_tol_abs: float = 0.003
    max_absent_channels: int = 32
    duel_bound: float = 3.0

    # Head 4: Calibrated p_absent null-candidate head
    use_absent_head: bool = True

    # Adduct vocabulary (matches Forward-v5-Physics-v3)
    adducts: list[str] = field(default_factory=list)

    def to_physics_v5_config(self) -> PhysicsV5Config:
        """Build the exact domain-blind PhysicsV5Config for Head 1."""
        return PhysicsV5Config(
            d_model=self.d_mol,
            n_layers=self.mol_layers,
            n_heads=self.mol_heads,
            ffn_mult=self.mol_ffn_mult,
            dropout=0.0,
            d_pair=self.d_pair,
            n_adducts=self.n_adducts,
            library=False,
            qk_norm=True,
            zero_init=True,
            relu2=True,
            attn_pool_heads=4,
            noise_gate="peak",
            noise_dim=self.noise_dim,
            noise_layers=self.noise_layers,
            noise_ffn=self.noise_ffn,
            frag_layers=self.frag_layers,
            frag_heads=self.frag_heads,
            frag_cascade=True,
            frag_cascade_scale=False,
            frag_cascade_asym=False,
            frag_cascade_dag=self.frag_cascade_dag,
            n_energies=self.n_energies,
            absence_weight=self.absence_weight,
            absence_floor_nats=self.absence_floor_nats,
            ce_param_temp=self.ce_param_temp,
            grass_tau=self.fwd_grass_tau,
            censored_floor=self.censored_floor,
            energy_before_hidden=self.energy_before_hidden,
            checkpoint_cascade=self.grad_checkpoint_layers,
            checkpoint_energies=self.checkpoint_energies,
            no_ce_quadrature=self.no_ce_quadrature,
            learned_stepped_weights=self.learned_stepped_weights,
            ce_noise_summary=self.ce_noise_summary,
        )

    def to_treecross_spec_config(self) -> TreeCrossConfig:
        """Build the MultiScanBagEncoder config for the shared spectrum trunk."""
        return TreeCrossConfig(
            d_spec=self.d_spec,
            spec_layers=self.spec_layers,
            spec_heads=self.spec_heads,
            spec_ffn_mult=self.spec_ffn_mult,
            n_fourier=self.n_fourier,
            n_adducts=max(32, self.n_adducts),
            p_max=self.p_max,
            s_max=self.s_max,
            d_mol=self.d_mol,
            d_cross=self.d_cross,
            cross_layers=self.cross_layers,
            cross_heads=self.cross_heads,
            cross_ffn_mult=self.cross_ffn_mult,
            use_fp_seed=False,
            use_stepped_flag=self.use_stepped_flag,
            grass_tau=self.cross_grass_tau,
            use_dead_scan_veto=self.use_dead_scan_veto,
            dead_scan_min_expl=self.dead_scan_min_expl,
            dead_scan_good_thresh=self.dead_scan_good_thresh,
            use_nl_pair_bias=self.use_nl_pair_bias,
            use_nl_triangle=self.use_nl_triangle,
            use_prec_iso_obs=self.use_prec_iso_obs,
            dropout=self.dropout,
        )

    @classmethod
    def from_v5_run_dir(cls, run_dir: Path, **overrides) -> SpecUniConfig:
        """Create a SpecUniConfig aligned with a Forward-v5-Physics-v3 run directory."""
        cfg_path = Path(run_dir) / "config.json"
        meta = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
        mc = meta.get("model", {})
        kw: dict = {
            "d_mol": int(mc.get("d_model", 256)),
            "mol_layers": int(mc.get("n_layers", 6)),
            "mol_heads": int(mc.get("n_heads", 8)),
            "mol_ffn_mult": int(mc.get("ffn_mult", 4)),
            "d_pair": int(mc.get("d_pair", 128)),
            "frag_layers": int(mc.get("frag_layers", 2)),
            "frag_heads": int(mc.get("frag_heads", 4)),
            "frag_cascade_dag": mc.get("frag_cascade_dag", False),
            "n_adducts": int(mc.get("n_adducts", 22)),
            "n_energies": int(mc.get("n_energies", 3)),
            "noise_dim": int(mc.get("noise_dim", 128)),
            "noise_layers": int(mc.get("noise_layers", 2)),
            "noise_ffn": int(mc.get("noise_ffn", 4)),
            "absence_weight": float(mc.get("absence_weight", 0.15)),
            "absence_floor_nats": float(mc.get("absence_floor_nats", -6.0)),
            "ce_param_temp": float(mc.get("ce_param_temp", 4.0)),
            "fwd_grass_tau": float(mc.get("grass_tau", 0.0005)),
            "no_ce_quadrature": bool(mc.get("no_ce_quadrature", True)),
            "learned_stepped_weights": bool(mc.get("learned_stepped_weights", True)),
            "ce_noise_summary": bool(mc.get("ce_noise_summary", True)),
            "censored_floor": bool(mc.get("censored_floor", False)),
            "energy_before_hidden": bool(mc.get("energy_before_hidden", True)),
            "adducts": list(meta.get("adducts", [])),
        }
        kw.update(overrides)
        return cls(**kw)
