from __future__ import annotations

from dataclasses import dataclass, field

from casmi.models.forward.data import ITEM_MODES, ITEMS_V10, items_for_mode
from casmi.models.forward.model import ForwardConfig
from casmi.core.spectra import MAX_CE_VALUES

SCHEMA_VERSION = "isophys_v4"

DEFAULT_ADDUCTS: tuple[str, ...] = (
    "[M+2Na-H]+",
    "[M+C2H4N]+",
    "[M+C2H4O2-H]-",
    "[M+CH2O2-H]-",
    "[M+CH5O]+",
    "[M+Cl]-",
    "[M+H]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Na]+",
    "[M-2H2O+H]+",
    "[M-2H]-",
    "[M-C3H6NO2]-",
    "[M-CH3]-",
    "[M-H2N]+",
    "[M-H2O+H]+",
    "[M-H2O-H]-",
    "[M-H2O]+",
    "[M-H5O3]+",
    "[M-H]-",
    "[M]+",
    "[M]-",
)


@dataclass
class IsoPhysConfig:
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    ffn_mult: int = 4
    dropout: float = 0.0
    n_adducts: int = 64
    attn_pool_heads: int = 6
    d_pair: int = 128
    frag_layers: int = 3
    frag_heads: int = 4
    frag_cascade_dag: bool | str = "hybrid"
    frag_cascade_modes: int = 0
    frag_ssmax: bool = False
    frag_scale_invariant: bool = False
    adduct_energy_film: bool = False
    prob_subgraph_attr: bool = False
    qk_norm: bool = True
    zero_init: bool = True
    relu2: bool = True
    mol_attn_gate: bool = False
    mol_resid_lambdas: bool = False
    mol_v_res: bool = False
    aprotic_carrier_nl: bool = False
    noise_dim: int = 128
    noise_layers: int = 2
    noise_ffn: int = 4
    n_energies: int = 4
    items_mode: str = "v10_64"
    use_local_fg: bool = True
    use_nl_abs_sines: bool = True
    use_isotope_envelope: bool = True
    use_rich_bond_bias: bool = False
    denoise_mode: str = "raw"
    pre_denoise_abc_iso: bool = False
    richness_scan_weight: bool = False
    eval_max_peaks: int = 128
    adducts: tuple[str, ...] = DEFAULT_ADDUCTS
    grass_tau: float = 0.01
    f_obs_min: float = 1e-3
    f_obs_max: float = 0.25
    censored_floor: bool = True
    post_isotope_censor: bool = False
    freeze_floor_shift: bool = False
    unweighted_bernoulli_miss: bool = False
    miss_low_mz_cutoff: bool = False
    cut_chem_feats: bool = False
    latent_ppm_grid: tuple[float, ...] = ()
    latent_ppm_two_regime: bool = False
    latent_ppm_prior_std: float = 3.5
    cos_loss_weight: float = 0.0
    frag_kl_weight: float = 0.0
    absence_weight: float = 0.5
    absence_floor_nats: float = -6.0
    bernoulli_miss_weight: float = 0.5
    bernoulli_miss_eps: float = 0.02
    checkpoint_energies: bool = True
    checkpoint_cascade: bool = False
    ce_aux_weight: float = 0.1
    bilat_enabled: bool = True
    bilat_d: int = 192
    bilat_layers: int = 3
    bilat_heads: int = 6
    bilat_ffn_mult: int = 4
    bilat_dropout: float = 0.05
    bilat_p_obs: int = 256
    bilat_m_miss: int = 16
    bilat_gate_center: float = 0.15
    bilat_gate_width: float = 0.05
    bilat_trunk_grad_scale: float = 0.1
    bilat_cut_feats: bool = False
    bilat_bound: float = 0.0
    bilat_peak_atom: bool = False
    bilat_atom_max: int = 128
    bilat_v3_pair_bias: bool = False
    bilat_scan_veto: bool = False
    bilat_rel_ppm: bool = False
    bilat_attn_gate: bool = False
    bilat_x0_resid: bool = False
    bilat_analog: bool = False
    bilat_m_tmpl: int = 8
    bilat_nonneg_gate: bool = False
    bilat_v4_norm: bool = False
    bilat_head_disabled: bool = False
    bilat_checkpoint: bool = True
    slate_diff_enabled: bool = False
    slate_diff_v2: bool = False
    slate_diff_v3: bool = False
    slate_diff_v4: bool = False
    slate_diff_v5: bool = False
    slate_diff_attn_layers: int = 1
    slate_diff_p_max: int = 64
    slate_diff_d: int = 64
    slate_diff_tau: float = 2.0
    slate_diff_bound: float = 0.0
    slate_nonneg_gate: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.adducts, list):
            self.adducts = tuple(self.adducts)
        if isinstance(self.latent_ppm_grid, list):
            self.latent_ppm_grid = tuple(float(x) for x in self.latent_ppm_grid)
        if self.items_mode not in ITEM_MODES:
            raise ValueError(f"items_mode must be one of {ITEM_MODES}, got {self.items_mode!r}")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_model % self.attn_pool_heads != 0 or (self.d_model // self.attn_pool_heads) > 64:
            raise ValueError("frag_pool requires d_model divisible by attn_pool_heads and head_dim <= 64")
        if self.d_pair not in (64, 128, 256, 512):
            raise ValueError(f"d_pair must be in (64, 128, 256, 512) for fused energy_head kernels, got {self.d_pair}")
        if self.d_pair % self.frag_heads != 0 or (self.d_pair // self.frag_heads) not in (16, 32, 64, 128):
            raise ValueError("dag_run_attention requires d_pair // frag_heads in (16, 32, 64, 128)")
        if not (1 <= self.n_energies <= MAX_CE_VALUES and self.n_energies <= 4):
            raise ValueError(f"n_energies must be in 1..4, got {self.n_energies}")
        if self.bilat_d % self.bilat_heads != 0 or (self.bilat_d // self.bilat_heads) % 4 != 0:
            raise ValueError("axial_rotate requires bilat_d // bilat_heads divisible by 4")
        if self.use_isotope_envelope and not self.adducts:
            raise ValueError("use_isotope_envelope requires non-empty adducts tuple")
        if self.bilat_peak_atom and self.bilat_heads < 3:
            raise ValueError("bilat_peak_atom requires bilat_heads >= 3")
        if self.bilat_atom_max < 1 or self.bilat_atom_max > 128:
            raise ValueError(f"bilat_atom_max must be in 1..128, got {self.bilat_atom_max}")
        if self.frag_ssmax and not self.frag_scale_invariant:
            raise ValueError("frag_ssmax=True requires frag_scale_invariant=True")
        if self.frag_cascade_modes not in (0, 3):
            raise ValueError(f"frag_cascade_modes must be 0 or 3, got {self.frag_cascade_modes}")

    @property
    def n_items(self) -> int:
        return items_for_mode(self.items_mode)

    def forward_base_config(self) -> ForwardConfig:
        return ForwardConfig(
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            ffn_mult=self.ffn_mult,
            dropout=self.dropout,
            n_adducts=self.n_adducts,
            attn_pool_heads=self.attn_pool_heads,
            d_pair=self.d_pair,
            qk_norm=self.qk_norm,
            zero_init=self.zero_init,
            relu2=self.relu2,
            attn_gate=self.mol_attn_gate,
            resid_lambdas=self.mol_resid_lambdas,
            v_res=self.mol_v_res,
            frag_layers=self.frag_layers,
            frag_heads=self.frag_heads,
            frag_cascade=self.frag_layers > 0,
            frag_cascade_dag=self.frag_cascade_dag,
            noise_gate="peak",
            noise_dim=self.noise_dim,
            noise_layers=self.noise_layers,
            noise_ffn=self.noise_ffn,
            library=False,
        )


@dataclass
class TrainConfig:
    model: IsoPhysConfig = field(default_factory=IsoPhysConfig)
    held: int = 0
    held_extra: tuple[int, ...] = ()
    phase: int = 1
    run_dir: str = "runs/isophys/f0_p1"
    init: str = ""
    mol_ssl_init: str = ""
    epochs: float = 12.0
    optimizer: str = "normuon"
    schedule: str = "cosine"
    lr: float = 4e-4
    muon_lr: float = 5e-3
    trunk_lr_scale: float = 1.0
    mol_lr_scale: float = -1.0
    mol_anchor_wd: float = 0.0
    freeze_mol_encoder: bool = False
    weight_decay: float = 0.05
    muon_wd: float = 0.05
    warmup_epochs: float = 0.5
    min_lr_frac: float = 0.05
    ema_epochs: float = 0.5
    max_grad_norm: float = 1.0
    pair_budget: int = 1_000_000
    p1_mols: int = 128
    p2_mols: int = 96
    grad_accum: int = 1
    max_scans_per_bag: int = 4
    max_peaks_per_scan: int = 128
    hits: int = 32
    edges_per_peak: float = 24.0
    row_len: int = 256
    chunk_len: int = 256
    cands_per_bag: int = 8
    wrong_formula_frac: float = 0.25
    hard_neg_strata: bool = False
    s1_hard_dir: str = ""
    analog_index_path: str = ""
    mle_weight: float = 1.0
    list_gen_weight: float = 0.5
    list_cal_weight: float = 0.0
    list_joint_weight: float = 1.0
    peak_contrast_weight: float = 0.0
    peak_contrast_margin: float = 1.0
    list_label_smoothing: float = 0.0
    bilat_l2_weight: float = 0.0
    slate_raw_l2_weight: float = 0.0
    swap_var_weight: float = 0.5
    swap_slate_weight: float = 0.0
    swap_raw_weight: float = 0.0
    swap_gen_weight: float = 0.25
    swap_every_steps: int = 1
    graphed_update: bool = True
    p_floor: float = 0.5
    floor_lo: float = 0.002
    floor_hi: float = 0.03
    p_ce_drop: float = 0.25
    ce_bag_std: float = 4.0
    ce_scan_std: float = 1.5
    balance: str = "np2"
    use_all_scans: bool = False
    filter_mass_ok: bool = False
    workers: int = 8
    seed: int = 0
    compile_mode: str = "default"
    eval_every_steps: int = 1000
    val_every_steps: int = 0
    val_lists_path: str = "data/tmp/crossfit_20261212/forward_panel_s2/lists.parquet"
    val_raw_top_path: str = ""
    log_every_steps: int = 50
    max_steps: int = 0
    heavy_3cut: bool = True
    n_items_check: int = ITEMS_V10
