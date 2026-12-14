from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from casmi.pipeline.crossfit import lists, pack

PIPELINE_CONFIG_SCHEMA = "casmi.pipeline.v1"
PIPELINE_CONFIG_NAME = "pipeline_config.json"

STAGE1_KINDS = ("crossfit", "bag")
C1_MODES = ("mixture", "bayes_odds", "bayes_product", "bayes_log_odds")
C3_MODES = ("off", "static", "online")
C3_INTERLEAVES = ("auto", "bayesian", "splice")
C3_GATE_ISO_METRICS = ("ll_gen", "score")
C3_WRITER_PRESETS = (
    "auto",
    "v4_full",
    "v4_full_96",
    "db_fp",
    "db_fp_96",
    "refine_db",
    "fp_balanced",
    "lib_only",
    "v2",
    "v1",
    "blind",
    "blind_fp",
)
GPU_STAGE_POLICIES = ("auto", "true", "false")
SHIFT_POLICIES = ("auto", "true", "false")
PPM_CAL_POLICIES = ("auto", "off")
BAG_MAX_SCANS = 7
BAG_MAX_PEAKS = pack.PEAKS


def _require_bool(name: str, val: object) -> None:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")


def _require_int(name: str, val: object, *, min_val: int, max_val: int | None = None) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be an int >= {min_val}, got {val!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val!r}")


def _require_float(
    name: str,
    val: object,
    *,
    min_val: float | None = None,
    gt_val: float | None = None,
    max_val: float | None = None,
) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and fval < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val!r}")
    if gt_val is not None and fval <= gt_val:
        raise ValueError(f"{name} must be > {gt_val}, got {val!r}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val!r}")


def _require_float_tuple(name: str, val: object) -> tuple[float, ...]:
    if not isinstance(val, (tuple, list)) or len(val) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of finite floats, got {val!r}")
    out: list[float] = []
    for item in val:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} elements must be finite floats, got {item!r}")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"{name} elements must be finite, got {item!r}")
        out.append(fval)
    return tuple(out)


def _require_relpath_tuple(name: str, val: object) -> tuple[str, ...]:
    if not isinstance(val, (tuple, list)):
        raise ValueError(f"{name} must be a sequence of relative path strings, got {val!r}")
    out: list[str] = []
    for item in val:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} elements must be non-empty strings, got {item!r}")
        p = Path(item)
        if p.is_absolute() or not p.parts or ".." in p.parts:
            raise ValueError(f"{name} elements must be relative paths without '..', got {item!r}")
        out.append(p.as_posix())
    return tuple(out)


def _require_path_tuple(name: str, val: object) -> tuple[str, ...]:
    if not isinstance(val, (tuple, list)):
        raise ValueError(f"{name} must be a sequence of path strings, got {val!r}")
    out: list[str] = []
    for item in val:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} elements must be non-empty strings, got {item!r}")
        p = Path(item)
        if not p.parts or ".." in p.parts:
            raise ValueError(f"{name} elements must not contain '..', got {item!r}")
        out.append(p.as_posix())
    return tuple(out)


@dataclass(frozen=True)
class PipelineConfig:
    schema: str = PIPELINE_CONFIG_SCHEMA
    stage1_kind: str = "crossfit"
    ppm: float = lists.WINDOW_PPM
    ppm_fallback: float = 45.0
    ppm_fallback_min_cands: int = 8
    mass_soft_ppm: float = 0.0
    isotope_salt_fallback: bool = True
    bag_ckpts: tuple[str, ...] = ()
    iso_ckpts: tuple[str, ...] = ()
    max_scans: int = 7
    max_peaks: int = 96
    bag_total_peaks: int = 384
    above_precursor_da: float = 2.5
    multi_adduct_window: bool = True
    topk: int = 96
    both_top: bool = True
    iso_max_scans: int | None = None
    iso_topk: int = 48
    iso_pre_frac: float = 0.75
    iso_pair_budget: int = 400_000
    iso_tta_ppm: tuple[float, ...] = (0.0,)
    iso_tta_ce: tuple[float, ...] = (0.0,)
    w_bag: float = 1.0
    w_cross: float = 1.0
    w_cross_post: float | None = None
    w_iso: float = 0.0
    w_iso_ll_gen: float | None = None
    w_iso_bilat: float | None = None
    w_iso_slate: float | None = None
    w_an: float = 0.0
    alpha_prior: float = 0.0
    prior_margin_scale: float = 0.0
    c1_mode: str = "bayes_odds"
    c1_eps_cat: float = 0.25
    c1_log_odds_weight: float = 1.5
    c1_log_odds_bias: float = 0.0
    c1_log_odds_gap_scale: float = 1.5
    c1_log_odds_cap: float = 12.0
    c1_absent_floor: float | None = 0.15
    c1_neural_temp: float | None = None
    c1_top_k: int = 10
    c1_top_lib_hits: int | None = None
    c1_tol_ppm: float = 0.0
    c1_centroid_da: float = 0.0
    c1_inject_in_slate: bool | None = None
    c1_slate_min_sim: float = 0.45
    c1_neural_rerank_w: float | None = None
    hidden_electron_shift: str = "auto"
    online_ppm_calibration: str = "auto"
    ppm_cal_deadzone: float = 1.2
    use_isophys: bool = False
    use_c1_gate: bool = False
    use_c1_extlib: bool = False
    use_c1_massbank2026: bool = True
    use_c1_open_ext: bool = False
    use_analog: bool = False
    use_analog_extlib: bool = False
    analog_offload_coo: bool = False
    analog_withhold_own: bool = True
    use_c3: bool = False
    c3_mode: str = "off"
    c3_interleave: str = "auto"
    c3_gate_c1_max: float = 0.75
    c3_gate_iso_max: float = 2.0
    c3_gate_iso_metric: str = "ll_gen"
    c3_gate_ll_gen_max: float = 0.75
    c3_gate_trigger_min: float = 0.0
    c3_gate_s2_absent_min: float | None = None
    c3_max_iso_cands: int = 96
    c3_vocab_dir: str | None = None
    c3_splice_score: float | None = None
    c3_max_inject: int = 12
    c3_writer_ckpt: str = ""
    c3_writer_preset: str = "auto"
    c3_writer_max_formulas: int = 2
    c3_writer_draws: int = 128
    c3_writer_temp: float = 0.9
    c3_writer_top_k: int = 48
    c3_round2_refine: bool = False
    c3_round2_draws: int = 64
    c3_round2_max_cands: int = 48
    s2v6_ckpt: str = ""
    s2v6_ckpts: tuple[str, ...] = ()
    s2v6_alpha_bio: float = 1.0
    s2v6_zero_prior: bool = False
    s2v6_max_cands: int = 64
    s2v6_max_peaks: int = 64
    stage_gpu_models: str = "auto"
    chunk_size: int = 16384

    def __post_init__(self) -> None:
        if self.schema != PIPELINE_CONFIG_SCHEMA:
            raise ValueError(f"unsupported pipeline config schema: {self.schema!r} (expected {PIPELINE_CONFIG_SCHEMA!r})")
        if self.stage1_kind not in STAGE1_KINDS:
            raise ValueError(f"stage1_kind must be one of {STAGE1_KINDS}, got {self.stage1_kind!r}")
        if self.c1_mode not in C1_MODES:
            raise ValueError(f"c1_mode must be one of {C1_MODES}, got {self.c1_mode!r}")
        if self.hidden_electron_shift not in SHIFT_POLICIES:
            raise ValueError(
                f"hidden_electron_shift must be one of {SHIFT_POLICIES}, got {self.hidden_electron_shift!r}"
            )
        if self.online_ppm_calibration not in PPM_CAL_POLICIES:
            raise ValueError(
                f"online_ppm_calibration must be one of {PPM_CAL_POLICIES}, got {self.online_ppm_calibration!r}"
            )
        _require_float("ppm_cal_deadzone", self.ppm_cal_deadzone, min_val=0.0, max_val=20.0)
        _require_float("ppm", self.ppm, gt_val=0.0)
        _require_float("ppm_fallback", self.ppm_fallback, min_val=0.0)
        _require_int("ppm_fallback_min_cands", self.ppm_fallback_min_cands, min_val=0)
        _require_float("mass_soft_ppm", self.mass_soft_ppm, min_val=0.0, max_val=50.0)
        _require_bool("isotope_salt_fallback", self.isotope_salt_fallback)
        object.__setattr__(self, "bag_ckpts", _require_relpath_tuple("bag_ckpts", self.bag_ckpts))
        object.__setattr__(self, "iso_ckpts", _require_relpath_tuple("iso_ckpts", self.iso_ckpts))
        _require_int("max_scans", self.max_scans, min_val=1, max_val=BAG_MAX_SCANS if self.stage1_kind == "bag" else None)
        _require_int("max_peaks", self.max_peaks, min_val=1, max_val=BAG_MAX_PEAKS if self.stage1_kind == "bag" else None)
        _require_int("bag_total_peaks", self.bag_total_peaks, min_val=24, max_val=496)
        _require_float("above_precursor_da", self.above_precursor_da, min_val=0.0)
        _require_bool("multi_adduct_window", self.multi_adduct_window)
        _require_int("topk", self.topk, min_val=1)
        _require_bool("both_top", self.both_top)
        if self.iso_max_scans is not None:
            _require_int("iso_max_scans", self.iso_max_scans, min_val=1)
        _require_int("iso_topk", self.iso_topk, min_val=0)
        _require_float("iso_pre_frac", self.iso_pre_frac, min_val=0.0, max_val=1.0)
        _require_int("iso_pair_budget", self.iso_pair_budget, min_val=1)
        object.__setattr__(self, "iso_tta_ppm", _require_float_tuple("iso_tta_ppm", self.iso_tta_ppm))
        object.__setattr__(self, "iso_tta_ce", _require_float_tuple("iso_tta_ce", self.iso_tta_ce))
        _require_float("w_bag", self.w_bag)
        _require_float("w_cross", self.w_cross)
        if self.w_cross_post is not None:
            _require_float("w_cross_post", self.w_cross_post)
        _require_float("w_iso", self.w_iso)
        if self.w_iso_ll_gen is not None:
            _require_float("w_iso_ll_gen", self.w_iso_ll_gen)
        if self.w_iso_bilat is not None:
            _require_float("w_iso_bilat", self.w_iso_bilat)
        if self.w_iso_slate is not None:
            _require_float("w_iso_slate", self.w_iso_slate)
        _require_float("w_an", self.w_an)
        _require_float("alpha_prior", self.alpha_prior)
        _require_float("prior_margin_scale", self.prior_margin_scale, min_val=0.0)
        _require_float("c1_eps_cat", self.c1_eps_cat, min_val=0.0)
        _require_float("c1_log_odds_weight", self.c1_log_odds_weight, min_val=0.0)
        _require_float("c1_log_odds_bias", self.c1_log_odds_bias)
        _require_float("c1_log_odds_gap_scale", self.c1_log_odds_gap_scale, min_val=0.0)
        _require_float("c1_log_odds_cap", self.c1_log_odds_cap, min_val=0.0)
        if self.c1_absent_floor is not None:
            _require_float("c1_absent_floor", self.c1_absent_floor, min_val=0.0, max_val=1.0)
        if self.c1_neural_temp is not None:
            _require_float("c1_neural_temp", self.c1_neural_temp, gt_val=0.0)
        _require_int("c1_top_k", self.c1_top_k, min_val=1)
        if self.c1_top_lib_hits is not None:
            _require_int("c1_top_lib_hits", self.c1_top_lib_hits, min_val=1)
        _require_float("c1_tol_ppm", self.c1_tol_ppm, min_val=0.0)
        _require_float("c1_centroid_da", self.c1_centroid_da, min_val=0.0)
        if self.c1_inject_in_slate is not None:
            _require_bool("c1_inject_in_slate", self.c1_inject_in_slate)
        _require_float("c1_slate_min_sim", self.c1_slate_min_sim, min_val=0.0, max_val=1.0)
        if self.c1_neural_rerank_w is not None:
            _require_float("c1_neural_rerank_w", self.c1_neural_rerank_w, min_val=0.0)
        _require_bool("use_isophys", self.use_isophys)
        _require_bool("use_c1_gate", self.use_c1_gate)
        _require_bool("use_c1_extlib", self.use_c1_extlib)
        _require_bool("use_c1_massbank2026", self.use_c1_massbank2026)
        _require_bool("use_c1_open_ext", self.use_c1_open_ext)
        if self.use_c1_extlib and not self.use_c1_gate:
            raise ValueError("use_c1_extlib=True requires use_c1_gate=True")
        _require_bool("use_analog", self.use_analog)
        _require_bool("use_analog_extlib", self.use_analog_extlib)
        if self.use_analog_extlib and not self.use_analog:
            raise ValueError("use_analog_extlib=True requires use_analog=True")
        _require_bool("analog_offload_coo", self.analog_offload_coo)
        _require_bool("analog_withhold_own", self.analog_withhold_own)
        _require_bool("use_c3", self.use_c3)
        if self.c3_mode not in C3_MODES:
            raise ValueError(f"c3_mode must be one of {C3_MODES}, got {self.c3_mode!r}")
        if self.c3_interleave not in C3_INTERLEAVES:
            raise ValueError(f"c3_interleave must be one of {C3_INTERLEAVES}, got {self.c3_interleave!r}")
        if self.stage_gpu_models not in GPU_STAGE_POLICIES:
            raise ValueError(
                f"stage_gpu_models must be one of {GPU_STAGE_POLICIES}, got {self.stage_gpu_models!r}"
            )
        _require_float("c3_gate_c1_max", self.c3_gate_c1_max, min_val=0.0)
        _require_float("c3_gate_iso_max", self.c3_gate_iso_max)
        if self.c3_gate_iso_metric not in C3_GATE_ISO_METRICS:
            raise ValueError(
                f"c3_gate_iso_metric must be one of {C3_GATE_ISO_METRICS}, got {self.c3_gate_iso_metric!r}"
            )
        _require_float("c3_gate_ll_gen_max", self.c3_gate_ll_gen_max)
        _require_float("c3_gate_trigger_min", self.c3_gate_trigger_min, min_val=0.0, max_val=1.0)
        if self.c3_gate_s2_absent_min is not None:
            _require_float("c3_gate_s2_absent_min", self.c3_gate_s2_absent_min)
        _require_int("c3_max_iso_cands", self.c3_max_iso_cands, min_val=0)
        if self.c3_vocab_dir is not None and (not isinstance(self.c3_vocab_dir, str) or not self.c3_vocab_dir.strip()):
            raise ValueError(f"c3_vocab_dir must be a non-empty string or None, got {self.c3_vocab_dir!r}")
        if self.c3_splice_score is not None:
            _require_float("c3_splice_score", self.c3_splice_score)
        _require_int("c3_max_inject", self.c3_max_inject, min_val=0)
        if not isinstance(self.c3_writer_ckpt, str):
            raise ValueError(f"c3_writer_ckpt must be a string, got {self.c3_writer_ckpt!r}")
        if self.c3_writer_ckpt != "":
            if not self.c3_writer_ckpt.strip():
                raise ValueError(f"c3_writer_ckpt must not be whitespace-only, got {self.c3_writer_ckpt!r}")
            if self.c3_writer_ckpt != "auto" and ".." in Path(self.c3_writer_ckpt).parts:
                raise ValueError(f"c3_writer_ckpt must not contain '..', got {self.c3_writer_ckpt!r}")
        if self.c3_writer_preset not in C3_WRITER_PRESETS:
            raise ValueError(
                f"c3_writer_preset must be one of {C3_WRITER_PRESETS}, got {self.c3_writer_preset!r}"
            )
        _require_int("c3_writer_max_formulas", self.c3_writer_max_formulas, min_val=1)
        _require_int("c3_writer_draws", self.c3_writer_draws, min_val=1)
        _require_float("c3_writer_temp", self.c3_writer_temp, gt_val=0.0)
        _require_int("c3_writer_top_k", self.c3_writer_top_k, min_val=1)
        _require_bool("c3_round2_refine", self.c3_round2_refine)
        _require_int("c3_round2_draws", self.c3_round2_draws, min_val=16)
        _require_int("c3_round2_max_cands", self.c3_round2_max_cands, min_val=8)
        if not isinstance(self.s2v6_ckpt, str):
            raise ValueError(f"s2v6_ckpt must be a string, got {self.s2v6_ckpt!r}")
        if self.s2v6_ckpt != "":
            if not self.s2v6_ckpt.strip():
                raise ValueError(f"s2v6_ckpt must not be whitespace-only, got {self.s2v6_ckpt!r}")
            if ".." in Path(self.s2v6_ckpt).parts:
                raise ValueError(f"s2v6_ckpt must not contain '..', got {self.s2v6_ckpt!r}")
        object.__setattr__(self, "s2v6_ckpts", _require_path_tuple("s2v6_ckpts", self.s2v6_ckpts))
        _require_float("s2v6_alpha_bio", self.s2v6_alpha_bio, min_val=0.0)
        _require_bool("s2v6_zero_prior", self.s2v6_zero_prior)
        _require_int("s2v6_max_cands", self.s2v6_max_cands, min_val=1)
        _require_int("s2v6_max_peaks", self.s2v6_max_peaks, min_val=1)
        _require_int("chunk_size", self.chunk_size, min_val=1)

    def effective_c3_mode(self) -> str:
        if self.c3_mode != "off":
            return self.c3_mode
        return "static" if self.use_c3 else "off"

    def effective_c3_interleave(self) -> str:
        if self.c3_interleave != "auto":
            return self.c3_interleave
        return "bayesian" if self.effective_c3_mode() == "online" else "splice"

    def effective_w_cross_post(self) -> float:
        return float(self.w_cross if self.w_cross_post is None else self.w_cross_post)

    def effective_iso_max_scans(self) -> int:
        return int(self.max_scans if self.iso_max_scans is None else self.iso_max_scans)

    def has_iso_component_weights(self) -> bool:
        return (
            self.w_iso_ll_gen is not None
            or self.w_iso_bilat is not None
            or self.w_iso_slate is not None
        )

    def effective_s2v6_ckpts(self) -> tuple[str, ...]:
        if self.s2v6_ckpts:
            return self.s2v6_ckpts
        return (self.s2v6_ckpt,) if self.s2v6_ckpt else ()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> PipelineConfig:
        if not isinstance(data, dict):
            raise ValueError(f"pipeline config must be a JSON object, got {type(data).__name__}")
        if data.get("schema") != PIPELINE_CONFIG_SCHEMA:
            raise ValueError(f"unsupported pipeline config schema: {data.get('schema')!r}")
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"unknown PipelineConfig fields: {unknown}")
        parsed = dict(data)
        for key in ("iso_tta_ppm", "iso_tta_ce"):
            if key in parsed:
                parsed[key] = _require_float_tuple(key, parsed[key])
        for key in ("bag_ckpts", "iso_ckpts"):
            if key in parsed:
                parsed[key] = _require_relpath_tuple(key, parsed[key])
        if "s2v6_ckpts" in parsed:
            parsed["s2v6_ckpts"] = _require_path_tuple("s2v6_ckpts", parsed["s2v6_ckpts"])
        return cls(**parsed)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> PipelineConfig:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"missing pipeline config: {path}")
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
