from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar

from casmi.core.metric import grouped_rr, key_representatives
from casmi.pipeline.crossfit import folds

RECIPES = ("v13", "factorized")
SHAPE_BLOCKS = ("both", "spectral", "none")
GROUPS = ("spectral", "prior", "shape")
BLOCK_ROWS = 1 << 17


@dataclass(frozen=True)
class FeatureSchema:
    spectral_cols: tuple[str, ...]
    prior_cols: tuple[str, ...]
    shape_cols: tuple[str, ...] = ()
    np_clear_cols: tuple[str, ...] = ()
    categorical_cols: tuple[str, ...] = ()
    ppm_col: str | None = "ppm"
    formula_col: str = "formula"
    bag_col: str = "bag"
    truth_col: str = "is_true"
    key_col: str = "metric_key"
    lit_col: str | None = "log1p_pc_literature"
    np_flag_cols: tuple[str, ...] = ("in_coconut", "in_lotus", "in_npatlas")
    allow_exposed_library: bool = False

    def __post_init__(self) -> None:
        if not self.spectral_cols:
            raise ValueError("spectral_cols must be non-empty")
        if not self.prior_cols:
            raise ValueError("prior_cols must be non-empty")
        spec, prior, shape = set(self.spectral_cols), set(self.prior_cols), set(self.shape_cols)
        if len(spec) != len(self.spectral_cols):
            raise ValueError("spectral_cols contains duplicates")
        if len(prior) != len(self.prior_cols):
            raise ValueError("prior_cols contains duplicates")
        if len(shape) != len(self.shape_cols):
            raise ValueError("shape_cols contains duplicates")
        if (spec & prior) or (spec & shape) or (prior & shape):
            raise ValueError("spectral_cols, prior_cols, and shape_cols must be pairwise disjoint")
        if not set(self.np_clear_cols) <= prior:
            raise ValueError(f"np_clear_cols must be a subset of prior_cols: {sorted(set(self.np_clear_cols) - prior)}")
        all_raw = spec | prior | shape
        if not set(self.categorical_cols) <= all_raw:
            raise ValueError(f"categorical_cols must be a subset of feature columns: {sorted(set(self.categorical_cols) - all_raw)}")
        if self.ppm_col is not None and self.ppm_col in all_raw:
            raise ValueError(f"ppm_col {self.ppm_col!r} cannot be in spectral_cols, prior_cols, or shape_cols")
        if self.ppm_col is not None and (self.ppm_col == self.lit_col or self.ppm_col in self.np_flag_cols):
            raise ValueError(f"ppm_col {self.ppm_col!r} cannot overlap lit_col or np_flag_cols")
        if self.lit_col is not None and self.lit_col in (spec | shape):
            raise ValueError(f"lit_col {self.lit_col!r} cannot be in spectral_cols or shape_cols")
        bad_np = sorted(set(self.np_flag_cols) & (spec | shape))
        if bad_np:
            raise ValueError(f"np_flag_cols cannot be in spectral_cols or shape_cols: {bad_np}")
        if not self.allow_exposed_library:
            exposed = [c for c in (*self.spectral_cols, *self.prior_cols, *self.shape_cols)
                       if c == "in_library" or c.endswith(".in_library")]
            if exposed:
                raise ValueError(f"global library flag disallowed unless allow_exposed_library=True: {exposed}")


@dataclass(frozen=True)
class LgbConfig:
    recipe: str = "v13"
    rounds_ladder: tuple[int, ...] = (100, 200, 300, 500, 800, 1200)
    non_np_share: float = 0.22
    max_neg: int | None = 2000
    hard_neg: int = 0
    hard_by: str | None = None
    max_weight_ratio: float = 20.0
    num_leaves: int = 31
    min_data_in_leaf: int = 50
    learning_rate: float = 0.05
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    lambda_l2: float = 1.0
    truncation: int = 25
    seed: int = 20261212
    num_threads: int = 4
    shape_block: str = "both"

    def __post_init__(self) -> None:
        if self.recipe not in RECIPES:
            raise ValueError(f"recipe must be one of {RECIPES}, not {self.recipe!r}")
        if self.shape_block not in SHAPE_BLOCKS:
            raise ValueError(f"shape_block must be one of {SHAPE_BLOCKS}, not {self.shape_block!r}")
        if not self.rounds_ladder or any(r < 1 for r in self.rounds_ladder):
            raise ValueError("rounds_ladder must contain positive integers")
        if tuple(sorted(set(self.rounds_ladder))) != self.rounds_ladder:
            raise ValueError("rounds_ladder must be strictly increasing")
        if not (0.0 <= self.non_np_share < 1.0):
            raise ValueError("non_np_share must be in [0, 1)")
        if self.max_neg is not None and self.max_neg < 1:
            raise ValueError("max_neg must be None or >= 1")
        if self.hard_neg < 0:
            raise ValueError("hard_neg must be >= 0")
        if self.hard_neg > 0 and not self.hard_by:
            raise ValueError("hard_by is required when hard_neg > 0")
        if self.max_weight_ratio < 1.0:
            raise ValueError("max_weight_ratio must be >= 1.0")
        if self.num_leaves < 2 or self.min_data_in_leaf < 1 or self.truncation < 1 or self.num_threads < 1:
            raise ValueError("tree and threading hyperparameters must be valid positive integers")
        if self.learning_rate <= 0.0 or not (0.0 < self.feature_fraction <= 1.0) or not (0.0 < self.bagging_fraction <= 1.0):
            raise ValueError("learning_rate and fraction parameters out of range")
        if self.bagging_freq < 0 or self.lambda_l2 < 0.0:
            raise ValueError("bagging_freq and lambda_l2 must be non-negative")


@dataclass
class LgbCrossfitResult:
    recipe: str
    feature_names: list[str]
    group_map: dict[str, str]
    fold_rounds: dict[int, int]
    fold_temps: dict[int, float]
    oof_scores: np.ndarray
    zp_scores: np.ndarray
    swap_scores: np.ndarray
    swap_ppm_scores: np.ndarray
    boosters: dict[int, lgb.Booster]
    inner_history: dict[int, dict[int, float]]
    component_trained: dict[int, np.ndarray]
    fold_cat_categories: dict[int, dict[str, list[str]]]


def _zero_lit(dtype: pl.DataType, is_cat: bool = False) -> pl.Expr:
    if is_cat:
        return pl.lit(None, dtype=dtype)
    if dtype == pl.Boolean:
        return pl.lit(False, dtype=pl.Boolean)
    if dtype.is_integer():
        return pl.lit(0, dtype=dtype)
    if dtype.is_float():
        return pl.lit(0.0, dtype=dtype)
    return pl.lit(None, dtype=dtype)


def _enum_from_spec(spec: pl.Enum | Sequence[str]) -> pl.Enum:
    return spec if isinstance(spec, pl.Enum) else pl.Enum(list(spec))


def _cat_expr(df: pl.DataFrame, col: str, enum_spec: pl.Enum | Sequence[str] | None = None) -> pl.Expr:
    dtype = df.schema[col]
    if enum_spec is not None:
        if dtype.is_numeric() or dtype == pl.Boolean:
            raise ValueError(f"cat_enums provided for non-string column {col!r} with dtype {dtype}")
        if not (isinstance(dtype, pl.Enum) or dtype in (pl.String, pl.Categorical, pl.Null)):
            raise ValueError(f"unsupported categorical dtype {dtype} for column {col!r}")
        return pl.col(col).cast(pl.String).cast(_enum_from_spec(enum_spec), strict=False).to_physical().cast(pl.Float64)
    if isinstance(dtype, pl.Enum):
        return pl.col(col).to_physical().cast(pl.Float64)
    if dtype in (pl.String, pl.Categorical):
        cats = sorted(df[col].cast(pl.String).drop_nulls().unique().to_list())
        return pl.col(col).cast(pl.String).cast(pl.Enum(cats), strict=False).to_physical().cast(pl.Float64)
    if dtype.is_numeric() or dtype in (pl.Boolean, pl.Null):
        return pl.col(col).cast(pl.Float64).fill_nan(None)
    raise ValueError(f"unsupported categorical dtype {dtype} for column {col!r}")


def _num_expr(dtype: pl.DataType, col: str) -> pl.Expr:
    if dtype.is_numeric() or dtype in (pl.Boolean, pl.Null):
        return pl.col(col).cast(pl.Float64).fill_nan(None)
    raise ValueError(f"non-numeric column {col!r} with dtype {dtype} must be declared categorical")


def build_features(
    df: pl.DataFrame,
    schema: FeatureSchema,
    *,
    cat_enums: Mapping[str, pl.Enum | Sequence[str]] | None = None,
) -> tuple[pl.DataFrame, list[str], dict[str, str]]:
    required = {schema.bag_col, schema.formula_col, *schema.spectral_cols, *schema.prior_cols, *schema.shape_cols,
                *schema.categorical_cols}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    bag, formula = schema.bag_col, schema.formula_col
    cat_set = set(schema.categorical_cols)
    if cat_enums is not None:
        extra = set(cat_enums) - cat_set
        if extra:
            raise ValueError(f"cat_enums contains non-categorical columns: {sorted(extra)}")

    clean_cols: list[pl.Expr] = []
    seen_clean: set[str] = set()
    for c in (*schema.spectral_cols, *schema.prior_cols, *schema.shape_cols):
        if c not in seen_clean:
            seen_clean.add(c)
            if c in cat_set:
                enum_spec = cat_enums.get(c) if cat_enums is not None else None
                clean_cols.append(_cat_expr(df, c, enum_spec).alias(c))
            else:
                clean_cols.append(_num_expr(df.schema[c], c).alias(c))
    if schema.ppm_col is not None and schema.ppm_col in df.columns and schema.ppm_col not in seen_clean:
        seen_clean.add(schema.ppm_col)
        clean_cols.append(_num_expr(df.schema[schema.ppm_col], schema.ppm_col).alias(schema.ppm_col))

    work = df.with_columns(clean_cols) if clean_cols else df

    exprs: dict[str, pl.Expr] = {}
    group_map: dict[str, str] = {}

    def add(name: str, expr: pl.Expr, group: str) -> None:
        if name in group_map and group_map[name] != group:
            raise ValueError(f"feature {name!r} mapped to conflicting groups {group_map[name]!r} and {group!r}")
        exprs[name] = expr.cast(pl.Float32).alias(name)
        group_map[name] = group

    bag_len = pl.len().over(bag).cast(pl.Float64)
    form_len = pl.len().over(bag, formula).cast(pl.Float64)
    add("n_cands", bag_len.log1p(), "shape")
    add("n_formulas", pl.col(formula).n_unique().over(bag).cast(pl.Float64), "shape")
    add("formula_isomers", form_len.log1p(), "shape")
    add("formula_share", form_len / bag_len, "shape")

    if schema.ppm_col is not None and schema.ppm_col in work.columns:
        ppm = pl.col(schema.ppm_col)
        add("ppm", ppm, "spectral")
        add("abs_ppm", ppm.abs(), "spectral")

    for c in schema.spectral_cols:
        x = pl.col(c)
        add(c, x, "spectral")
        if c not in cat_set:
            bmax = x.max().over(bag)
            fmax = x.max().over(bag, formula)
            add(f"{c}_gap", x - bmax, "spectral")
            add(f"{c}_pct", x.rank("average").over(bag) / bag_len, "spectral")
            add(f"{c}_fgap", x - fmax, "spectral")
            add(f"{c}_fmax_gap", fmax - bmax, "spectral")
            add(f"{c}_fmean", x.mean().over(bag, formula), "spectral")

    for c in schema.prior_cols:
        x = pl.col(c)
        add(c, x, "prior")
        if c not in cat_set:
            bmax = x.max().over(bag)
            fmax = x.max().over(bag, formula)
            add(f"{c}_gap", x - bmax, "prior")
            add(f"{c}_pct", x.rank("average").over(bag) / bag_len, "prior")
            add(f"{c}_fgap", x - fmax, "prior")
            add(f"{c}_fmax_gap", fmax - bmax, "prior")

    if schema.lit_col is not None and schema.lit_col in df.columns:
        lit = pl.col(schema.lit_col).cast(pl.Float64).fill_nan(None).fill_null(0.0).clip(lower_bound=0.0)
        add("formula_literature", lit.sum().over(bag, formula).log1p(), "prior")

    present_np = [c for c in schema.np_flag_cols if c in df.columns]
    if present_np:
        any_np = pl.any_horizontal([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) > 0.0 for c in present_np])
        add("formula_np", any_np.cast(pl.Float64).sum().over(bag, formula).log1p(), "prior")

    for c in schema.shape_cols:
        add(c, pl.col(c), "shape")

    names = list(exprs)
    feat_df = work.select(list(exprs.values()))
    return feat_df, names, group_map


def feature_groups(feature_names: Sequence[str], group_map: Mapping[str, str]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {g: [] for g in GROUPS}
    for i, name in enumerate(feature_names):
        if name not in group_map:
            raise ValueError(f"unmapped feature {name!r}")
        g = group_map[name]
        if g not in grouped:
            raise ValueError(f"invalid group {g!r} for feature {name!r}")
        grouped[g].append(i)
    return grouped


def interaction_constraints(
    feature_names: list[str],
    group_map: dict[str, str],
    shape_block: str = "both",
) -> list[list[int]]:
    if shape_block not in SHAPE_BLOCKS:
        raise ValueError(f"shape_block must be one of {SHAPE_BLOCKS}, not {shape_block!r}")
    grouped = feature_groups(feature_names, group_map)
    spectral, prior, shape = grouped["spectral"], grouped["prior"], grouped["shape"]
    if not spectral or not prior:
        raise ValueError("interaction_constraints requires non-empty spectral and prior feature blocks")
    spec_shape = shape if shape_block in ("both", "spectral") else []
    prior_shape = shape if shape_block == "both" else []
    return [sorted(spectral + spec_shape), sorted(prior + prior_shape)]


def clear_np_truth(df: pl.DataFrame, schema: FeatureSchema) -> pl.DataFrame:
    for req in (schema.bag_col, schema.truth_col):
        if req not in df.columns:
            raise ValueError(f"missing required column {req!r}")
    targets = [c for c in schema.np_clear_cols if c in df.columns]
    if not targets:
        return df.clone()
    is_truth = pl.col(schema.truth_col).cast(pl.Boolean).fill_null(False)
    if schema.key_col in df.columns:
        same_key = pl.col(schema.key_col).is_not_null() & is_truth.any().over(schema.bag_col, schema.key_col)
        mask = is_truth | same_key
    else:
        mask = is_truth
    cat_set = set(schema.categorical_cols)
    return df.with_columns(
        pl.when(mask).then(_zero_lit(df.schema[c], c in cat_set)).otherwise(pl.col(c)).alias(c)
        for c in targets
    )


def clear_all_priors(df: pl.DataFrame, schema: FeatureSchema) -> pl.DataFrame:
    cat_set = set(schema.categorical_cols)
    clear_cols = list(dict.fromkeys([
        *schema.prior_cols,
        *([schema.lit_col] if schema.lit_col is not None else []),
        *schema.np_flag_cols,
    ]))
    present = [c for c in clear_cols if c in df.columns]
    if not present:
        return df.clone()
    return df.with_columns(_zero_lit(df.schema[c], c in cat_set).alias(c) for c in present)


def _derangement(m: int, rng: np.random.Generator) -> np.ndarray:
    if m <= 1:
        return np.arange(m, dtype=np.int64)
    if m == 2:
        return np.array([1, 0], dtype=np.int64)
    base = np.arange(m, dtype=np.int64)
    for _ in range(32):
        p = rng.permutation(m)
        if not np.any(p == base):
            return p
    p = base.copy()
    for i in range(m - 1, 0, -1):
        j = int(rng.integers(0, i))
        p[i], p[j] = p[j], p[i]
    return p


def spectral_derangement(
    df: pl.DataFrame,
    schema: FeatureSchema,
    seed: int = 20261212,
) -> np.ndarray:
    if schema.bag_col not in df.columns:
        raise ValueError(f"missing required column {schema.bag_col!r}")
    if df.height == 0:
        return np.zeros(0, dtype=np.int64)
    bags = df[schema.bag_col].to_numpy()
    order = np.argsort(bags, kind="stable")
    sorted_bags = bags[order]
    starts = np.flatnonzero(np.r_[True, sorted_bags[1:] != sorted_bags[:-1]])
    ends = np.r_[starts[1:], len(bags)]
    rng = np.random.default_rng(seed)
    src = np.arange(df.height, dtype=np.int64)
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        m = e - s
        if m >= 2:
            idx = order[s:e]
            src[idx] = idx[_derangement(m, rng)]
    return src


def permute_spectral_raw(
    df: pl.DataFrame,
    schema: FeatureSchema,
    seed: int = 20261212,
    *,
    include_ppm: bool = False,
) -> pl.DataFrame:
    if schema.bag_col not in df.columns:
        raise ValueError(f"missing required column {schema.bag_col!r}")
    cols = [c for c in schema.spectral_cols if c in df.columns]
    if include_ppm and schema.ppm_col is not None and schema.ppm_col in df.columns and schema.ppm_col not in cols:
        cols.append(schema.ppm_col)
    if not cols or df.height == 0:
        return df.clone()
    src = spectral_derangement(df, schema, seed=seed)
    gather_idx = pl.Series(src)
    return df.with_columns(pl.col(c).gather(gather_idx).alias(c) for c in cols)


def predict_ladder(
    booster: lgb.Booster,
    x: np.ndarray,
    rounds_ladder: Sequence[int],
) -> dict[int, np.ndarray]:
    if not rounds_ladder:
        return {}
    ladder = sorted(int(r) for r in rounds_ladder)
    n_rows = len(x)
    if n_rows == 0:
        return {r: np.zeros(0, dtype=np.float64) for r in ladder}
    total_trees = booster.current_iteration()
    acc = np.zeros(n_rows, dtype=np.float64)
    prev = 0
    out: dict[int, np.ndarray] = {}
    for r in ladder:
        end = min(r, total_trees)
        if end > prev:
            acc = acc + np.asarray(booster.predict(x, start_iteration=prev, num_iteration=end - prev), dtype=np.float64)
            prev = end
        out[r] = acc.copy()
    return out


def _bag_blocks(sizes: np.ndarray, block_rows: int = BLOCK_ROWS) -> list[tuple[int, int]]:
    if len(sizes) == 0:
        return []
    blocks: list[tuple[int, int]] = []
    b0 = 0
    acc = 0
    for i, sz in enumerate(sizes.tolist()):
        if i > b0 and acc + sz > block_rows:
            blocks.append((b0, i))
            b0 = i
            acc = sz
        else:
            acc += sz
    blocks.append((b0, len(sizes)))
    return blocks


def _propagated_truth(df: pl.DataFrame, schema: FeatureSchema) -> np.ndarray:
    if df.height == 0:
        return np.zeros(0, dtype=bool)
    is_truth = pl.col(schema.truth_col).cast(pl.Boolean).fill_null(False)
    if schema.key_col in df.columns:
        is_truth = is_truth | (
            pl.col(schema.key_col).is_not_null() & is_truth.any().over(schema.bag_col, schema.key_col)
        )
    return df.select(is_truth.alias("_t"))["_t"].to_numpy()


def _clip_bag_weights(raw_w: np.ndarray, max_weight_ratio: float) -> np.ndarray:
    pos = raw_w > 0.0
    if not pos.any():
        return np.zeros(len(raw_w), dtype=np.float64)
    med = float(np.median(raw_w[pos]))
    return np.where(pos, np.clip(raw_w, med / max_weight_ratio, med * max_weight_ratio), 0.0)


def _listwise_nll(
    scores: np.ndarray,
    is_true: np.ndarray,
    starts: np.ndarray,
    bag_idx: np.ndarray,
    temp: float,
) -> float:
    z = scores / temp
    z_max = np.maximum.reduceat(z, starts)
    lse_all = z_max + np.log(np.add.reduceat(np.exp(z - z_max[bag_idx]), starts))
    pos_max = np.maximum.reduceat(np.where(is_true, z, -np.inf), starts)
    valid = np.isfinite(pos_max)
    if not valid.any():
        return 0.0
    return float(np.mean(lse_all[valid] - pos_max[valid]))


def _fit_temperature(
    scores: np.ndarray,
    is_true: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    keys: Sequence[str | None] | None = None,
) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    is_true = np.asarray(is_true, dtype=bool)
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    if len(scores) and not np.isfinite(scores).all():
        raise ValueError("non-finite scores in temperature calibration")
    if len(starts) == 0 or len(scores) == 0:
        return 1.0
    sizes = ends - starts
    if not (sizes > 0).all():
        non_empty = sizes > 0
        starts = starts[non_empty]
        ends = ends[non_empty]
        sizes = sizes[non_empty]
        if len(starts) == 0:
            return 1.0
    if int(sizes.sum()) != len(scores):
        raise ValueError(f"bag sizes sum {int(sizes.sum())} != scores length {len(scores)}")
    bag_idx = np.repeat(np.arange(len(starts), dtype=np.int64), sizes)
    if keys is not None:
        if len(keys) != len(scores):
            raise ValueError(f"keys length {len(keys)} != scores length {len(scores)}")
        k_list = list(keys)
        truth_keys = {
            (int(b), k)
            for b, k, t in zip(bag_idx.tolist(), k_list, is_true.tolist(), strict=True)
            if t and k is not None
        }
        prop_true = is_true | np.array(
            [k is not None and (int(b), k) in truth_keys for b, k in zip(bag_idx.tolist(), k_list, strict=True)],
            dtype=bool,
        )
        keep = key_representatives(starts, k_list, scores)
        d_bag_i = bag_idx[keep]
        scores = scores[keep]
        is_true = prop_true[keep]
        if len(scores) == 0:
            return 1.0
        starts = np.flatnonzero(np.r_[True, d_bag_i[1:] != d_bag_i[:-1]])
        ends = np.r_[starts[1:], len(scores)]
        sizes = ends - starts
        bag_idx = np.repeat(np.arange(len(starts), dtype=np.int64), sizes)
    has_pos = np.logical_or.reduceat(is_true, starts)
    eligible = has_pos & (sizes >= 2)
    if not eligible.any():
        return 1.0
    if not eligible.all():
        keep_rows = eligible[bag_idx]
        scores = scores[keep_rows]
        is_true = is_true[keep_rows]
        sub_sizes = sizes[eligible]
        starts = np.r_[0, np.cumsum(sub_sizes[:-1])]
        bag_idx = np.repeat(np.arange(len(sub_sizes), dtype=np.int64), sub_sizes)
    res = minimize_scalar(
        lambda log_t: _listwise_nll(scores, is_true, starts, bag_idx, float(np.exp(log_t))),
        bounds=(-6.0, 6.0),
        method="bounded",
    )
    return float(np.exp(res.x))


def _subsample_mask(
    df: pl.DataFrame,
    schema: FeatureSchema,
    cfg: LgbConfig,
    is_true: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    n = df.height
    if cfg.max_neg is None:
        return np.ones(n, dtype=bool)
    rng = np.random.default_rng(cfg.seed)
    keep = is_true.copy()
    hard_vals = (
        df[cfg.hard_by].cast(pl.Float64).fill_nan(None).fill_null(-np.inf).to_numpy()
        if cfg.hard_neg > 0 and cfg.hard_by is not None
        else None
    )
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        neg_local = np.flatnonzero(~is_true[s:e])
        m = len(neg_local)
        if m == 0:
            continue
        if m <= cfg.max_neg:
            keep[s + neg_local] = True
            continue
        if hard_vals is not None:
            k_hard = min(cfg.hard_neg, cfg.max_neg)
            hv = hard_vals[s + neg_local]
            part = np.argpartition(hv, m - k_hard)
            keep[s + neg_local[part[m - k_hard:]]] = True
            n_rand = max(0, cfg.max_neg - k_hard)
            if n_rand > 0:
                rem = part[:m - k_hard]
                rand_sel = rem[rng.choice(len(rem), size=n_rand, replace=False)]
                keep[s + neg_local[rand_sel]] = True
        else:
            chosen = neg_local[rng.choice(m, size=cfg.max_neg, replace=False)]
            keep[s + chosen] = True
    return keep


def _lgb_params(
    cfg: LgbConfig,
    feature_names: list[str],
    group_map: dict[str, str],
) -> dict[str, object]:
    params: dict[str, object] = {
        "objective": "lambdarank",
        "metric": "map",
        "eval_at": [cfg.truncation],
        "lambdarank_truncation_level": cfg.truncation,
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "min_data_in_leaf": cfg.min_data_in_leaf,
        "feature_fraction": cfg.feature_fraction,
        "bagging_fraction": cfg.bagging_fraction,
        "bagging_freq": cfg.bagging_freq,
        "lambda_l2": cfg.lambda_l2,
        "verbosity": -1,
        "num_threads": cfg.num_threads,
        "deterministic": True,
        "force_col_wise": True,
        "seed": cfg.seed,
    }
    if cfg.recipe == "factorized":
        params["interaction_constraints"] = interaction_constraints(feature_names, group_map, cfg.shape_block)
    return params


def _extract_feature_blocks(
    df: pl.DataFrame,
    schema: FeatureSchema,
    starts: np.ndarray,
    ends: np.ndarray,
    bag_mask: np.ndarray,
    keep_rows: np.ndarray,
    aug_bag_mask: np.ndarray,
    n_features: int,
    enums: Mapping[str, pl.Enum],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    active_bags = np.flatnonzero(bag_mask)
    orig_indices: list[np.ndarray] = []
    aug_indices: list[np.ndarray] = []
    for bi in active_bags.tolist():
        s, e = int(starts[bi]), int(ends[bi])
        local_keep = np.flatnonzero(keep_rows[s:e]) + s
        if len(local_keep):
            orig_indices.append(local_keep)
            if aug_bag_mask[bi]:
                aug_indices.append(local_keep)
    orig_rows = np.concatenate(orig_indices) if orig_indices else np.zeros(0, dtype=np.int64)
    aug_rows = np.concatenate(aug_indices) if aug_indices else np.zeros(0, dtype=np.int64)
    x_orig = np.empty((len(orig_rows), n_features), dtype=np.float32)
    x_aug = np.empty((len(aug_rows), n_features), dtype=np.float32)

    if len(active_bags) == 0:
        return orig_rows, x_orig, aug_rows, x_aug

    o_pos = 0
    a_pos = 0
    act_sizes = ends[active_bags] - starts[active_bags]
    for b0, b1 in _bag_blocks(act_sizes):
        part_bags = active_bags[b0:b1]
        if len(part_bags) == 1 or np.all(starts[part_bags[1:]] == ends[part_bags[:-1]]):
            r0, r1 = int(starts[part_bags[0]]), int(ends[part_bags[-1]])
            block = df.slice(r0, r1 - r0)
            block_keep = keep_rows[r0:r1]
            block_aug_flag = np.repeat(aug_bag_mask[part_bags], ends[part_bags] - starts[part_bags])
        else:
            row_idx = np.concatenate([np.arange(int(starts[bi]), int(ends[bi]), dtype=np.int64) for bi in part_bags.tolist()])
            block = df.gather(pl.Series(row_idx))
            block_keep = keep_rows[row_idx]
            block_aug_flag = np.repeat(aug_bag_mask[part_bags], ends[part_bags] - starts[part_bags])

        m = build_features(block, schema, cat_enums=enums)[0].select(pl.all().cast(pl.Float32)).to_numpy()
        xk = m[block_keep]
        x_orig[o_pos:o_pos + len(xk)] = xk
        o_pos += len(xk)

        if block_aug_flag.any():
            aug_block = block.filter(pl.Series(block_aug_flag))
            aug_keep = block_keep[block_aug_flag]
            ma = build_features(clear_np_truth(aug_block, schema), schema, cat_enums=enums)[0].select(pl.all().cast(pl.Float32)).to_numpy()
            xa = ma[aug_keep]
            x_aug[a_pos:a_pos + len(xa)] = xa
            a_pos += len(xa)

    assert o_pos == len(orig_rows) and a_pos == len(aug_rows)
    return orig_rows, x_orig, aug_rows, x_aug


def _predict_full_bags(
    booster: lgb.Booster,
    df: pl.DataFrame,
    schema: FeatureSchema,
    starts: np.ndarray,
    ends: np.ndarray,
    enums: Mapping[str, pl.Enum],
    rounds_ladder: Sequence[int] | None = None,
) -> np.ndarray | dict[int, np.ndarray]:
    n = df.height
    sizes = ends - starts
    if rounds_ladder is not None:
        ladder = sorted(int(r) for r in rounds_ladder)
        out_map = {r: np.empty(n, dtype=np.float64) for r in ladder}
        for b0, b1 in _bag_blocks(sizes):
            r0, r1 = int(starts[b0]), int(ends[b1 - 1])
            xb = build_features(df.slice(r0, r1 - r0), schema, cat_enums=enums)[0].select(pl.all().cast(pl.Float32)).to_numpy()
            preds = predict_ladder(booster, xb, ladder)
            for r in ladder:
                out_map[r][r0:r1] = preds[r]
        return out_map

    out = np.empty(n, dtype=np.float64)
    for b0, b1 in _bag_blocks(sizes):
        r0, r1 = int(starts[b0]), int(ends[b1 - 1])
        xb = build_features(df.slice(r0, r1 - r0), schema, cat_enums=enums)[0].select(pl.all().cast(pl.Float32)).to_numpy()
        out[r0:r1] = np.asarray(booster.predict(xb), dtype=np.float64)
    return out


def _build_train_dataset(
    x_orig: np.ndarray,
    orig_rows: np.ndarray,
    x_aug: np.ndarray,
    aug_rows: np.ndarray,
    labels: np.ndarray,
    bag_idx: np.ndarray,
    raw_bag_weights: np.ndarray,
    copied_bag: np.ndarray,
    cfg: LgbConfig,
    feature_names: list[str],
    cat_features: list[str],
    params: dict[str, object],
) -> lgb.Dataset:
    orig_b = bag_idx[orig_rows]
    aug_b = bag_idx[aug_rows]
    active_orig_bags, orig_counts = np.unique(orig_b, return_counts=True)
    if len(active_orig_bags) == 0:
        raise ValueError("no active training bags")
    raw_w = raw_bag_weights[active_orig_bags]
    clipped = _clip_bag_weights(raw_w, cfg.max_weight_ratio)
    if not (clipped > 0.0).any():
        raise ValueError("non-positive median bag weight")
    w_by_bag = np.zeros(len(raw_bag_weights), dtype=np.float64)
    w_by_bag[active_orig_bags] = clipped

    orig_is_copied = copied_bag[active_orig_bags]
    orig_group_w = np.where(orig_is_copied, w_by_bag[active_orig_bags] * (1.0 - cfg.non_np_share), w_by_bag[active_orig_bags])

    if len(aug_rows) > 0:
        active_aug_bags, aug_counts = np.unique(aug_b, return_counts=True)
        aug_group_w = w_by_bag[active_aug_bags] * cfg.non_np_share
        all_group_w = np.concatenate([orig_group_w, aug_group_w])
        all_counts = np.concatenate([orig_counts, aug_counts])
        x_all = np.concatenate([x_orig, x_aug], axis=0)
        y_all = np.concatenate([labels[orig_rows], labels[aug_rows]], axis=0)
    else:
        all_group_w = orig_group_w
        all_counts = orig_counts
        x_all = x_orig
        y_all = labels[orig_rows]

    mean_w = float(all_group_w.mean())
    if mean_w <= 0.0:
        raise ValueError("non-positive mean query group weight")
    norm_group_w = all_group_w / mean_w
    row_weight = np.repeat(norm_group_w, all_counts)
    return lgb.Dataset(
        x_all,
        label=y_all,
        group=all_counts,
        weight=row_weight,
        feature_name=feature_names,
        categorical_feature=cat_features,
        params=params,
    ).construct()


def _gather_bag_slice(
    df: pl.DataFrame,
    starts: np.ndarray,
    ends: np.ndarray,
    bag_indices: np.ndarray,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    if len(bag_indices) == 0:
        return df.head(0), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    sizes = ends[bag_indices] - starts[bag_indices]
    row_idx = np.concatenate([np.arange(int(starts[bi]), int(ends[bi]), dtype=np.int64) for bi in bag_indices.tolist()])
    sub_df = df.gather(pl.Series(row_idx))
    sub_starts = np.r_[0, np.cumsum(sizes[:-1])].astype(np.int64)
    sub_ends = np.cumsum(sizes).astype(np.int64)
    return sub_df, row_idx, sub_starts, sub_ends


def fit_crossfit_lgb(
    cands: pl.DataFrame,
    folds_df: pl.DataFrame,
    schema: FeatureSchema,
    config: LgbConfig | None = None,
    *,
    bag_to_mol: Mapping[int, int] | None = None,
    bag_weights: Mapping[int, float] | None = None,
    eval_folds: tuple[int, ...] | None = None,
    upstream_trained: Mapping[int, np.ndarray] | None = None,
    inner_val_fold: Mapping[int, int] | None = None,
) -> LgbCrossfitResult:
    cfg = LgbConfig() if config is None else config
    for col in ("mol_id", "fold", "buffer"):
        if col not in folds_df.columns:
            raise ValueError(f"folds_df missing required column {col!r}")
    for col in (schema.bag_col, schema.formula_col, schema.truth_col):
        if col not in cands.columns:
            raise ValueError(f"cands missing required column {col!r}")
    if cfg.hard_neg > 0 and cfg.hard_by not in cands.columns:
        raise ValueError(f"hard_by column {cfg.hard_by!r} not in cands")

    folds_sorted = folds_df.sort("mol_id")
    mol_ids = folds_sorted["mol_id"].to_numpy()
    if not np.array_equal(mol_ids, np.arange(len(mol_ids))):
        raise ValueError("folds_df mol_id must be contiguous 0..N-1")
    fold_arr = folds_sorted["fold"].to_numpy().astype(np.int64)
    buf_arr = folds_sorted["buffer"].to_numpy().astype(np.uint8)
    all_folds = tuple(sorted(int(f) for f in np.unique(fold_arr)))
    if len(all_folds) < 3:
        raise ValueError("nested crossfit requires at least 3 folds")
    target_folds = all_folds if eval_folds is None else tuple(int(f) for f in eval_folds)
    if not target_folds or not set(target_folds) <= set(all_folds):
        raise ValueError(f"eval_folds {target_folds} must be a non-empty subset of {all_folds}")

    n_rows = cands.height
    if not cands[schema.bag_col].is_sorted():
        work = cands.with_row_index("_orig_row").sort(schema.bag_col, maintain_order=True)
        orig_row = work["_orig_row"].to_numpy()
        work = work.drop("_orig_row")
    else:
        orig_row = np.arange(n_rows, dtype=np.int64)
        work = cands

    bags = work[schema.bag_col].to_numpy()
    starts = np.flatnonzero(np.r_[True, bags[1:] != bags[:-1]]) if n_rows else np.zeros(0, dtype=np.int64)
    ends = np.r_[starts[1:], n_rows] if n_rows else np.zeros(0, dtype=np.int64)
    ubags = bags[starts]
    n_bags = len(ubags)
    bag_idx = np.repeat(np.arange(n_bags, dtype=np.int64), ends - starts) if n_rows else np.zeros(0, dtype=np.int64)

    if bag_to_mol is not None:
        missing_bags = [int(b) for b in ubags.tolist() if int(b) not in bag_to_mol]
        if missing_bags:
            raise ValueError(f"bag_to_mol missing {len(missing_bags)} bags")
        bag_mol = np.array([int(bag_to_mol[int(b)]) for b in ubags.tolist()], dtype=np.int64)
    elif "mol_id" in work.columns:
        row_mol = work["mol_id"].to_numpy().astype(np.int64)
        bag_mol = row_mol[starts]
        if n_rows and not np.array_equal(row_mol, bag_mol[bag_idx]):
            raise ValueError("mol_id must be constant within each bag")
    else:
        raise ValueError("provide bag_to_mol or a mol_id column in cands")

    if n_bags and (bag_mol.min() < 0 or bag_mol.max() >= len(mol_ids)):
        raise ValueError("bag mol_id out of range for folds_df")
    bag_fold = fold_arr[bag_mol] if n_bags else np.zeros(0, dtype=np.int64)

    is_true = _propagated_truth(work, schema)
    labels = is_true.astype(np.int32)
    has_pos = np.logical_or.reduceat(is_true, starts) if n_rows else np.zeros(0, dtype=bool)

    if bag_weights is None:
        raw_bag_weights = np.ones(n_bags, dtype=np.float64)
    else:
        raw_bag_weights = np.array([float(bag_weights.get(int(b), 0.0)) for b in ubags.tolist()], dtype=np.float64)
        if n_bags and (not np.isfinite(raw_bag_weights).all() or (raw_bag_weights < 0.0).any()):
            raise ValueError("bag_weights must be finite and non-negative")

    present_np = [c for c in schema.np_flag_cols if c in work.columns]
    if present_np and cfg.non_np_share > 0.0 and schema.np_clear_cols and n_rows:
        row_np = work.select(
            pl.any_horizontal([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) > 0.0 for c in present_np])
        ).to_series().to_numpy()
        np_truth_bag = np.logical_or.reduceat(is_true & row_np, starts)
    else:
        np_truth_bag = np.zeros(n_bags, dtype=bool)

    _, feature_names, group_map = build_features(work.head(0), schema)
    n_features = len(feature_names)
    cat_features = [c for c in schema.categorical_cols if c in feature_names]
    text_cats = [c for c in schema.categorical_cols if work.schema[c] in (pl.String, pl.Categorical)]
    enum_cats = {
        c: list(work.schema[c].categories)
        for c in schema.categorical_cols
        if isinstance(work.schema[c], pl.Enum)
    }
    params = _lgb_params(cfg, feature_names, group_map)

    keep_rows = _subsample_mask(work, schema, cfg, is_true, starts, ends)
    eligible_train = has_pos & (raw_bag_weights > 0.0)

    oof_scores = np.full(n_rows, np.nan, dtype=np.float64)
    zp_scores = np.full(n_rows, np.nan, dtype=np.float64)
    swap_scores = np.full(n_rows, np.nan, dtype=np.float64)
    swap_ppm_scores = np.full(n_rows, np.nan, dtype=np.float64)
    fold_rounds: dict[int, int] = {}
    fold_temps: dict[int, float] = {}
    fold_cat_categories: dict[int, dict[str, list[str]]] = {}
    boosters: dict[int, lgb.Booster] = {}
    inner_history: dict[int, dict[int, float]] = {}
    component_trained: dict[int, np.ndarray] = {}

    cached_orig: np.ndarray | None = None
    cached_aug: np.ndarray | None = None
    cached_orig_rows: np.ndarray | None = None
    cached_aug_rows: np.ndarray | None = None

    if not text_cats:
        needed_train = np.zeros(n_bags, dtype=bool)
        for k in target_folds:
            fit_k = folds.fit_mask(fold_arr, buf_arr, (k,))
            needed_train |= eligible_train & fit_k[bag_mol]
        cached_orig_rows, cached_orig, cached_aug_rows, cached_aug = _extract_feature_blocks(
            work, schema, starts, ends, needed_train, keep_rows, np_truth_bag & needed_train, n_features, {},
        )

    max_rounds = max(cfg.rounds_ladder)

    def _fit_subset_enums(bag_mask: np.ndarray) -> tuple[dict[str, pl.Enum], dict[str, list[str]]]:
        if not text_cats:
            return {}, {c: list(cats) for c, cats in enum_cats.items()}
        sub_df = work.select(text_cats).filter(pl.Series(bag_mask[bag_idx]))
        enums: dict[str, pl.Enum] = {}
        cats_map: dict[str, list[str]] = {c: list(cats) for c, cats in enum_cats.items()}
        for c in text_cats:
            cats = sorted(sub_df[c].cast(pl.String).drop_nulls().unique().to_list())
            enums[c] = pl.Enum(cats)
            cats_map[c] = cats
        return enums, cats_map

    def _subset_matrices(
        bag_mask: np.ndarray,
        enums: Mapping[str, pl.Enum],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if cached_orig is not None and cached_aug is not None and cached_orig_rows is not None and cached_aug_rows is not None:
            o_sel = bag_mask[bag_idx[cached_orig_rows]]
            a_sel = (bag_mask & np_truth_bag)[bag_idx[cached_aug_rows]]
            return cached_orig_rows[o_sel], cached_orig[o_sel], cached_aug_rows[a_sel], cached_aug[a_sel]
        return _extract_feature_blocks(
            work, schema, starts, ends, bag_mask, keep_rows, np_truth_bag & bag_mask, n_features, enums,
        )

    for k in target_folds:
        if inner_val_fold is not None and k in inner_val_fold:
            j = int(inner_val_fold[k])
        else:
            j = all_folds[(all_folds.index(k) + 1) % len(all_folds)]
        if j == k or j not in all_folds:
            raise ValueError(f"invalid inner_val_fold {j} for outer fold {k}")

        outer_fit_mol = folds.fit_mask(fold_arr, buf_arr, (k,))
        inner_train_mol = folds.fit_mask(fold_arr, buf_arr, (k, j))
        inner_val_mol = folds.label_mask(fold_arr, buf_arr, k, j)

        inner_train_bags = eligible_train & inner_train_mol[bag_mol]
        if not inner_train_bags.any():
            raise ValueError(f"fold {k}: no active inner_train bags")
        inner_val_bag_idx = np.flatnonzero(inner_val_mol[bag_mol])
        if len(inner_val_bag_idx) == 0:
            raise ValueError(f"fold {k}: empty inner validation split for inner_val_fold={j}")

        inner_enums, _ = _fit_subset_enums(inner_train_bags)
        in_o_rows, in_x_o, in_a_rows, in_x_a = _subset_matrices(inner_train_bags, inner_enums)
        inner_ds = _build_train_dataset(
            in_x_o, in_o_rows, in_x_a, in_a_rows, labels, bag_idx, raw_bag_weights, np_truth_bag,
            cfg, feature_names, cat_features, params,
        )
        del in_x_o, in_x_a
        inner_booster = lgb.train(params, inner_ds, num_boost_round=max_rounds)
        del inner_ds

        val_df, val_rows, val_starts, val_ends = _gather_bag_slice(work, starts, ends, inner_val_bag_idx)
        val_preds = _predict_full_bags(
            inner_booster, val_df, schema, val_starts, val_ends, inner_enums, rounds_ladder=cfg.rounds_ladder,
        )
        del inner_booster
        assert isinstance(val_preds, dict)
        val_true = is_true[val_rows]
        val_keys = val_df[schema.key_col].to_list() if schema.key_col in val_df.columns else None
        if bag_weights is None:
            val_w = np.ones(len(inner_val_bag_idx), dtype=np.float64)
        else:
            val_w = _clip_bag_weights(raw_bag_weights[inner_val_bag_idx], cfg.max_weight_ratio)
            if float(val_w.sum()) <= 0.0:
                raise ValueError(f"fold {k}: no positive bag_weights in inner validation split")
        val_w_sum = float(val_w.sum())

        hist: dict[int, float] = {}
        for r in cfg.rounds_ladder:
            rr = grouped_rr(val_starts, val_true, val_preds[r], keys=val_keys)
            hist[r] = float(np.dot(np.nan_to_num(rr, nan=0.0), val_w) / val_w_sum) if len(rr) else 0.0
        best_r = max(cfg.rounds_ladder, key=lambda r: hist[r])
        temp = _fit_temperature(val_preds[best_r], val_true, val_starts, val_ends, keys=val_keys)

        inner_history[k] = hist
        fold_rounds[k] = best_r
        fold_temps[k] = temp

        outer_train_bags = eligible_train & outer_fit_mol[bag_mol]
        if not outer_train_bags.any():
            raise ValueError(f"fold {k}: no active outer training bags")
        outer_enums, outer_cats = _fit_subset_enums(outer_train_bags)
        fold_cat_categories[k] = outer_cats
        out_o_rows, out_x_o, out_a_rows, out_x_a = _subset_matrices(outer_train_bags, outer_enums)
        outer_ds = _build_train_dataset(
            out_x_o, out_o_rows, out_x_a, out_a_rows, labels, bag_idx, raw_bag_weights, np_truth_bag,
            cfg, feature_names, cat_features, params,
        )
        del out_x_o, out_x_a
        outer_booster = lgb.train(params, outer_ds, num_boost_round=best_r)
        del outer_ds
        gc.collect()
        boosters[k] = outer_booster

        trained_k = outer_fit_mol.copy()
        if upstream_trained is not None and k in upstream_trained:
            up = np.asarray(upstream_trained[k], dtype=bool)
            if up.shape != trained_k.shape:
                raise ValueError(f"upstream_trained[{k}] shape {up.shape} != {trained_k.shape}")
            trained_k = trained_k | up
        component_trained[k] = trained_k

        eval_bag_idx = np.flatnonzero(bag_fold == k)
        if len(eval_bag_idx) == 0:
            continue
        eval_df, eval_rows, eval_starts, eval_ends = _gather_bag_slice(work, starts, ends, eval_bag_idx)
        dst = orig_row[eval_rows]

        p_oof = _predict_full_bags(outer_booster, eval_df, schema, eval_starts, eval_ends, outer_enums)
        assert isinstance(p_oof, np.ndarray)
        oof_scores[dst] = p_oof

        zp_df = clear_all_priors(eval_df, schema)
        p_zp = _predict_full_bags(outer_booster, zp_df, schema, eval_starts, eval_ends, outer_enums)
        assert isinstance(p_zp, np.ndarray)
        zp_scores[dst] = p_zp

        swap_df = permute_spectral_raw(zp_df, schema, seed=cfg.seed + k, include_ppm=False)
        p_swap = _predict_full_bags(outer_booster, swap_df, schema, eval_starts, eval_ends, outer_enums)
        assert isinstance(p_swap, np.ndarray)
        swap_scores[dst] = p_swap

        swap_ppm_df = permute_spectral_raw(zp_df, schema, seed=cfg.seed + k, include_ppm=True)
        p_swap_ppm = _predict_full_bags(outer_booster, swap_ppm_df, schema, eval_starts, eval_ends, outer_enums)
        assert isinstance(p_swap_ppm, np.ndarray)
        swap_ppm_scores[dst] = p_swap_ppm

    return LgbCrossfitResult(
        recipe=cfg.recipe,
        feature_names=feature_names,
        group_map=group_map,
        fold_rounds=fold_rounds,
        fold_temps=fold_temps,
        oof_scores=oof_scores,
        zp_scores=zp_scores,
        swap_scores=swap_scores,
        swap_ppm_scores=swap_ppm_scores,
        boosters=boosters,
        inner_history=inner_history,
        component_trained=component_trained,
        fold_cat_categories=fold_cat_categories,
    )
