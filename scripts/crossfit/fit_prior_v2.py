from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.core.cache import write_durable
from casmi.pipeline.crossfit import OUT, ROOT, catalogue, folds, roster

FAME_FEATURES = (
    "log1p_pc_n_cids",
    "log1p_pc_literature",
    "log1p_pc_patents",
    "log1p_pc_synonyms",
)
BIO_NONNEG_FEATURES = (
    "in_coconut",
    "in_lotus",
    "in_chebi",
    "in_hmdb",
    "in_lipidmaps",
    "in_npatlas",
    "log1p_coconut_organisms",
    "log1p_coconut_collections",
    "log1p_lotus_organisms",
    "np_likeness",
    "has_np_likeness",
)
MODES = ("capped", "nofame")
DEFAULT_MAX_FAME_W = 0.12
DEFAULT_MAX_ATOMS_W = 0.25
DEFAULT_NP_WEIGHT = 3.0
DEFAULT_N_BAGS = 12000
DEFAULT_NEGATIVES = 255
DEFAULT_DECAY = 1e-3
DEFAULT_SEED = 20261212
DEFAULT_ALPHA = 0.75
DEFAULT_W_LIB = 12.0
DEFAULT_LIB_FLOOR = 0.50
DEFAULT_LIB_ABSENT_THR = 0.75


def feature_bounds(
    prior_names: Sequence[str],
    mode: str = "capped",
    max_fame_w: float = DEFAULT_MAX_FAME_W,
    max_atoms_w: float = DEFAULT_MAX_ATOMS_W,
    drop_duplicate_has_npl: bool = False,
) -> list[tuple[float | None, float | None]]:
    if mode not in MODES:
        raise ValueError(f"unsupported mode {mode!r}, expected one of {MODES}")
    if not math.isfinite(max_fame_w) or max_fame_w < 0.0:
        raise ValueError(f"max_fame_w must be finite and >= 0, got {max_fame_w}")
    if not math.isfinite(max_atoms_w) or max_atoms_w < 0.0:
        raise ValueError(f"max_atoms_w must be finite and >= 0, got {max_atoms_w}")
    fame_set = set(FAME_FEATURES)
    bio_set = set(BIO_NONNEG_FEATURES)
    bounds: list[tuple[float | None, float | None]] = []
    for name in prior_names:
        if name == "has_np_likeness" and drop_duplicate_has_npl:
            bounds.append((0.0, 0.0))
        elif name in bio_set:
            bounds.append((0.0, None))
        elif name in fame_set:
            bounds.append((0.0, 0.0) if mode == "nofame" else (0.0, float(max_fame_w)))
        elif name == "in_pubchem":
            bounds.append((-0.1, 0.2) if mode == "nofame" else (-0.1, 0.15))
        elif name == "atoms":
            bounds.append((-float(max_atoms_w), float(max_atoms_w)))
        else:
            bounds.append((None, None))
    return bounds


def resolve_truth_rows(table: pl.DataFrame, cat: catalogue.Catalogue) -> np.ndarray:
    old_tr = table["truth_row"].to_numpy().astype(np.int64, copy=False)
    is_store = (old_tr >= 0) & (old_tr < cat.n)
    out = np.where(is_store, old_tr, -1)
    need_ext = np.flatnonzero(~is_store)
    if len(need_ext) and cat.x > 0:
        keys = table["key"].to_list()
        ext_idx = cat.ext_row_of([keys[i] for i in need_ext.tolist()])
        hit = ext_idx >= 0
        out[need_ext[hit]] = cat.n + ext_idx[hit]
    return out


def _fit_mask_for_table(table: pl.DataFrame, fold_tbl: pl.DataFrame, held: int) -> np.ndarray:
    if held < -1:
        raise ValueError(f"held must be >= -1, got {held}")
    f_sorted = fold_tbl.sort("mol_id")
    f_mids = f_sorted["mol_id"].to_numpy()
    f_fold = f_sorted["fold"].to_numpy()
    f_buf = f_sorted["buffer"].to_numpy()
    mol_ok = np.ones(len(f_mids), dtype=bool) if held == -1 else folds.fit_mask(f_fold, f_buf, (held,))
    t_mids = table["mol_id"].to_numpy()
    if len(f_mids) and np.array_equal(f_mids, np.arange(len(f_mids), dtype=f_mids.dtype)):
        return mol_ok[t_mids]
    pos = np.searchsorted(f_mids, t_mids)
    valid = (pos < len(f_mids)) & (f_mids[np.minimum(pos, max(len(f_mids) - 1, 0))] == t_mids)
    out = np.zeros(len(t_mids), dtype=bool)
    out[valid] = mol_ok[pos[valid]]
    return out


def select_bio_fit_table(
    table: pl.DataFrame,
    fold_tbl: pl.DataFrame,
    cat: catalogue.Catalogue,
    held: int,
    ppm: float = roster.WINDOW_PPM,
) -> pl.DataFrame:
    truth_v2 = resolve_truth_rows(table, cat)
    split_ok = _fit_mask_for_table(table, fold_tbl, held)
    cond = (
        pl.Series("_split_ok", split_ok)
        & (pl.col("source") != "enveda-180")
        & ~pl.col("synth").fill_null(False)
        & (pl.Series("_truth_v2", truth_v2) >= 0)
    )
    if "mass_ok" in table.columns:
        cond = cond & pl.col("mass_ok").fill_null(False)
    if "store_dropped" in table.columns:
        cond = cond & ~pl.col("store_dropped").fill_null(False)
    t_bio = (
        table.with_columns(pl.Series("truth_row_v2", truth_v2))
        .filter(cond)
        .sort("mol_id", "bag")
        .unique("mol_id", keep="first")
    )
    if held >= 0 and t_bio.height:
        if "fold" in t_bio.columns and t_bio.filter(pl.col("fold") == held).height:
            raise AssertionError(f"leaked held fold {held} into prior fit table")
        if "buffer" in t_bio.columns and ((t_bio["buffer"].to_numpy().astype(np.int64) >> held) & 1).any():
            raise AssertionError(f"leaked buffer fold {held} into prior fit table")
    if not t_bio.height:
        return t_bio
    qmass = t_bio["query_mass"].to_numpy().astype(np.float64, copy=False)
    tr = t_bio["truth_row_v2"].to_numpy().astype(np.int64, copy=False)
    s_lo, s_hi, e_lo, e_hi = cat.window(qmass, ppm)
    in_s = (tr < cat.n) & (tr >= s_lo) & (tr < s_hi)
    in_e = (tr >= cat.n) & ((tr - cat.n) >= e_lo) & ((tr - cat.n) < e_hi)
    valid = np.zeros(len(tr), dtype=bool)
    if in_s.any():
        st_rows = tr[in_s]
        valid[in_s] = np.asarray(cat.ident[st_rows]) == st_rows
    if in_e.any():
        ex_rows = tr[in_e] - cat.n
        valid[in_e] = np.asarray(cat.ext_ok[ex_rows], dtype=bool)
    return t_bio.filter(pl.Series(valid)).sort("query_mass", "mol_id")


def _sample_window_negatives(
    cat: catalogue.Catalogue,
    slo: int,
    shi: int,
    elo: int,
    ehi: int,
    truth_row: int,
    negatives: int,
    rng: np.random.Generator,
) -> np.ndarray:
    ns = shi - slo
    ne = ehi - elo
    ntot = ns + ne
    if ntot <= 1:
        return np.zeros(0, dtype=np.int64)
    n_store = cat.n
    if ntot > negatives * 3:
        got: set[int] = set()
        for _ in range(8):
            draw = np.unique(rng.integers(0, ntot, size=(negatives - len(got)) * 2 + 16))
            sm = draw < ns
            if sm.any():
                sr = slo + draw[sm]
                ok_s = (np.asarray(cat.ident[sr]) == sr) & (sr != truth_row)
                for r in sr[ok_s].tolist():
                    got.add(r)
            if (~sm).any():
                el = draw[~sm] - ns
                er = n_store + elo + el
                ok_e = np.asarray(cat.ext_ok[elo + el], dtype=bool) & (er != truth_row)
                for r in er[ok_e].tolist():
                    got.add(r)
            if len(got) >= negatives:
                arr = np.fromiter(got, dtype=np.int64, count=len(got))
                if len(arr) > negatives:
                    return np.sort(rng.choice(arr, negatives, replace=False))
                return np.sort(arr)
    parts: list[np.ndarray] = []
    if ns > 0:
        st_rows = np.arange(slo, shi, dtype=np.int64)
        st_rows = st_rows[np.asarray(cat.ident[slo:shi]) == st_rows]
        if len(st_rows):
            parts.append(st_rows)
    if ne > 0:
        ex_rows = n_store + np.arange(elo, ehi, dtype=np.int64)[np.asarray(cat.ext_ok[elo:ehi], dtype=bool)]
        if len(ex_rows):
            parts.append(ex_rows)
    if not parts:
        return np.zeros(0, dtype=np.int64)
    cand = np.concatenate(parts) if len(parts) > 1 else parts[0]
    cand = cand[cand != truth_row]
    if not len(cand):
        return np.zeros(0, dtype=np.int64)
    if len(cand) > negatives:
        return np.sort(rng.choice(cand, negatives, replace=False))
    return cand


def sample_candidate_windows(
    fit_tbl: pl.DataFrame,
    cat: catalogue.Catalogue,
    n_bags: int = DEFAULT_N_BAGS,
    negatives: int = DEFAULT_NEGATIVES,
    np_weight: float = DEFAULT_NP_WEIGHT,
    ppm: float = roster.WINDOW_PPM,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not fit_tbl.height:
        raise ValueError("fit_tbl is empty after filtering")
    if negatives < 1:
        raise ValueError(f"negatives must be >= 1, got {negatives}")
    if np_weight <= 0.0:
        raise ValueError(f"np_weight must be > 0, got {np_weight}")
    rng = np.random.default_rng(seed)
    n_avail = fit_tbl.height
    sel = np.sort(rng.choice(n_avail, n_bags, replace=False)) if n_avail > n_bags else np.arange(n_avail)
    qmass = fit_tbl["query_mass"].to_numpy().astype(np.float64, copy=False)[sel]
    tr_all = fit_tbl["truth_row_v2"].to_numpy().astype(np.int64, copy=False)[sel]
    is_np = fit_tbl["np"].fill_null(False).to_numpy().astype(bool, copy=False)[sel]
    s_lo, s_hi, e_lo, e_hi = cat.window(qmass, ppm)
    dim = int(cat.prior.shape[1])
    x_list: list[np.ndarray] = []
    m_list: list[np.ndarray] = []
    w_list: list[float] = []
    np_kept: list[bool] = []
    ext_kept: list[bool] = []
    for i in range(len(sel)):
        tr = int(tr_all[i])
        pick = _sample_window_negatives(
            cat,
            int(s_lo[i]),
            int(s_hi[i]),
            int(e_lo[i]),
            int(e_hi[i]),
            tr,
            negatives,
            rng,
        )
        if not len(pick):
            continue
        rows = np.concatenate([[tr], pick])
        row = np.zeros((negatives + 1, dim), dtype=np.float32)
        row[: len(rows)] = np.asarray(cat.prior[rows], dtype=np.float32)
        x_list.append(row)
        m_list.append(np.arange(negatives + 1) < len(rows))
        w_list.append(float(np_weight) if is_np[i] else 1.0)
        np_kept.append(bool(is_np[i]))
        ext_kept.append(bool(tr >= cat.n))
    if not x_list:
        raise ValueError("no candidate windows with valid negatives found")
    x = np.stack(x_list)
    mask = np.stack(m_list)
    sw = np.asarray(w_list, dtype=np.float64)
    sw = sw / sw.mean()
    return x, mask, sw, np.asarray(np_kept, dtype=bool), np.asarray(ext_kept, dtype=bool)


def solve_constrained_prior(
    x: np.ndarray,
    mask: np.ndarray,
    sample_weights: np.ndarray,
    prior_names: Sequence[str],
    mode: str = "capped",
    max_fame_w: float = DEFAULT_MAX_FAME_W,
    decay: float = DEFAULT_DECAY,
    maxiter: int = 500,
    max_atoms_w: float = DEFAULT_MAX_ATOMS_W,
    drop_duplicate_has_npl: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict]:
    if not math.isfinite(decay) or decay < 0.0:
        raise ValueError(f"decay must be finite and >= 0, got {decay}")
    x64 = np.asarray(x, dtype=np.float64)
    m_bool = np.asarray(mask, dtype=bool)
    sw = np.asarray(sample_weights, dtype=np.float64)
    sw = sw / sw.mean()
    n_bags, k_cand, dim = x64.shape
    if len(prior_names) != dim:
        raise ValueError(f"prior_names length {len(prior_names)} != feature dim {dim}")
    flat = x64[m_bool]
    mean = flat.mean(axis=0)
    spread = np.maximum(flat.std(axis=0), 1e-6)
    z = (x64 - mean) / spread
    z[~m_bool] = 0.0
    z_2d = np.ascontiguousarray(z.reshape(n_bags * k_cand, dim))
    bounds = feature_bounds(
        prior_names,
        mode=mode,
        max_fame_w=max_fame_w,
        max_atoms_w=max_atoms_w,
        drop_duplicate_has_npl=drop_duplicate_has_npl,
    )

    def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = (z_2d @ w).reshape(n_bags, k_cand)
        logits = np.where(m_bool, logits, -1e30)
        row_max = logits.max(axis=1, keepdims=True)
        ex = np.where(m_bool, np.exp(logits - row_max), 0.0)
        denom = ex.sum(axis=1, keepdims=True)
        probs = ex / denom
        nll = -(logits[:, 0] - row_max[:, 0] - np.log(denom[:, 0]))
        loss = float((sw * nll).mean() + decay * float(np.dot(w, w)))
        probs[:, 0] -= 1.0
        probs *= (sw / n_bags)[:, None]
        grad = probs.reshape(n_bags * k_cand) @ z_2d + 2.0 * decay * w
        return loss, grad

    res = minimize(
        obj_grad,
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-12},
    )
    weight = np.asarray(res.x, dtype=np.float64).copy()
    for i, (lo, hi) in enumerate(bounds):
        if lo is not None and weight[i] < lo:
            weight[i] = lo
        if hi is not None and weight[i] > hi:
            weight[i] = hi
        if lo == 0.0 and hi == 0.0:
            weight[i] = 0.0
    final_loss, _ = obj_grad(weight)
    info = {"nit": int(res.nit), "success": bool(res.success), "message": str(res.message)}
    return mean, spread, weight, float(final_loss), info


def score_prior(prior_matrix: np.ndarray, prior_model: dict) -> np.ndarray:
    arr = np.asarray(prior_matrix, dtype=np.float64)
    mean = np.asarray(prior_model["mean"], dtype=np.float64)
    spread = np.asarray(prior_model["spread"], dtype=np.float64)
    weight = np.asarray(prior_model["weight"], dtype=np.float64)
    return ((arr - mean) / spread) @ weight


def fit_prior_v2(
    *,
    held: int = 0,
    mode: str = "capped",
    max_fame_w: float = DEFAULT_MAX_FAME_W,
    max_atoms_w: float = DEFAULT_MAX_ATOMS_W,
    drop_duplicate_has_npl: bool = False,
    np_weight: float = DEFAULT_NP_WEIGHT,
    n_bags: int = DEFAULT_N_BAGS,
    negatives: int = DEFAULT_NEGATIVES,
    decay: float = DEFAULT_DECAY,
    alpha: float = DEFAULT_ALPHA,
    w_lib: float = DEFAULT_W_LIB,
    lib_floor: float = DEFAULT_LIB_FLOOR,
    lib_absent_thr: float = DEFAULT_LIB_ABSENT_THR,
    ppm: float = roster.WINDOW_PPM,
    seed: int = DEFAULT_SEED,
    cat_dir: Path | None = None,
    store_dir: Path | None = None,
    roster_path: Path | None = None,
    folds_path: Path | None = None,
    folds_meta_path: Path | None = None,
) -> dict:
    c_dir = catalogue.VERSIONED_DIR if cat_dir is None else Path(cat_dir)
    s_dir = catalogue.STORE if store_dir is None else Path(store_dir)
    r_path = (OUT / "roster.parquet") if roster_path is None else Path(roster_path)
    f_path = (OUT / "folds.parquet") if folds_path is None else Path(folds_path)
    cat = catalogue.Catalogue(store=s_dir, directory=c_dir)
    prior_names = list(cat.manifest["prior"])
    table = pl.read_parquet(r_path)
    fold_tbl = pl.read_parquet(f_path)
    fit_tbl = select_bio_fit_table(table, fold_tbl, cat, held=held, ppm=ppm)
    x, mask, sw, np_kept, ext_kept = sample_candidate_windows(
        fit_tbl,
        cat,
        n_bags=n_bags,
        negatives=negatives,
        np_weight=np_weight,
        ppm=ppm,
        seed=seed,
    )
    mean, spread, weight, loss, solver = solve_constrained_prior(
        x,
        mask,
        sw,
        prior_names,
        mode=mode,
        max_fame_w=max_fame_w,
        decay=decay,
        max_atoms_w=max_atoms_w,
        drop_duplicate_has_npl=drop_duplicate_has_npl,
    )
    return {
        "fold_generation": folds.generation(folds_meta_path),
        "held": int(held),
        "prior_names": prior_names,
        "mean": mean.tolist(),
        "spread": spread.tolist(),
        "weight": weight.tolist(),
        "loss": float(loss),
        "alpha": float(alpha),
        "w_lib": float(w_lib),
        "lib_floor": float(lib_floor),
        "lib_absent_thr": float(lib_absent_thr),
        "mode": str(mode),
        "max_fame_w": float(0.0 if mode == "nofame" else max_fame_w),
        "max_atoms_w": float(max_atoms_w),
        "drop_duplicate_has_npl": bool(drop_duplicate_has_npl),
        "decay": float(decay),
        "np_weight": float(np_weight),
        "n_fit_bags": int(x.shape[0]),
        "n_fit_np": int(np_kept.sum()),
        "n_fit_ext": int(ext_kept.sum()),
        "catalogue_schema": str(cat.manifest.get("schema", "")),
        "solver": solver,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", type=int, default=0)
    ap.add_argument("--mode", choices=MODES, default="capped")
    ap.add_argument("--max-fame-w", type=float, default=DEFAULT_MAX_FAME_W)
    ap.add_argument("--max-atoms-w", type=float, default=DEFAULT_MAX_ATOMS_W)
    ap.add_argument("--drop-duplicate-has-npl", action="store_true")
    ap.add_argument("--np-weight", type=float, default=DEFAULT_NP_WEIGHT)
    ap.add_argument("--n-bags", type=int, default=DEFAULT_N_BAGS)
    ap.add_argument("--negatives", type=int, default=DEFAULT_NEGATIVES)
    ap.add_argument("--decay", type=float, default=DEFAULT_DECAY)
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--w-lib", type=float, default=DEFAULT_W_LIB)
    ap.add_argument("--lib-floor", type=float, default=DEFAULT_LIB_FLOOR)
    ap.add_argument("--lib-absent-thr", type=float, default=DEFAULT_LIB_ABSENT_THR)
    ap.add_argument("--ppm", type=float, default=roster.WINDOW_PPM)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--cat-dir", type=Path, default=catalogue.VERSIONED_DIR)
    ap.add_argument("--store-dir", type=Path, default=catalogue.STORE)
    ap.add_argument("--roster", type=Path, default=OUT / "roster.parquet")
    ap.add_argument("--folds", type=Path, default=OUT / "folds.parquet")
    ap.add_argument("--folds-meta", type=Path, default=OUT / "folds.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    result = fit_prior_v2(
        held=args.held,
        mode=args.mode,
        max_fame_w=args.max_fame_w,
        max_atoms_w=args.max_atoms_w,
        drop_duplicate_has_npl=args.drop_duplicate_has_npl,
        np_weight=args.np_weight,
        n_bags=args.n_bags,
        negatives=args.negatives,
        decay=args.decay,
        alpha=args.alpha,
        w_lib=args.w_lib,
        lib_floor=args.lib_floor,
        lib_absent_thr=args.lib_absent_thr,
        ppm=args.ppm,
        seed=args.seed,
        cat_dir=args.cat_dir,
        store_dir=args.store_dir,
        roster_path=args.roster,
        folds_path=args.folds,
        folds_meta_path=args.folds_meta,
    )
    tag = "all" if args.held < 0 else f"f{args.held}"
    out_path = (ROOT / f"runs/crossfit/panel_s2/prior_v2_{args.mode}_{tag}.json") if args.out is None else args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_durable(json.dumps(result, indent=2) + "\n", out_path)
    dt = time.time() - t0
    print(
        f"Wrote {out_path} ({args.mode}, held={args.held}, n={result['n_fit_bags']}, "
        f"np={result['n_fit_np']}, ext={result['n_fit_ext']}, loss={result['loss']:.4f}, {dt:.2f}s)"
    )
    for name, w, sp in zip(result["prior_names"], result["weight"], result["spread"], strict=True):
        print(f"  {name:28s} w={w:+.6f}  raw={w / sp:+.4f}")


if __name__ == "__main__":
    main()
