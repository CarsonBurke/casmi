from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from scipy.stats import fisher_exact

from casmi.core.chem import metric_key, metric_keys_chunk
from casmi.core.metric import MAX_RANK, expected_rr
from casmi.pipeline.crossfit import OUT, ROOT, c1_gate, catalogue, folds, lb_calibrate, panel

C2_BENCH_DIR = panel.RUNS / "c2_np_bench_f0"
EXT_BENCH_DIR = panel.RUNS / "ext_bench_f0"
C3_BENCH_DIR = panel.RUNS / "c3_bench_f0"
DB_STRUCTURES_PATH = ROOT / "data/db/structures.parquet"
SEED = 20261213
_METRIC_KEY_CACHE: dict[str, str] = {}
_METRIC_KEY_CACHE_MAX = 262_144
_IK14_MK_CACHE: dict[tuple[str, int, int, int], dict[str, set[str]]] = {}


def _key_batch(smis: list[str]) -> list[str]:
    return [str(metric_key(s) or "") for s in smis]


def _resolve_metric_keys_cached(smis: list[str]) -> dict[str, str]:
    missing = [s for s in smis if s not in _METRIC_KEY_CACHE]
    if missing:
        if len(missing) > 4096:
            workers = min(8, os.cpu_count() or 1)
            chunk = max(256, (len(missing) + workers * 4 - 1) // (workers * 4))
            chunks = [missing[i : i + chunk] for i in range(0, len(missing), chunk)]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                vals = [v for part in ex.map(_key_batch, chunks) for v in part]
        else:
            vals = _key_batch(missing)
        if len(_METRIC_KEY_CACHE) + len(missing) > _METRIC_KEY_CACHE_MAX:
            _METRIC_KEY_CACHE.clear()
        for s, v in zip(missing, vals, strict=True):
            _METRIC_KEY_CACHE[s] = v
    return {s: _METRIC_KEY_CACHE[s] for s in smis}


def count_key_smiles_mismatches(issued: pl.DataFrame) -> int:
    if "smiles" not in issued.columns or issued.is_empty():
        return 0
    sub = issued.select(
        pl.col("key").cast(pl.String),
        pl.col("smiles").cast(pl.String),
    ).filter(pl.col("smiles").is_not_null() & (pl.col("smiles") != ""))
    if sub.is_empty():
        return 0
    pairs = sub.group_by(["key", "smiles"]).agg(pl.len().alias("_n"))
    uniq_smis = pairs["smiles"].unique().to_list()
    mk_map = _resolve_metric_keys_cached(uniq_smis)
    bad = 0
    for k, smi, cnt in pairs.iter_rows():
        mk = mk_map.get(smi, "")
        if not mk or mk != (k or ""):
            bad += int(cnt)
    return bad


def detect_spectral_ext_c3_leak(
    top_issued: pl.DataFrame,
    truth_bags: pl.DataFrame,
    *,
    spec_ext_keys: set[str] | None = None,
    cat_dir: Path | None = None,
    min_hits: int = 2,
    p_threshold: float = 0.01,
) -> dict[str, object]:
    if top_issued.is_empty() or truth_bags.is_empty():
        return {"leaked": False, "spec_hits": 0, "n_spec": 0, "non_spec_hits": 0, "n_non_spec": 0, "pvalue": 1.0}
    spec_keys = (
        catalogue.spectral_lib_ext_keys(cat_dir)
        if spec_ext_keys is None
        else spec_ext_keys
    )
    if not spec_keys:
        return {"leaked": False, "spec_hits": 0, "n_spec": 0, "non_spec_hits": 0, "n_non_spec": 0, "pvalue": 1.0}
    truth = (
        truth_bags.select(
            pl.col("molecule_id").cast(pl.String),
            truth=pl.col("key").cast(pl.String),
        )
        .unique("molecule_id", keep="first")
    )
    spec_mids: set[str] = set()
    non_spec_mids: set[str] = set()
    for mid, tk in truth.iter_rows():
        if tk in spec_keys:
            spec_mids.add(str(mid))
        else:
            non_spec_mids.add(str(mid))
    n_spec = len(spec_mids)
    n_non_spec = len(non_spec_mids)
    if n_spec == 0:
        return {"leaked": False, "spec_hits": 0, "n_spec": 0, "non_spec_hits": 0, "n_non_spec": n_non_spec, "pvalue": 1.0}
    hits = (
        top_issued.select(
            pl.col("molecule_id").cast(pl.String),
            pl.col("key").cast(pl.String),
        )
        .join(truth, on="molecule_id", how="inner")
        .filter(pl.col("key") == pl.col("truth"))
    )
    hit_mids = set(hits["molecule_id"].unique().to_list()) if not hits.is_empty() else set()
    a = len(hit_mids & spec_mids)
    b = len(hit_mids & non_spec_mids)
    if a < min_hits:
        return {"leaked": False, "spec_hits": a, "n_spec": n_spec, "non_spec_hits": b, "n_non_spec": n_non_spec, "pvalue": 1.0}
    if n_non_spec == 0:
        return {"leaked": True, "spec_hits": a, "n_spec": n_spec, "non_spec_hits": 0, "n_non_spec": 0, "pvalue": 0.0}
    pval = float(fisher_exact([[a, n_spec - a], [b, n_non_spec - b]], alternative="greater").pvalue)
    return {
        "leaked": bool(pval < p_threshold),
        "spec_hits": a,
        "n_spec": n_spec,
        "non_spec_hits": b,
        "n_non_spec": n_non_spec,
        "pvalue": pval,
    }


def _parse_int_tuple(v: object) -> tuple[int, ...] | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (list, tuple, set)):
        vals: list[int] = []
        for item in v:
            if isinstance(item, bool):
                return None
            try:
                vals.append(int(item))
            except (TypeError, ValueError):
                return None
        return tuple(vals)
    try:
        return (int(v),)
    except (TypeError, ValueError):
        return None


def _extract_held_set(obj: object) -> tuple[int, ...] | None:
    if isinstance(obj, dict):
        primary: tuple[int, ...] | None = None
        for k in ("outer_held", "held_fold", "held"):
            got = _parse_int_tuple(obj.get(k))
            if got is not None:
                primary = got
                break
        if primary is not None:
            extra = _parse_int_tuple(obj.get("held_extra"))
            if extra:
                merged = list(primary)
                for x in extra:
                    if x not in merged:
                        merged.append(x)
                return tuple(merged)
            return primary
        for sub_k in ("config", "recipe", "cfg", "info"):
            sub = obj.get(sub_k)
            if isinstance(sub, dict):
                got = _extract_held_set(sub)
                if got is not None:
                    return got
            elif sub is not None:
                for attr_k in ("outer_held", "held_fold", "held"):
                    got = _parse_int_tuple(getattr(sub, attr_k, None))
                    if got is not None:
                        extra = _parse_int_tuple(getattr(sub, "held_extra", None))
                        if extra:
                            merged = list(got)
                            for x in extra:
                                if x not in merged:
                                    merged.append(x)
                            return tuple(merged)
                        return got
    return None


def _extract_target_folds(obj: object) -> tuple[int, ...] | None:
    if isinstance(obj, dict):
        for k in ("target_folds", "target_fold"):
            got = _parse_int_tuple(obj.get(k))
            if got is not None:
                return got
        for sub_k in ("config", "recipe", "cfg", "info"):
            sub = obj.get(sub_k)
            if isinstance(sub, dict):
                got = _extract_target_folds(sub)
                if got is not None:
                    return got
    return None


def _load_iso_analog_mol_ids(path: Path) -> np.ndarray | None:
    if path.is_dir():
        mp = path / "mol_id.npy"
        if not mp.is_file():
            return None
        return np.asarray(np.load(mp, mmap_mode="r"), dtype=np.int64)
    if path.is_file() and path.suffix == ".npz":
        with np.load(path) as data:
            if "mol_id" not in data:
                return None
            return np.asarray(data["mol_id"], dtype=np.int64)
    return None


def _held_matches(held_vals: tuple[int, ...] | None, want: int) -> bool:
    if held_vals is None:
        return True
    return len(held_vals) > 0 and want in held_vals


def _fmt_held(held_vals: tuple[int, ...]) -> str:
    return str(held_vals[0]) if len(held_vals) == 1 else str(list(held_vals))


def novel_scaf_absent_np_ids(fold: int = 0) -> set[int]:
    audit_p = OUT / "inputs/absent_np_audit.parquet"
    if not audit_p.is_file():
        return set()
    audit = (
        pl.read_parquet(audit_p)
        .filter((pl.col("np_score") >= 1.0) & (~pl.col("np_scaf").fill_null(False)))
        .select(pl.col("mol_id").cast(pl.Int64))
    )
    f_df = folds.load().filter(pl.col("fold") == int(fold)).select(pl.col("mol_id").cast(pl.Int64))
    joined = audit.join(f_df, on="mol_id", how="inner")
    return {int(x) for x in joined["mol_id"].to_list()}


def audit_bundle_fold(
    bundle: Path,
    fold: int,
    cfg: object | None = None,
    *,
    check_ckpts: bool = True,
    folds_df: pl.DataFrame | None = None,
) -> list[str]:
    want = int(fold)
    b = Path(bundle)
    art = b / "artifacts" if (b / "artifacts").is_dir() else b
    if not art.is_dir():
        return []
    issues: list[str] = []

    alpha_prior = float(getattr(cfg, "alpha_prior", 1.0)) if cfg is not None else 1.0
    prior_p: Path | None = None
    if alpha_prior != 0.0:
        for pname in ("prior_f0.json", "prior.json"):
            cand = art / pname
            if cand.is_file():
                prior_p = cand
                break
        if prior_p is None:
            extra_p = sorted(p for p in art.glob("prior*.json") if p.is_file())
            if len(extra_p) == 1:
                prior_p = extra_p[0]
        if prior_p is not None:
            try:
                h_pr = _extract_held_set(json.loads(prior_p.read_text(encoding="utf-8")))
            except Exception:
                h_pr = None
            if h_pr is not None and not _held_matches(h_pr, want):
                issues.append(f"PRIOR_FOLD_MISMATCH:{prior_p.name}:held={_fmt_held(h_pr)}:want={want}")

    use_c1 = bool(getattr(cfg, "use_c1_gate", True)) if cfg is not None else True
    if use_c1:
        c1_p = art / "c1_gate.json"
        if c1_p.is_file():
            try:
                h_c1 = _extract_held_set(json.loads(c1_p.read_text(encoding="utf-8")))
            except Exception:
                h_c1 = None
            if h_c1 is not None and not _held_matches(h_c1, want):
                issues.append(f"C1_GATE_FOLD_MISMATCH:{c1_p.name}:held={_fmt_held(h_c1)}:want={want}")

    want_an_bank = cfg is None or (
        bool(getattr(cfg, "use_analog", True)) and str(getattr(cfg, "stage1_kind", "bag")) == "bag"
    )
    if want_an_bank:
        for mf in sorted(art.rglob("manifest.json")):
            if not mf.is_file() or not mf.parent.name.startswith("analog_neural_bank"):
                continue
            try:
                h_bk = _extract_held_set(json.loads(mf.read_text(encoding="utf-8")))
            except Exception:
                h_bk = None
            if h_bk is not None and not _held_matches(h_bk, want):
                issues.append(f"ANALOG_BANK_FOLD_MISMATCH:{mf.parent.name}:held={_fmt_held(h_bk)}:want={want}")

    c3_mode_eff = str(getattr(cfg, "c3_mode", "off")).strip().lower() if cfg is not None else "online"
    use_c3_any = cfg is None or (bool(getattr(cfg, "use_c3", False)) and c3_mode_eff != "off")
    if use_c3_any:
        for gname in ("c3_gate.json", "c3_trigger_gate.json"):
            c3g_p = art / gname
            if c3g_p.is_file():
                try:
                    h_c3g = _extract_held_set(json.loads(c3g_p.read_text(encoding="utf-8")))
                except Exception:
                    h_c3g = None
                if h_c3g is not None and not _held_matches(h_c3g, want):
                    issues.append(f"C3_GATE_FOLD_MISMATCH:{c3g_p.name}:held={_fmt_held(h_c3g)}:want={want}")

    want_iso_an = cfg is None or bool(getattr(cfg, "use_isophys", False))
    if want_iso_an:
        iso_an_targets: list[Path] = []
        mmap_p = art / "isophys_analog_idx.mmap"
        npz_p = art / "isophys_analog_idx.npz"
        if mmap_p.is_dir() and (mmap_p / "mol_id.npy").is_file():
            iso_an_targets.append(mmap_p)
        elif npz_p.is_file():
            iso_an_targets.append(npz_p)
        if not iso_an_targets:
            for cand_p in sorted(art.iterdir()):
                if cand_p.name.startswith("isophys_analog_idx") and (
                    (cand_p.is_dir() and (cand_p / "mol_id.npy").is_file()) or (cand_p.is_file() and cand_p.suffix == ".npz")
                ):
                    iso_an_targets.append(cand_p)
        if iso_an_targets:
            f_tbl = folds_df
            if f_tbl is None:
                try:
                    f_tbl = folds.load()
                except Exception:
                    f_tbl = None
            if f_tbl is not None and "mol_id" in f_tbl.columns and "fold" in f_tbl.columns:
                mask_expr = pl.col("fold") == want
                if "buffer" in f_tbl.columns:
                    mask_expr = mask_expr | ((pl.col("buffer") & (1 << want)) != 0)
                bad_mids = np.unique(f_tbl.filter(mask_expr)["mol_id"].to_numpy().astype(np.int64))
                if len(bad_mids):
                    for ia_p in iso_an_targets:
                        mids = _load_iso_analog_mol_ids(ia_p)
                        if mids is None or not len(mids):
                            continue
                        pos_mids = mids[mids >= 0]
                        if not len(pos_mids):
                            continue
                        n_leak = int(np.isin(pos_mids, bad_mids).sum())
                        if n_leak > 0:
                            issues.append(f"ISO_ANALOG_IDX_FOLD_LEAK:{ia_p.name}:leaked={n_leak}:want={want}")

    if check_ckpts and cfg is not None:
        import torch

        if str(getattr(cfg, "stage1_kind", "")) == "bag":
            raw_bags = getattr(cfg, "bag_ckpts", ()) or ()
            bag_paths = [art / rel for rel in raw_bags] if raw_bags else [art / "bag_model.pt"]
            for cp in bag_paths:
                if not cp.is_file():
                    continue
                try:
                    ck = torch.load(cp, map_location="cpu", weights_only=False)
                except Exception:
                    continue
                h_b = _extract_held_set(ck)
                if h_b is not None and not _held_matches(h_b, want):
                    issues.append(f"BAG_CKPT_FOLD_MISMATCH:{cp.name}:held={_fmt_held(h_b)}:want={want}")
                if alpha_prior != 0.0 and prior_p is None and isinstance(ck, dict) and isinstance(ck.get("prior"), dict):
                    h_ep = _extract_held_set(ck["prior"])
                    if h_ep is not None and not _held_matches(h_ep, want):
                        issues.append(f"PRIOR_FOLD_MISMATCH:{cp.name}#prior:held={_fmt_held(h_ep)}:want={want}")

        if bool(getattr(cfg, "use_isophys", False)):
            raw_isos = getattr(cfg, "iso_ckpts", ()) or ()
            iso_paths = [art / rel for rel in raw_isos] if raw_isos else [art / "isophys.pt"]
            for ip in iso_paths:
                if not ip.is_file():
                    continue
                try:
                    h_i = _extract_held_set(torch.load(ip, map_location="cpu", weights_only=False))
                except Exception:
                    h_i = None
                if h_i is not None and not _held_matches(h_i, want):
                    issues.append(f"ISO_CKPT_FOLD_MISMATCH:{ip.name}:held={_fmt_held(h_i)}:want={want}")

        eff_s2_fn = getattr(cfg, "effective_s2v6_ckpts", None)
        if callable(eff_s2_fn):
            s2_rels = list(eff_s2_fn())
        else:
            s2_rels = list(getattr(cfg, "s2v6_ckpts", ()) or ())
            raw_s2 = getattr(cfg, "s2v6_ckpt", None)
            if not s2_rels and raw_s2 is not None:
                s2_s = str(raw_s2).strip()
                if s2_s and s2_s.lower() != "none":
                    s2_rels = [s2_s]
        for s2_rel in s2_rels:
            s2_p = art / s2_rel
            if not s2_p.is_file():
                continue
            try:
                ck_s2 = torch.load(s2_p, map_location="cpu", weights_only=False)
            except Exception:
                ck_s2 = None
            if ck_s2 is not None:
                h_s2 = _extract_held_set(ck_s2)
                if h_s2 is not None and not _held_matches(h_s2, want):
                    issues.append(f"S2V6_CKPT_FOLD_MISMATCH:{s2_p.name}:held={_fmt_held(h_s2)}:want={want}")
                t_s2 = _extract_target_folds(ck_s2)
                if t_s2 is not None and want in t_s2:
                    issues.append(f"S2V6_CKPT_TARGET_LEAK:{s2_p.name}:target={_fmt_held(t_s2)}:want={want}")

        if bool(getattr(cfg, "use_c3", False)) and c3_mode_eff == "online":
            raw_wr = getattr(cfg, "c3_writer_ckpt", None)
            wr_p: Path | None = None
            if raw_wr is not None:
                wr_s = str(raw_wr).strip()
                if wr_s and wr_s.lower() != "none":
                    wr_p = (art / "c3_writer.pt") if wr_s.lower() == "auto" else (art / wr_s)
            if wr_p is not None and wr_p.is_file():
                try:
                    h_w = _extract_held_set(torch.load(wr_p, map_location="cpu", weights_only=False))
                except Exception:
                    h_w = None
                if h_w is not None and not _held_matches(h_w, want):
                    issues.append(f"WRITER_CKPT_FOLD_MISMATCH:{wr_p.name}:held={_fmt_held(h_w)}:want={want}")

    return issues


def enforce_bundle_fold(
    bundle: Path,
    fold: int,
    cfg: object | None = None,
    *,
    allow_mismatch: bool = False,
    check_ckpts: bool = True,
) -> list[str]:
    issues = audit_bundle_fold(bundle, fold, cfg=cfg, check_ckpts=check_ckpts)
    if issues and not allow_mismatch:
        raise ValueError(f"bundle fold audit failed for fold={int(fold)}: {issues}")
    return issues


def _top_ranked(iss: pl.DataFrame) -> pl.DataFrame:
    counts = iss.group_by("molecule_id", "rank").agg(pl.len().alias("n_at_rank")).sort("molecule_id", "rank")
    counts = counts.with_columns(better=(pl.col("n_at_rank").cum_sum().over("molecule_id") - pl.col("n_at_rank")).cast(pl.Int64))
    return iss.join(counts, on=["molecule_id", "rank"], how="left").filter(pl.col("better") < MAX_RANK)


def _validate_issued(issued: pl.DataFrame, want_ids: pl.Series) -> pl.DataFrame:
    cols = [
        pl.col("molecule_id").cast(pl.String),
        pl.col("rank").cast(pl.Int32),
        pl.col("key").cast(pl.String),
    ]
    if "smiles" in issued.columns:
        cols.append(pl.col("smiles").cast(pl.String))
    iss = issued.select(cols)
    if iss["molecule_id"].null_count() > 0:
        raise ValueError(f"issued contains {iss['molecule_id'].null_count()} null molecule_id rows")
    if iss["rank"].null_count() > 0:
        raise ValueError(f"issued contains {iss['rank'].null_count()} null rank rows")
    bad = iss.filter(~pl.col("molecule_id").is_in(want_ids.implode()))
    if bad.height:
        raise ValueError(f"issued contains {bad['molecule_id'].n_unique()} molecule_ids outside bench")
    return iss


def _judge_against_bags(issued: pl.DataFrame, bags_df: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    if bags_df.is_empty():
        raise ValueError("bags_df is empty")
    want_ids = bags_df["molecule_id"].cast(pl.String)
    iss = _validate_issued(issued, want_ids)
    flags: list[str] = []
    n_uniq_pairs = iss.unique(["molecule_id", "key"]).height
    if n_uniq_pairs < iss.height:
        flags.append(f"dup_keys={iss.height - n_uniq_pairs}")
    cov = iss["molecule_id"].n_unique() / max(bags_df.height, 1)
    if cov < 0.95:
        flags.append(f"cov={cov:.2f}")
    truth = bags_df.select("bag", pl.col("molecule_id").cast(pl.String), truth=pl.col("key").cast(pl.String))
    ranked = _top_ranked(iss)
    n_km = count_key_smiles_mismatches(ranked)
    if n_km > 0:
        flags.append(f"KEY_SMILES_MISMATCH={n_km}")
    hits = (
        ranked.join(truth, on="molecule_id")
        .filter(pl.col("key") == pl.col("truth"))
        .sort("bag", "better")
        .unique("bag", keep="first")
    )
    if hits.height:
        better_i = hits["better"].to_numpy()
        n_at = hits["n_at_rank"].to_numpy().astype(np.int64)
        rr_vals = expected_rr(better_i, n_at - 1)
        better_f = better_i.astype(np.float64)
        n_f = n_at.astype(np.float64)
        top1_vals = np.clip(1.0 - better_f, 0.0, n_f) / n_f
        top5_vals = np.clip(5.0 - better_f, 0.0, n_f) / n_f
        hit25_vals = np.clip(float(MAX_RANK) - better_f, 0.0, n_f) / n_f
        hits = hits.select("bag").with_columns(
            rr=pl.Series(rr_vals, dtype=pl.Float64),
            top1=pl.Series(top1_vals, dtype=pl.Float64),
            top5=pl.Series(top5_vals, dtype=pl.Float64),
            hit25=pl.Series(hit25_vals, dtype=pl.Float64),
        )
    else:
        hits = pl.DataFrame(
            schema={
                "bag": truth.schema["bag"],
                "rr": pl.Float64,
                "top1": pl.Float64,
                "top5": pl.Float64,
                "hit25": pl.Float64,
            }
        )
    out = (
        truth.select("bag")
        .join(hits, on="bag", how="left")
        .with_columns(
            pl.col("rr").fill_null(0.0),
            pl.col("top1").fill_null(0.0),
            pl.col("top5").fill_null(0.0),
            pl.col("hit25").fill_null(0.0),
        )
    )
    return out, flags


def _boot_mean(df: pl.DataFrame, col: str = "rr", draws: int = 1000, seed: int = SEED) -> dict:
    if df.is_empty():
        return {"bags": 0, "clusters": 0, "rr": float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan")}
    w = np.ones(df.height, dtype=np.float64)
    return lb_calibrate._cluster_boot(df[col].to_numpy(), w, df["cluster"].to_numpy(), draws=draws, seed=seed)


def _read_query_slice_cols(path: Path) -> pl.DataFrame:
    cols = set(pq.read_schema(path).names)
    want = [c for c in ("molecule_id", "adduct", "ionization_mode", "precursor_mz") if c in cols]
    df = pl.read_parquet(path, columns=want)
    if "ionization_mode" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.String).alias("ionization_mode"))
    if "adduct" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.String).alias("adduct"))
    if "precursor_mz" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("precursor_mz"))
    return df.select(
        pl.col("molecule_id").cast(pl.String),
        pl.col("adduct").cast(pl.String),
        pl.col("ionization_mode").cast(pl.String),
        pl.col("precursor_mz").cast(pl.Float64),
    )


def _scan_polarity(mode: str | None, adduct: str | None) -> int | None:
    if (mode is None or not str(mode).strip()) and (adduct is None or not str(adduct).strip()):
        return None
    p = c1_gate.polarity_code(mode, adduct)
    return int(p) if p in (-1, 1) else None


def _query_slice_meta(test_paths: Path | list[Path]) -> pl.DataFrame:
    paths = [test_paths] if isinstance(test_paths, Path) else list(test_paths)
    frames = [_read_query_slice_cols(p) for p in paths if p.is_file()]
    if not frames:
        return pl.DataFrame(
            schema={
                "molecule_id": pl.String,
                "primary_adduct": pl.String,
                "n_pol": pl.UInt32,
                "med_pmz": pl.Float64,
                "adduct_grp": pl.String,
                "pol_grp": pl.String,
                "mass_bin": pl.String,
                "e180_mass_band": pl.String,
            }
        )
    q = pl.concat(frames, how="vertical")
    pols = [
        _scan_polarity(m, a)
        for m, a in zip(q["ionization_mode"].to_list(), q["adduct"].to_list(), strict=True)
    ]
    q = q.with_columns(pl.Series("_pol", pols, dtype=pl.Int8))
    return (
        q.group_by("molecule_id")
        .agg(
            primary_adduct=pl.col("adduct").drop_nulls().mode().sort().first(),
            n_pol=pl.col("_pol").drop_nulls().n_unique(),
            med_pmz=pl.col("precursor_mz").drop_nans().drop_nulls().median(),
        )
        .with_columns(
            adduct_grp=pl.when(pl.col("primary_adduct") == "[M+H]+")
            .then(pl.lit("[M+H]+"))
            .when(pl.col("primary_adduct") == "[M-H]-")
            .then(pl.lit("[M-H]-"))
            .when(pl.col("primary_adduct").is_null())
            .then(pl.lit("unknown"))
            .otherwise(pl.lit("other_add")),
            pol_grp=pl.when(pl.col("n_pol") > 1)
            .then(pl.lit("multi_pol"))
            .when(pl.col("n_pol") == 1)
            .then(pl.lit("single_pol"))
            .otherwise(pl.lit("unknown")),
            mass_bin=pl.when(pl.col("med_pmz").is_null() | pl.col("med_pmz").is_nan())
            .then(pl.lit("unknown"))
            .when(pl.col("med_pmz") < 250.0)
            .then(pl.lit("<250"))
            .when(pl.col("med_pmz") < 350.0)
            .then(pl.lit("250-350"))
            .when(pl.col("med_pmz") < 450.0)
            .then(pl.lit("350-450"))
            .when(pl.col("med_pmz") < 600.0)
            .then(pl.lit("450-600"))
            .otherwise(pl.lit(">600")),
            e180_mass_band=pl.when(pl.col("med_pmz").is_null() | pl.col("med_pmz").is_nan())
            .then(pl.lit("unknown"))
            .when((pl.col("med_pmz") >= 245.0) & (pl.col("med_pmz") <= 460.0))
            .then(pl.lit("245-460"))
            .otherwise(pl.lit("outside")),
        )
    )


def panel_query_meta(queries_dir: Path = panel.QUERIES) -> pl.DataFrame:
    paths = sorted(queries_dir.glob("batch*/test.parquet"))
    return _query_slice_meta(paths)


def slice_diagnostics(
    scored: pl.DataFrame,
    query_meta: pl.DataFrame,
    *,
    draws: int = 0,
    seed: int = SEED,
) -> dict[str, dict[str, dict]]:
    j = (
        scored.with_columns(pl.col("molecule_id").cast(pl.String))
        .join(query_meta, on="molecule_id", how="left")
        .with_columns(
            pl.col("adduct_grp").fill_null("unknown"),
            pl.col("pol_grp").fill_null("unknown"),
            pl.col("mass_bin").fill_null("unknown"),
            (pl.col("e180_mass_band").fill_null("unknown") if "e180_mass_band" in query_meta.columns else pl.lit("unknown").alias("e180_mass_band")),
        )
    )
    if "ppm" in j.columns:
        abs_ppm = pl.col("ppm").cast(pl.Float64).abs()
        j = j.with_columns(
            ppm_bin=pl.when(abs_ppm.is_null() | abs_ppm.is_nan())
            .then(pl.lit("unknown"))
            .when(abs_ppm < 2.0)
            .then(pl.lit("<2ppm"))
            .when(abs_ppm < 5.0)
            .then(pl.lit("2-5ppm"))
            .when(abs_ppm <= 10.0)
            .then(pl.lit("5-10ppm"))
            .otherwise(pl.lit(">10ppm"))
        )
    out: dict[str, dict[str, dict]] = {}
    groups = [
        ("adduct", "adduct_grp", ("[M+H]+", "[M-H]-", "other_add", "unknown")),
        ("polarity", "pol_grp", ("single_pol", "multi_pol", "unknown")),
        ("mass_bin", "mass_bin", ("<250", "250-350", "350-450", "450-600", ">600", "unknown")),
        ("e180_mass_band", "e180_mass_band", ("245-460", "outside", "unknown")),
    ]
    if "ppm_bin" in j.columns:
        groups.append(("ppm_bin", "ppm_bin", ("<2ppm", "2-5ppm", "5-10ppm", ">10ppm", "unknown")))
    for label, col, order in groups:
        sub_out: dict[str, dict] = {}
        for val in order:
            sub = j.filter(pl.col(col) == val)
            if sub.height:
                st = _boot_mean(sub, draws=draws, seed=seed)
                sub_out[val] = {"bags": st["bags"], "clusters": st["clusters"], "rr": round(float(st["rr"]), 4)}
        out[label] = sub_out
    return out


def judge_c2_np_bench(
    issued: pl.DataFrame | Path,
    *,
    bench_dir: Path | None = None,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    bench_dir = C2_BENCH_DIR if bench_dir is None else bench_dir
    bags = pl.read_parquet(bench_dir / "bags.parquet")
    iss = pl.read_parquet(issued) if isinstance(issued, Path) else issued
    rr_df, flags = _judge_against_bags(iss, bags)
    j = bags.join(rr_df, on="bag", how="inner")
    overall = _boot_mean(j, draws=draws, seed=seed)
    by_lit = {
        lb: _boot_mean(j.filter(pl.col("lit_bin") == lb), draws=draws, seed=seed + i + 1)
        for i, lb in enumerate(("le10", "11_100", "101_1000", "gt1000"))
    }
    by_dom = {
        dm: _boot_mean(j.filter(pl.col("domain") == dm), draws=draws, seed=seed + 10 + i)
        for i, dm in enumerate(("orbitrap", "qtof"))
    }
    test_p = bench_dir / "test.parquet"
    slices = slice_diagnostics(j, _query_slice_meta(test_p), draws=0) if test_p.is_file() else {}
    return {
        "bench": "c2_np_bench_f0",
        "overall": overall,
        "top1": float(j["top1"].mean()),
        "hit25": float(j["hit25"].mean()),
        "by_lit_bin": by_lit,
        "by_domain": by_dom,
        "slices": slices,
        "flags": flags,
        "rr_df": rr_df,
    }


def judge_ext_bench(
    issued: pl.DataFrame | Path,
    *,
    bench_dir: Path | None = None,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    bench_dir = EXT_BENCH_DIR if bench_dir is None else bench_dir
    bags = pl.read_parquet(bench_dir / "bags.parquet")
    iss = pl.read_parquet(issued) if isinstance(issued, Path) else issued
    rr_df, flags = _judge_against_bags(iss, bags)
    j = bags.join(rr_df, on="bag", how="inner")
    overall = _boot_mean(j, draws=draws, seed=seed)
    by_dom = {
        dm: _boot_mean(j.filter(pl.col("domain") == dm), draws=draws, seed=seed + i + 1)
        for i, dm in enumerate(sorted(j["domain"].unique().to_list()))
    }
    return {
        "bench": "ext_bench_f0",
        "overall": overall,
        "top1": float(j["top1"].mean()),
        "hit25": float(j["hit25"].mean()),
        "by_domain": by_dom,
        "flags": flags,
        "rr_df": rr_df,
    }


def _resolve_ik14_metric_keys(iks: set[str], db_path: Path | None = DB_STRUCTURES_PATH) -> dict[str, set[str]]:
    if not iks or db_path is None or not db_path.is_file():
        return {}
    st = db_path.stat()
    cache_key = (str(db_path.resolve()), st.st_ino, st.st_mtime_ns, st.st_size)
    db_cache = _IK14_MK_CACHE.get(cache_key)
    if db_cache is None:
        if len(_IK14_MK_CACHE) >= 8:
            _IK14_MK_CACHE.clear()
        db_cache = {}
        _IK14_MK_CACHE[cache_key] = db_cache
    missing_iks = [ik for ik in iks if ik not in db_cache]
    if missing_iks:
        for ik in missing_iks:
            db_cache[ik] = set()
        df = (
            pl.scan_parquet(db_path)
            .filter(pl.col("ik14").is_in(missing_iks))
            .select("ik14", "smiles")
            .collect()
        )
        ik_col = df["ik14"].to_list()
        smi_col = df["smiles"].to_list()
        uniq_missing_smis: dict[str, None] = {}
        for ik, smi in zip(ik_col, smi_col, strict=True):
            if ik and smi and smi not in _METRIC_KEY_CACHE:
                uniq_missing_smis[smi] = None
        if uniq_missing_smis:
            smis_todo = list(uniq_missing_smis.keys())
            n_todo = len(smis_todo)
            workers = min(8, max(1, os.cpu_count() or 1))
            if workers > 1 and n_todo >= 64:
                step = max(32, min(512, (n_todo + workers * 4 - 1) // (workers * 4)))
                chunks = [smis_todo[i : i + step] for i in range(0, n_todo, step)]
                with ProcessPoolExecutor(
                    max_workers=min(workers, len(chunks)), mp_context=mp.get_context("forkserver")
                ) as ex:
                    parts = list(ex.map(metric_keys_chunk, chunks))
                vals_raw = [v for part in parts for v in part]
            else:
                vals_raw = metric_keys_chunk(smis_todo)
            if len(_METRIC_KEY_CACHE) + n_todo > _METRIC_KEY_CACHE_MAX:
                _METRIC_KEY_CACHE.clear()
            for s, v in zip(smis_todo, vals_raw, strict=True):
                if v == s:
                    mk_chk = metric_key(s)
                    _METRIC_KEY_CACHE[s] = str(mk_chk) if mk_chk else ""
                else:
                    _METRIC_KEY_CACHE[s] = str(v) if v else ""
        for ik, smi in zip(ik_col, smi_col, strict=True):
            if not ik or not smi:
                continue
            mk = _METRIC_KEY_CACHE.get(smi, "")
            if mk:
                db_cache[str(ik)].add(mk)
    return {ik: set(db_cache[ik]) for ik in iks if db_cache.get(ik)}


def _expand_mask_keys(raw_iks, alias_map: dict[str, set[str]], truth_k: str) -> set[str]:
    out: set[str] = set()
    for ik in raw_iks or ():
        s = str(ik)
        out.add(s)
        mapped = alias_map.get(s)
        if mapped:
            out |= mapped
    out.discard(truth_k)
    return out


def judge_c3_bench(
    issued: pl.DataFrame | Path,
    subset: str,
    *,
    bench_dir: Path | None = None,
    db_structures_path: Path | None = DB_STRUCTURES_PATH,
    ik14_to_mk: dict[str, set[str]] | None = None,
    spec_ext_keys: set[str] | None = None,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    bench_dir = C3_BENCH_DIR if bench_dir is None else bench_dir
    iss = pl.read_parquet(issued) if isinstance(issued, Path) else issued
    if subset in ("c3b_tan85", "c3b_tan65"):
        bags = pl.read_parquet(bench_dir / "c3b_timstof_f0_masks.parquet")
        lib_col = "remove_ik14s_tan85" if subset == "c3b_tan85" else "remove_ik14s_tan65"
        db_col = "remove_db_ik14s_tan85" if subset == "c3b_tan85" else "remove_db_ik14s_tan65"
    elif subset in ("c3a_tan85", "c3a_fold_disjoint"):
        bags = pl.read_parquet(bench_dir / "c3a_absent_np_f0_masks.parquet")
        lib_col = "remove_ik14s_tan85" if subset == "c3a_tan85" else "remove_ik14s_fold_disjoint"
        db_col = "remove_db_ik14s_tan85" if subset == "c3a_tan85" else "remove_db_ik14s_fold_disjoint"
    else:
        raise ValueError(f"unknown C3 subset: {subset}")

    rr_df, flags = _judge_against_bags(iss, bags)
    j = bags.join(rr_df, on="bag", how="inner")
    overall = _boot_mean(j, draws=draws, seed=seed)

    has_db = db_col in bags.columns
    if ik14_to_mk is not None:
        alias_map = ik14_to_mk
    else:
        all_iks: set[str] = set()
        for lst in bags[lib_col].to_list():
            if lst:
                all_iks.update(str(x) for x in lst)
        if has_db:
            for lst in bags[db_col].to_list():
                if lst:
                    all_iks.update(str(x) for x in lst)
        alias_map = _resolve_ik14_metric_keys(all_iks, db_path=db_structures_path)

    lib_lookup: dict[str, set[str]] = {}
    db_only_lookup: dict[str, set[str]] = {}
    db_lists = bags[db_col].to_list() if has_db else [None] * bags.height
    for mid, truth_k, lib_iks, db_iks in zip(
        bags["molecule_id"].to_list(),
        bags["key"].to_list(),
        bags[lib_col].to_list(),
        db_lists,
        strict=True,
    ):
        mid_s = str(mid)
        tk = str(truth_k)
        lib_set = _expand_mask_keys(lib_iks, alias_map, tk)
        db_set = _expand_mask_keys(db_iks, alias_map, tk) if has_db else set()
        lib_lookup[mid_s] = lib_set
        db_only_lookup[mid_s] = db_set - lib_set

    top_iss = _top_ranked(_validate_issued(iss, bags["molecule_id"].cast(pl.String)))
    lib_hits = 0
    db_only_hits = 0
    hit_mols: set[str] = set()
    for mid, k in top_iss.select("molecule_id", "key").iter_rows():
        if k in lib_lookup.get(mid, ()):
            lib_hits += 1
            hit_mols.add(mid)
        elif k in db_only_lookup.get(mid, ()):
            db_only_hits += 1
            hit_mols.add(mid)
    if lib_hits > 0:
        flags.append(f"C3_LIB_MASK_HIT={lib_hits}")
    if db_only_hits > 0:
        flags.append(f"C3_DB_MASK_HIT={db_only_hits}")
    if isinstance(issued, Path) and subset.startswith("c3a_"):
        meta_path = issued.with_suffix(".meta.json")
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            if not isinstance(meta, dict) or meta.get("exclude_gnps_sub") is not True:
                flags.append("C3_GNPS_SUB_UNMASKED")
        else:
            flags.append("C3_MASK_UNVERIFIED")
    if subset.startswith("c3a_"):
        spec_audit = detect_spectral_ext_c3_leak(
            top_iss, bags, spec_ext_keys=spec_ext_keys
        )
        if spec_audit["leaked"]:
            flags.append(
                f"C3_SPEC_EXT_LEAK={spec_audit['spec_hits']}/{spec_audit['n_spec']}(p={spec_audit['pvalue']:.1e})"
            )
    return {
        "bench": subset,
        "overall": overall,
        "top1": float(j["top1"].mean()),
        "top5": float(j["top5"].mean()),
        "hit25": float(j["hit25"].mean()),
        "lib_mask_hits": lib_hits,
        "db_mask_hits": db_only_hits,
        "masked_decoy_hits": lib_hits + db_only_hits,
        "masked_decoy_queries": len(hit_mols),
        "flags": flags,
        "rr_df": rr_df,
    }


def compare_bench_rr(
    rr_a: pl.DataFrame,
    rr_b: pl.DataFrame,
    bags_df: pl.DataFrame,
    *,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    j = (
        bags_df.select("bag", "cluster")
        .join(rr_a.select("bag", rr_a=pl.col("rr")), on="bag", how="inner")
        .join(rr_b.select("bag", rr_b=pl.col("rr")), on="bag", how="inner")
        .with_columns(diff=pl.col("rr_b") - pl.col("rr_a"))
    )
    st = _boot_mean(j, col="diff", draws=draws, seed=seed)
    return {
        "bags": st["bags"],
        "clusters": st["clusters"],
        "delta": float(st["rr"]),
        "se": float(st["se"]),
        "ci95": [float(st["lo"]), float(st["hi"])],
    }
