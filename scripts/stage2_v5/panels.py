"""Signed panel & decoupled 4-engine / DB-metadata loader for Stage2-v5.

Supports drop-in CLI substitution for all 4 engines (``--e2e-dir``, ``--fwd-dir``, ``--tc-dir``,
``--writer-dir``) and exposes unified schemas across:
  - ``np500-table`` & ``np500-table_perm`` (500 queries, 24,787 rows)
  - ``w1-disjoint`` (1,713 donor-disjoint queries: 218,896 K128 rows + 853,685 full shelf rows)
  - ``w1-strict`` (2,736 copy-guarded queries: ~349,858 K128 rows + ~1,364k full shelf rows)
  - ``h1-k128`` (154 queries, 19,703 rows)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.four_engine_regime import inputs as regime_inputs
from scripts.frontier_autopsy.structure import acquisitions
from scripts.iso_unified.evaluate import apply_2q
from scripts.subspec.panels import DRAW, MODEL_ROW, _require_same
from scripts.w1_autopsy import inputs as w1_inputs

CANDS_BASE = Path("tmp/omnifull_20261120/readout/cands_base.parquet")
H1_STAGE2_META = Path("tmp/lead/h1e2e/run/stage2/3308800-0.parquet")
CURATED_FLAGS = Path("db/curated_flags.parquet")
STRUCTURES_DB = Path("db/structures.parquet")
WRITER_W1_ALL = Path("tmp/writer_analog_20261124/eval/analog_v4_24k/analog_mixed/w1_all_q.parquet")
RANKER_DIR = Path("tmp/ranker_20261121")

# Default upgraded 4-engine score directories (can be overridden cleanly on CLI).
DEFAULT_E2E_DIR = Path("tmp/gemini_20261125/e2e_v7")
DEFAULT_FWD_DIR = Path("tmp/codex_fwd_cascade_20261127/held-scores")
DEFAULT_TC_DIR = Path("tmp/gemini_20261125/frontier_v7b/tc_v7b_view")
DEFAULT_WRITER_V5_DIR = Path("tmp/writer_analog_20261124/eval/analog_v5_24k/panels")

META_COLS = [
    "in_pubchem",
    "in_coconut",
    "in_lotus",
    "pc_n_cids",
    "pc_literature",
    "pc_patents",
    "pc_synonyms",
    "pc_sids",
    "np_likeness",
    "coconut_organisms",
    "lotus_organisms",
    "in_library",
    "generated",
    "n_routes",
]

S1_MAP = {
    "inv_max": "s1_inv_max",
    "lib_sim_max": "s1_lib_sim_max",
    "lib_frag_max": "s1_lib_frag_max",
    "ana_max": "s1_ana_max",
    "ana_wmean": "s1_ana_wmean",
    "fwd_ll": "s1_fwd_ll",
    "fwd_explained": "s1_fwd_explained",
}

TC_FILES = {
    "np500-table": ("gate/np500_table_k64.parquet", "np500_table_k64.parquet"),
    "np500-table_perm": ("gate/np500_table_perm_k64.parquet", "np500_table_perm_k64.parquet"),
    "h1-k128": ("gate/h1_k128.parquet", "h1_k128.parquet"),
    "w1-disjoint": ("gate_w1/w1.parquet", "w1.parquet"),
    "w1-strict": ("gate_w1/w1.parquet", "w1.parquet"),
}

FWD_FILES = {
    "np500-table": ("np500-table.parquet",),
    "np500-table_perm": ("np500-table_perm.parquet",),
    "h1-k128": ("h1-k128.parquet",),
    "w1-disjoint": ("w1.parquet",),
    "w1-strict": ("w1.parquet",),
}

E2E_FILES = {
    "np500-table": ("np500-table-k64.parquet", "np500-table.parquet"),
    "np500-table_perm": ("np500-table_perm-k64.parquet", "np500-table_perm.parquet"),
    "h1-k128": ("h1-k128.parquet",),
    "w1-disjoint": ("w1.parquet",),
    "w1-strict": ("w1.parquet",),
}

E2E_NORAG_FILES = {
    "np500-table": ("np500-table-k64-norag.parquet",),
    "np500-table_perm": ("np500-table_perm-k64-norag.parquet",),
    "h1-k128": ("h1-k128-norag.parquet",),
    "w1-disjoint": ("w1-norag.parquet",),
    "w1-strict": ("w1-norag.parquet",),
}


@dataclass(frozen=True)
class Stage2Panel:
    name: str
    queries: pl.DataFrame
    rows: pl.DataFrame           # Native K128 / K64 rows, sorted by ("qid", "ik14")
    shelf: pl.DataFrame | None   # Full W1 shelf (sorted by ("qid", "ik14")) or None
    provenance: dict[str, str]


def _pick_file(base: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = base / rel
        if p.is_file():
            return p
    return None


def _attach_curated_flags(df: pl.DataFrame, data: Path) -> pl.DataFrame:
    cf = pl.read_parquet(data / CURATED_FLAGS)
    drop_existing = [c for c in cf.columns if c != "ik14" and c in df.columns]
    if drop_existing:
        df = df.drop(drop_existing)
    return df.join(cf, on="ik14", how="left", validate="m:1").with_columns(
        pl.col("in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas").fill_null(False)
    )


def _attach_e2e(
    rows: pl.DataFrame,
    queries: pl.DataFrame,
    lane: str,
    e2e_dir: Path | None,
) -> tuple[pl.DataFrame, str]:
    is_np = lane.startswith("np500-")
    keys = DRAW if is_np else MODEL_ROW
    if e2e_dir is None:
        # Use panel's built-in e2e / e2e_norag columns.
        exprs = [pl.col("e2e").cast(pl.Float64).alias("e2e_rag")]
        if "e2e_norag" in rows.columns:
            exprs.append(pl.col("e2e_norag").cast(pl.Float64).alias("e2e_norag"))
        else:
            exprs.append(
                (pl.col("e2e").cast(pl.Float64) if is_np else pl.lit(None, pl.Float64)).alias("e2e_norag")
            )
        exprs.append(pl.lit(None, pl.Float64).alias("e2e_p_absent"))
        return rows.with_columns(exprs), "built-in"

    p_rag = _pick_file(e2e_dir, E2E_FILES[lane])
    if p_rag is None:
        raise FileNotFoundError(f"Missing E2E parquet in {e2e_dir} for {lane}")
    src = pl.read_parquet(p_rag)
    keep = rows.select(*keys)
    sel = [pl.col("score").cast(pl.Float64).alias("e2e_rag")]
    if "p_absent" in src.columns:
        sel.append(pl.col("p_absent").cast(pl.Float64).alias("e2e_p_absent"))
    else:
        sel.append(pl.lit(None, pl.Float64).alias("e2e_p_absent"))
    upd = src.select(*keys, *sel).unique(subset=keys).join(keep, on=keys, how="semi")
    _require_same(keep, upd, keys, f"{lane} E2E rag ({p_rag})")
    drop_c = [c for c in ("e2e_rag", "e2e_p_absent") if c in rows.columns]
    rows = rows.drop(drop_c).join(upd, on=keys, validate="1:1")

    p_norag = _pick_file(e2e_dir, E2E_NORAG_FILES[lane])
    if p_norag is not None:
        src_nr = pl.read_parquet(p_norag)
        upd_nr = src_nr.select(*keys, pl.col("score").cast(pl.Float64).alias("e2e_norag")).unique(subset=keys).join(
            keep, on=keys, how="semi"
        )
        _require_same(keep, upd_nr, keys, f"{lane} E2E norag ({p_norag})")
        if "e2e_norag" in rows.columns:
            rows = rows.drop("e2e_norag")
        rows = rows.join(upd_nr, on=keys, validate="1:1")
        desc = f"{p_rag.name} + {p_norag.name}"
    else:
        if "e2e_norag" in rows.columns:
            rows = rows.drop("e2e_norag")
        # On NP500 table/perm and H1 (0 library hits), there is no separate norag parquet; e2e_rag IS library-free.
        is_nolib = is_np or lane == "h1-k128"
        rows = rows.with_columns(
            (pl.col("e2e_rag") if is_nolib else pl.lit(None, pl.Float64)).alias("e2e_norag")
        )
        desc = f"{p_rag.name} (norag={'same' if is_nolib else 'none'})"
    return rows, f"{e2e_dir} [{desc}]"


def _attach_forward(
    rows: pl.DataFrame,
    lane: str,
    fwd_dir: Path | None,
) -> tuple[pl.DataFrame, str]:
    is_np = lane.startswith("np500-")
    keys = DRAW if is_np else MODEL_ROW
    if fwd_dir is None:
        return rows.with_columns(
            pl.col("forward").cast(pl.Float64).alias("fwd_ll"),
            pl.col("forward_explained").cast(pl.Float64).alias("fwd_explained"),
        ), "built-in"

    p = _pick_file(fwd_dir, FWD_FILES[lane])
    if p is None:
        raise FileNotFoundError(f"Missing Forward parquet in {fwd_dir} for {lane}")
    src = pl.read_parquet(p)
    keep = rows.select(*keys)
    sel = [pl.col("forward_v3_ll").cast(pl.Float64).alias("fwd_ll")]
    if "mean_explained" in src.columns:
        sel.append(pl.col("mean_explained").cast(pl.Float64).alias("fwd_explained"))
    else:
        sel.append(pl.lit(None, pl.Float64).alias("fwd_explained"))
    upd = src.select(*keys, *sel).join(keep, on=keys, how="semi")
    _require_same(keep, upd, keys, f"{lane} Forward ({p})")
    drop_c = [c for c in ("fwd_ll", "fwd_explained") if c in rows.columns]
    rows = rows.drop(drop_c).join(upd, on=keys, validate="1:1")
    return rows, str(p)


def _attach_treecross(
    rows: pl.DataFrame,
    queries: pl.DataFrame,
    lane: str,
    tc_dir: Path | None,
) -> tuple[pl.DataFrame, str]:
    is_np = lane.startswith("np500-")
    keys = DRAW if is_np else MODEL_ROW
    if tc_dir is None:
        return rows.with_columns(
            pl.col("treecross").cast(pl.Float64).alias("tc_norag"),
            pl.lit(None, pl.Float64).alias("tc_rag"),
            pl.col("treecross_bi").cast(pl.Float64).alias("tc_bi"),
        ), "built-in"

    p = _pick_file(tc_dir, TC_FILES[lane])
    if p is None:
        raise FileNotFoundError(f"Missing TreeCross parquet in {tc_dir} for {lane}")
    src = pl.read_parquet(p)
    if not is_np and "bag_id" in src.columns:
        src = src.join(queries.select("bag_id"), on="bag_id", how="semi")
    keep = rows.select(*keys)
    sel = [
        pl.col("tc_score").cast(pl.Float64).alias("tc_norag"),
        pl.col("tc_bi").cast(pl.Float64).alias("tc_bi"),
    ]
    if "tc_rag_score" in src.columns:
        sel.append(pl.col("tc_rag_score").cast(pl.Float64).alias("tc_rag"))
    else:
        sel.append(pl.lit(None, pl.Float64).alias("tc_rag"))
    upd = src.select(*keys, *sel).join(keep, on=keys, how="semi")
    _require_same(keep, upd, keys, f"{lane} TreeCross ({p})")
    drop_c = [c for c in ("tc_norag", "tc_rag", "tc_bi") if c in rows.columns]
    rows = rows.drop(drop_c).join(upd, on=keys, validate="1:1")
    return rows, str(p)


def _attach_writer_override(
    rows: pl.DataFrame,
    lane: str,
    writer_dir: Path | None,
) -> tuple[pl.DataFrame, str]:
    if writer_dir is None:
        exprs = []
        if "writer" not in rows.columns:
            exprs.append(pl.lit(None, pl.Float64).alias("writer"))
        if "writer_pmi" not in rows.columns:
            exprs.append(pl.lit(None, pl.Float64).alias("writer_pmi"))
        return (rows.with_columns(exprs) if exprs else rows), "built-in (analog_v4_24k)"

    # Flexible loader for analog_v5_24k / future writer releases.
    lane_candidates = {
        "np500-table": ("blind/np500_db.parquet", "analog_mixed/np500_db.parquet", "np500-table.parquet"),
        "np500-table_perm": ("blind/np500_db.parquet", "analog_mixed/np500_db.parquet", "np500-table_perm.parquet"),
        "h1-k128": ("analog_mixed/h1.parquet", "h1.parquet", "h1-k128.parquet"),
        "w1-disjoint": ("analog_mixed/w1_all_q.parquet", "w1_all_q.parquet", "w1.parquet"),
        "w1-strict": ("analog_mixed/w1_all_q.parquet", "w1_all_q.parquet", "w1.parquet"),
    }
    p = _pick_file(writer_dir, lane_candidates[lane])
    if p is None:
        raise FileNotFoundError(f"Missing Writer parquet in {writer_dir} for {lane}")
    src = pl.read_parquet(p)
    keep = rows.select(*DRAW)
    if lane == "np500-table_perm" and "writer_perm" in src.columns:
        w_col = "writer_perm"
    elif "writer_canon" in src.columns:
        w_col = "writer_canon"
    elif "q" in src.columns:
        w_col = "q"
    else:
        w_col = "writer"
    sel = [pl.col(w_col).cast(pl.Float64).alias("writer")]
    if "writer_pmi" in src.columns:
        sel.append(pl.col("writer_pmi").cast(pl.Float64).alias("writer_pmi"))
    elif "writer_prior" in src.columns:
        sel.append((pl.col(w_col).cast(pl.Float64) - pl.col("writer_prior").cast(pl.Float64)).alias("writer_pmi"))
    else:
        sel.append(pl.lit(None, pl.Float64).alias("writer_pmi"))
    upd = src.select(*DRAW, *sel).unique(subset=DRAW).join(keep, on=DRAW, how="semi")
    drop_c = [c for c in ("writer", "writer_pmi") if c in rows.columns]
    rows = rows.drop(drop_c).join(upd, on=DRAW, how="left", validate="1:1")
    return rows, str(p)


def _attach_writer_v5(
    rows: pl.DataFrame,
    lane: str,
    writer_v5_dir: Path | None,
) -> tuple[pl.DataFrame, str]:
    """Attach orthogonal analog_v5_24k writer channels (canonical + PMI) alongside v4_24k."""
    if writer_v5_dir is None:
        return rows.with_columns(
            pl.lit(None, pl.Float64).alias("writer_v5"),
            pl.lit(None, pl.Float64).alias("writer_v5_pmi"),
        ), "disabled"
    lane_candidates = {
        "np500-table": ("blind/np500_db.parquet", "analog_mixed/np500_db.parquet"),
        "np500-table_perm": ("blind/np500_db.parquet", "analog_mixed/np500_db.parquet"),
        "h1-k128": ("analog_mixed/h1.parquet", "h1.parquet"),
        "w1-disjoint": ("analog_mixed/w1_all_q.parquet", "w1_all_q.parquet"),
        "w1-strict": ("analog_mixed/w1_all_q.parquet", "w1_all_q.parquet"),
    }
    p = _pick_file(writer_v5_dir, lane_candidates[lane])
    if p is None:
        return rows.with_columns(
            pl.lit(None, pl.Float64).alias("writer_v5"),
            pl.lit(None, pl.Float64).alias("writer_v5_pmi"),
        ), f"missing in {writer_v5_dir}"
    src = pl.read_parquet(p)
    keep = rows.select(*DRAW)
    if lane == "np500-table_perm" and "writer_perm" in src.columns:
        w_col = "writer_perm"
    elif "writer_canon" in src.columns:
        w_col = "writer_canon"
    elif "q" in src.columns:
        w_col = "q"
    else:
        w_col = "writer"
    sel = [pl.col(w_col).cast(pl.Float64).alias("writer_v5")]
    if lane == "np500-table_perm" and "writer_perm" in src.columns and "writer_prior" in src.columns:
        sel.append((pl.col("writer_perm").cast(pl.Float64) - pl.col("writer_prior").cast(pl.Float64)).alias("writer_v5_pmi"))
    elif "writer_pmi" in src.columns:
        sel.append(pl.col("writer_pmi").cast(pl.Float64).alias("writer_v5_pmi"))
    elif "writer_prior" in src.columns:
        sel.append((pl.col(w_col).cast(pl.Float64) - pl.col("writer_prior").cast(pl.Float64)).alias("writer_v5_pmi"))
    else:
        sel.append(pl.lit(None, pl.Float64).alias("writer_v5_pmi"))
    upd = src.select(*DRAW, *sel).unique(subset=DRAW).join(keep, on=DRAW, how="semi")
    drop_c = [c for c in ("writer_v5", "writer_v5_pmi") if c in rows.columns]
    rows = rows.drop(drop_c).join(upd, on=DRAW, how="left", validate="1:1")
    return rows, str(p)


def _decorate_w1_shelf(
    shelf: pl.DataFrame,
    native_rows: pl.DataFrame,
    data: Path,
    writer_dir: Path | None,
    writer_v5_dir: Path | None,
) -> pl.DataFrame:
    """Build complete W1 shelf with K128 4-engine scores, full-shelf Writer, DB metadata, and Stage-1 signals."""
    # Join cands_base metadata + S1 signals (exact 1:1 on DRAW).
    cb_cols = [*DRAW, *META_COLS, *S1_MAP.keys()]
    cb = (
        pl.scan_parquet(data / CANDS_BASE)
        .select(cb_cols)
        .join(shelf.select(*DRAW).lazy(), on=DRAW, how="semi")
        .collect(engine="streaming")
        .rename(S1_MAP)
    )
    _require_same(shelf, cb, DRAW, "W1 shelf cands_base metadata")
    out = shelf.join(cb, on=DRAW, validate="1:1")
    out = _attach_curated_flags(out, data)

    # Full-shelf Writer (analog_v4_24k or overridden writer_dir).
    w_path = (
        _pick_file(writer_dir, ("analog_mixed/w1_all_q.parquet", "w1_all_q.parquet", "w1.parquet"))
        if writer_dir is not None
        else data / WRITER_W1_ALL
    )
    if w_path is None:
        raise FileNotFoundError(f"No W1 full-shelf writer file in {writer_dir}")
    w_src = pl.read_parquet(w_path)
    w_col = "q" if "q" in w_src.columns else ("writer_canon" if "writer_canon" in w_src.columns else "writer")
    w_sel = [pl.col(w_col).cast(pl.Float64).alias("writer")]
    if "writer_pmi" in w_src.columns:
        w_sel.append(pl.col("writer_pmi").cast(pl.Float64).alias("writer_pmi"))
    else:
        w_sel.append(pl.lit(None, pl.Float64).alias("writer_pmi"))
    w_shelf = w_src.select(*DRAW, *w_sel).join(out.select(*DRAW), on=DRAW, how="semi")
    _require_same(out, w_shelf, DRAW, "W1 shelf writer")
    drop_w = [c for c in ("writer", "writer_pmi") if c in out.columns]
    out = out.drop(drop_w).join(w_shelf, on=DRAW, validate="1:1")
    out, _ = _attach_writer_v5(out, "w1-disjoint", writer_v5_dir)

    # Join native K128 neural engine scores + two_cut_hit onto shelf, marking in_k128 = 1/0.
    neural_cols = [
        "e2e_rag",
        "e2e_norag",
        "e2e_p_absent",
        "fwd_ll",
        "fwd_explained",
        "tc_norag",
        "tc_rag",
        "tc_bi",
        "two_cut_hit",
    ]
    avail_neural = [c for c in neural_cols if c in native_rows.columns]
    nat_join = native_rows.select(*DRAW, *avail_neural).with_columns(pl.lit(1.0).alias("in_k128"))
    drop_n = [c for c in (*avail_neural, "in_k128") if c in out.columns]
    out = out.drop(drop_n).join(nat_join, on=DRAW, how="left", validate="1:1").with_columns(
        pl.col("in_k128").fill_null(0.0)
    )
    return out.sort("qid", "ik14")


def _load_ranker_oof_at_300(data: Path, arm_name: str, expected_len: int) -> np.ndarray:
    """Read the canonical round-300 OOF vector from an archived ranker_20261121 ladder."""
    base = data / RANKER_DIR / "arms" / arm_name
    fit = json.loads((base / "fit.json").read_text())
    ladder = fit["ladder"]
    pred = np.load(base / "oof.npy", mmap_mode="r", allow_pickle=False)
    if pred.shape != (len(ladder), expected_len):
        raise ValueError(f"{arm_name} OOF shape {pred.shape} != ({len(ladder)}, {expected_len})")
    return np.asarray(pred[ladder.index(300)], dtype=np.float64)


def _attach_nopop_baseline(df: pl.DataFrame, data: Path) -> pl.DataFrame:
    """Attach archived legacy nopop and nopop_2q OOF baselines onto W1 rows/shelf."""
    host = pl.read_parquet(data / RANKER_DIR / "rows_full.parquet", columns=["qid", "ik14", "formula"])
    oof = _load_ranker_oof_at_300(data, "e-m1-nopop-r300:mk", len(host))
    c2_q = pl.read_parquet(data / CANDS_BASE, columns=["qid", "ik14", "c2_q"])
    if not host.select("qid", "ik14").equals(c2_q.select("qid", "ik14")):
        raise ValueError("cands_base row order differs from ranker_20261121 rows_full")
    full_host = host.with_columns(pl.Series("nopop", oof), c2_q["c2_q"])
    nopop_2q = apply_2q(full_host, "nopop", "c2_q", "nopop_2q")
    nopop_df = host.select("qid", "ik14").with_columns(pl.Series("nopop", oof), nopop_2q).join(
        df.select(*DRAW), on=DRAW, how="semi"
    )
    _require_same(df, nopop_df, DRAW, "W1 legacy nopop OOF")
    return df.drop([c for c in ("nopop", "nopop_2q") if c in df.columns]).join(nopop_df, on=DRAW, validate="1:1")


def _build_w1_strict(
    data: Path,
    disjoint: Stage2Panel,
    w1_spectra: Path,
    *,
    e2e_dir: Path | None,
    fwd_dir: Path | None,
    tc_dir: Path | None,
    writer_dir: Path | None,
    writer_v5_dir: Path | None,
) -> Stage2Panel:
    """Build copy-guarded W1 strict_2736 panel (both K128 native and full ~1.36M shelf)."""
    w1a = w1_inputs.load(data, include_v3=False)
    queries = w1a.queries.filter("guarded").sort("qid")
    keep_q = queries.select("qid")

    # Attach exact acquisition physics using the same signed W1 acquisition store.
    acq_cols = [
        "physical_neutral_mass",
        "ce_present",
        "has_negative",
        "has_na",
        "has_cl",
        "n_scans",
        "median_peaks",
    ]
    bags_raw = pl.read_parquet(data / "tmp/iso_unified_20261124/eval/w1/bags.parquet", columns=["qid", "spectra"]).join(
        keep_q, on="qid", how="semi"
    )
    queries = queries.join(bags_raw, on="qid", validate="1:1")
    acq_tape = SimpleNamespace(
        queries=queries.select("qid", "spectra").with_columns(
            pl.lit(None, pl.String).alias("truth_formula"),
            pl.lit(None, pl.Float64).alias("mass"),
        ),
        spectra=w1_spectra,
    )
    phys, _, _ = acquisitions(acq_tape)
    phys = phys.drop("neutral_mass", "heavy").with_columns(ce_present=pl.col("n_ce_scans") > 0)
    queries = queries.drop([c for c in acq_cols if c in queries.columns]).join(
        phys.select("qid", *acq_cols), on="qid", validate="1:1"
    )

    # K128 native rows for all 2,736 guarded queries.
    native = w1a.rows.join(keep_q, on="qid", how="semi").sort("qid", "ik14")
    native, p_e2e = _attach_e2e(native, queries, "w1-strict", e2e_dir)
    native, p_fwd = _attach_forward(native, "w1-strict", fwd_dir)
    native, p_tc = _attach_treecross(native, queries, "w1-strict", tc_dir)
    # Writer canonical (full W1).
    native, p_wr = _attach_writer_override(native, "w1-strict", writer_dir)
    if writer_dir is None:
        w_all = pl.read_parquet(data / WRITER_W1_ALL).rename({"q": "writer"}).join(
            native.select(*DRAW), on=DRAW, how="semi"
        )
        _require_same(native, w_all, DRAW, "W1 strict native writer")
        native = native.drop("writer").join(w_all, on=DRAW, validate="1:1")
    native, p_wr5 = _attach_writer_v5(native, "w1-strict", writer_v5_dir)

    # Join cands_base metadata + S1 signals + curated_flags onto native.
    cb_cols = [*DRAW, *META_COLS, *S1_MAP.keys()]
    cb_nat = (
        pl.scan_parquet(data / CANDS_BASE)
        .select(cb_cols)
        .join(native.select(*DRAW).lazy(), on=DRAW, how="semi")
        .collect(engine="streaming")
        .rename(S1_MAP)
    )
    _require_same(native, cb_nat, DRAW, "W1 strict native cands_base")
    native = _attach_curated_flags(native.join(cb_nat, on=DRAW, validate="1:1"), data)
    # Attach two_cut_hit where available (from disjoint; NaN for the 1,023 donor-overlap queries).
    if "two_cut_hit" in disjoint.rows.columns:
        tc_hit = disjoint.rows.select(*DRAW, "two_cut_hit")
        native = native.join(tc_hit, on=DRAW, how="left", validate="1:1")
    else:
        native = native.with_columns(pl.lit(None, pl.Float64).alias("two_cut_hit"))

    q_sum = native.group_by("qid").agg(
        max_two_cut_hit=pl.col("two_cut_hit").max(),
        max_forward_explained=pl.when(pl.col("fwd_explained").is_finite()).then("fwd_explained").max(),
    )
    queries = queries.join(q_sum, on="qid", how="left", validate="1:1").sort("qid")
    # Add cell label matching w1-disjoint conventions (pub_C2 / np_C2 / etc.).
    if "cls" in queries.columns and "pool" in queries.columns:
        queries = queries.with_columns(
            cell=pl.concat_str([pl.col("pool"), pl.lit("_"), pl.col("cls")]),
            is_disjoint=~pl.col("any_candidate_identity_donor"),
        )

    # Full shelf (~1.36M rows) for W1 strict_2736 from ranker rows_full + OOF baselines at round 300.
    host = pl.read_parquet(
        data / RANKER_DIR / "rows_full.parquet",
        columns=["qid", "ik14", "mkey", "formula", "is_true"],
    ).rename({"mkey": "key"}).with_columns(pl.col("key").cast(pl.String))
    full_oof = _load_ranker_oof_at_300(data, "e-m1:mk", len(host))
    nopop_oof = _load_ranker_oof_at_300(data, "e-m1-nopop-r300:mk", len(host))
    noprov_oof = _load_ranker_oof_at_300(data, "e-m1-noprov:mk", len(host))
    c2_q = pl.read_parquet(data / CANDS_BASE, columns=["qid", "ik14", "c2_q"])
    if not host.select("qid", "ik14").equals(c2_q.select("qid", "ik14")):
        raise ValueError("cands_base row order differs from ranker_20261121 rows_full")
    shelf_all = host.with_columns(
        pl.Series("full", full_oof),
        pl.Series("nopop", nopop_oof),
        pl.Series("noprov", noprov_oof),
        c2_q["c2_q"],
    )
    shelf_all = shelf_all.with_columns(
        apply_2q(shelf_all, "full", "c2_q", "full_2q"),
        apply_2q(shelf_all, "nopop", "c2_q", "nopop_2q"),
        apply_2q(shelf_all, "noprov", "c2_q", "noprov_2q"),
    ).drop("c2_q")
    shelf_base = shelf_all.join(keep_q, on="qid", how="semi").sort("qid", "ik14")
    shelf = _decorate_w1_shelf(shelf_base, native, data, writer_dir, writer_v5_dir)
    return Stage2Panel(
        name="w1-strict",
        queries=queries,
        rows=native.sort("qid", "ik14"),
        shelf=shelf,
        provenance={"e2e": p_e2e, "fwd": p_fwd, "tc": p_tc, "writer": p_wr, "writer_v5": p_wr5},
    )


def load_panels(
    data: Path,
    *,
    e2e_dir: Path | None = None,
    fwd_dir: Path | None = None,
    tc_dir: Path | None = None,
    writer_dir: Path | None = None,
    writer_v5_dir: Path | None = None,
    include_w1_strict: bool = True,
) -> dict[str, Stage2Panel]:
    """Load all panels with decoupled 4-engine channels, DB metadata, and verified row alignment."""
    data = data.resolve()
    raw = {p.name: p for p in regime_inputs.panels(data)}

    # Load NP500 DB metadata once (shared across np500-table and np500-table_perm).
    np_iks = raw["np500-table"].rows.select("ik14").unique()
    np_db_cols = [
        "ik14",
        "in_pubchem",
        "in_coconut",
        "in_lotus",
        "pc_n_cids",
        "pc_literature",
        "pc_patents",
        "pc_synonyms",
        "pc_sids",
        "np_likeness",
        "coconut_organisms",
        "lotus_organisms",
    ]
    np_meta = (
        pl.scan_parquet(data / STRUCTURES_DB)
        .select(np_db_cols)
        .join(np_iks.lazy(), on="ik14", how="semi")
        .collect(engine="streaming")
        .unique(subset=["ik14"])
        .with_columns(
            pl.lit(False).alias("in_library"),
            pl.lit(False).alias("generated"),
            pl.lit(0).alias("n_routes"),
        )
    )

    out: dict[str, Stage2Panel] = {}
    for name in ("np500-table", "np500-table_perm", "w1-disjoint", "h1-k128"):
        p = raw[name]
        queries = p.queries.sort("qid")
        rows = p.rows.sort("qid", "ik14")
        rows, p_e2e = _attach_e2e(rows, queries, name, e2e_dir)
        rows, p_fwd = _attach_forward(rows, name, fwd_dir)
        rows, p_tc = _attach_treecross(rows, queries, name, tc_dir)
        rows, p_wr = _attach_writer_override(rows, name, writer_dir)
        rows, p_wr5 = _attach_writer_v5(rows, name, writer_v5_dir)

        # Refresh max_forward_explained after Forward substitution.
        if "fwd_explained" in rows.columns:
            mfe = rows.group_by("qid").agg(
                max_forward_explained=pl.when(pl.col("fwd_explained").is_finite()).then("fwd_explained").max()
            )
            queries = queries.drop([c for c in ("max_forward_explained",) if c in queries.columns]).join(
                mfe, on="qid", how="left", validate="1:1"
            )

        shelf: pl.DataFrame | None = None
        if name.startswith("np500-"):
            rows = rows.join(np_meta, on="ik14", how="left", validate="m:1")
            rows = _attach_curated_flags(rows, data)
        elif name == "h1-k128":
            h1_cols = [*DRAW, *META_COLS, *S1_MAP.keys()]
            h1_meta = (
                pl.read_parquet(data / H1_STAGE2_META, columns=h1_cols)
                .join(rows.select(*DRAW), on=DRAW, how="semi")
                .rename(S1_MAP)
            )
            _require_same(rows, h1_meta, DRAW, "H1 3308800-0 metadata")
            rows = _attach_curated_flags(rows.join(h1_meta, on=DRAW, validate="1:1"), data)
        elif name == "w1-disjoint":
            cb_cols = [*DRAW, *META_COLS, *S1_MAP.keys()]
            cb_nat = (
                pl.scan_parquet(data / CANDS_BASE)
                .select(cb_cols)
                .join(rows.select(*DRAW).lazy(), on=DRAW, how="semi")
                .collect(engine="streaming")
                .rename(S1_MAP)
            )
            _require_same(rows, cb_nat, DRAW, "W1 disjoint native cands_base")
            rows = _attach_curated_flags(rows.join(cb_nat, on=DRAW, validate="1:1"), data)
            rows = _attach_nopop_baseline(rows, data)
            if p.shelf is not None:
                shelf = _decorate_w1_shelf(p.shelf.sort("qid", "ik14"), rows, data, writer_dir, writer_v5_dir)
                shelf = _attach_nopop_baseline(shelf, data)

        out[name] = Stage2Panel(
            name=name,
            queries=queries.sort("qid"),
            rows=rows.sort("qid", "ik14"),
            shelf=shelf,
            provenance={"e2e": p_e2e, "fwd": p_fwd, "tc": p_tc, "writer": p_wr, "writer_v5": p_wr5},
        )

    if include_w1_strict:
        out["w1-strict"] = _build_w1_strict(
            data,
            out["w1-disjoint"],
            raw["w1-disjoint"].spectra,
            e2e_dir=e2e_dir,
            fwd_dir=fwd_dir,
            tc_dir=tc_dir,
            writer_dir=writer_dir,
            writer_v5_dir=writer_v5_dir,
        )
    return out
