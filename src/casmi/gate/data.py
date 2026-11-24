"""Serving-time evidence for the write gate, aligned to the bench's development rows.

Items are the rows the archived .510 release ordered (finite `release`, a competition key): catalogue rows (W1's
shortlist after c2 fusion) and the writer's admitted structures. Evidence comes from the bench pack and the frozen
evaluation manifest it was built from (`data/eval_lists/v1/rows.parquet`): listed rows join on (query, pool row),
writes on (query, drawing). Nothing here reads the truth except `Items.cat_y`, `Items.w_y` and the fold key.

Query evidence is grouped so that variants can drop a whole family (`GROUPS`); `membership` holds every
catalogue-membership and popularity field, the shortcut the internal panels' selection rewards.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.bench import Bench

MANIFEST = Path("eval_lists/v1/rows.parquet")
FOLDS = 5

# Query evidence, by family. Each name is a column of `query_evidence`.
GROUPS: dict[str, tuple[str, ...]] = {
    "catalogue": ("c_s1", "c_gap12", "c_gap15", "c_mass25", "c_stage1_top", "c_log_n", "c_formulas25", "c_formula_gap"),
    "writer": ("w_gap_best", "w_cat_top_vs_best", "w_q_atom", "w_sampled1", "w_sampled12", "w_log_distinct",
               "w_top_listed", "w_listed10", "w_log_admitted", "w_pmi_best"),
    "spectrum": ("s_scans", "s_log_mz", "s_heavy"),
    # Database membership, popularity and retrieval provenance (an edit product or a guided retrieval is a row the
    # databases lack: `generated`/`guided` are near-proxies of PubChem membership).
    "membership": ("m_coconut_top", "m_lotus_top", "m_pubchem_top", "m_library_top", "m_literature_top",
                   "m_patents_top", "m_synonyms_top", "m_np5", "m_pubchem5", "c_generated_top", "c_guided_top",
                   "c_generated5"),
}
# Write item features. Admitted writes are unlisted and almost never W1 pool members (2 of 124,066), so a write
# carries no catalogue-membership evidence of its own.
WRITE_FEATURES = ("q_gap", "sampled_gap", "log_w_rank", "pmi", "q_missing")
CAT_FEATURES = ("s_gap", "log_rank")  # bounded monotone: score gap up, depth down


def heavy_atoms(formula: str | None) -> float:
    if not formula:
        return np.nan
    return float(sum(int(n or 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula) if el != "H"))


@dataclass(frozen=True)
class Items:
    """Evidence in bench row order. `row` maps each item to its bench row; queries follow `queries`."""

    queries: pl.DataFrame  # query_id, truth_formula, panel (pub/np/e180), cls, stratum, fold
    cat_row: np.ndarray
    cat_q: np.ndarray
    cat_x: np.ndarray
    cat_y: np.ndarray
    w_row: np.ndarray
    w_q: np.ndarray
    w_x: np.ndarray  # WRITE_FEATURES
    w_y: np.ndarray
    h: pl.DataFrame  # every column of GROUPS


def load(bench: Bench, data: Path) -> Items:
    rows = bench.rows
    nq = len(bench.queries)
    qi = np.repeat(np.arange(nq), np.diff(bench.query_off)).astype(np.int64)
    truth = np.asarray(bench.queries["truth_key"].fill_null("").to_numpy(), dtype="S14")
    keep = np.isfinite(rows["release"]) & (rows["key"] != b"")
    frame = pl.DataFrame({
        "bench_row": np.arange(len(qi)), "qid": qi, "written": rows["written"], "prow": rows["pool_row"],
        "drawing_id": rows["drawing_id"], "release": rows["release"], "stage1": rows["stage1"],
        "s": rows["stage2_q"], "q": rows["q"], "y": (rows["key"] == truth[qi]) & keep,
    }).filter(pl.Series(keep))

    manifest = pl.scan_parquet(data / MANIFEST)
    listed = (manifest.filter(pl.col("source") == "listed")
              .select("qid", "prow", "formula", "generated", "guided", "in_coconut", "in_lotus", "in_pubchem",
                      "in_library", "pc_literature", "pc_patents", "pc_synonyms")
              .with_columns(pl.col("qid").cast(pl.Int64)).collect())
    written = (manifest.filter(pl.col("source") == "written")
               .select("qid", "drawing_id", "w_rank", "sampled", "distinct", "q_prior", "listed", "admitted50")
               .with_columns(pl.col("qid").cast(pl.Int64)).collect())

    cat = (frame.filter(~pl.col("written"))
           .join(listed, on=["qid", "prow"], how="left", validate="1:1", maintain_order="left")
           .sort("qid", "release", descending=[False, True])
           .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"), s1=pl.col("s").first().over("qid")))
    if cat["formula"].null_count():
        raise ValueError("listed bench rows missing from the manifest")
    cat = cat.with_columns(s_gap=pl.col("s") - pl.col("s1"), log_rank=pl.col("rank").cast(pl.Float64).log())

    w = (frame.filter(pl.col("written"))
         .join(written.filter(pl.col("admitted50")), on=["qid", "drawing_id"], how="left", validate="1:1",
               maintain_order="left"))
    if w["w_rank"].null_count():
        raise ValueError("written bench rows missing from the manifest's admitted writes")
    q_floor = pl.col("q").min().over("qid") - 1.0
    w = w.sort("qid", "w_rank").with_columns(
        q_missing=pl.col("q").is_nan().cast(pl.Float64),
        q=pl.when(pl.col("q").is_nan()).then(None).otherwise(pl.col("q")),
    ).with_columns(q=pl.col("q").fill_null(q_floor).fill_null(-60.0)).with_columns(
        q_gap=pl.col("q") - pl.col("q").max().over("qid"),
        sampled_gap=pl.col("sampled") - pl.col("sampled").max().over("qid"),
        log_w_rank=pl.col("w_rank").cast(pl.Float64).log(),
        pmi=(pl.col("q") - pl.col("q_prior")).fill_null(0.0).fill_nan(0.0),
    )

    h = query_evidence(bench, cat, w, written, nq)
    # Evaluation metadata, used only to split and to report: never evidence.
    meta = bench.queries.select("query_id", "truth_formula", panel="pool", cls="cls", stratum="stratum")
    folds = [zlib.crc32(f.encode()) % FOLDS for f in bench.queries["truth_formula"].fill_null("").to_list()]
    return Items(
        queries=meta.with_columns(fold=pl.Series(folds, dtype=pl.Int8)),
        cat_row=cat["bench_row"].to_numpy(), cat_q=cat["qid"].to_numpy(),
        cat_x=cat.select(CAT_FEATURES).to_numpy(), cat_y=cat["y"].to_numpy(),
        w_row=w["bench_row"].to_numpy(), w_q=w["qid"].to_numpy(),
        w_x=w.select(WRITE_FEATURES).to_numpy(), w_y=w["y"].to_numpy(), h=h,
    )


def query_evidence(bench: Bench, cat: pl.DataFrame, w: pl.DataFrame, written: pl.DataFrame, nq: int) -> pl.DataFrame:
    """One row per bench query of the `GROUPS` columns; a missing channel takes its neutral value plus nothing else
    (a query without writes has no write items, so the write offset never acts on it)."""
    top = pl.col("rank") == 1
    head = cat.group_by("qid").agg(
        c_s1=pl.col("s").first(),
        c_gap12=pl.col("s").first() - pl.col("s").get(1, null_on_oob=True).fill_null(pl.col("s").first() - 10.0),
        c_gap15=pl.col("s").first() - pl.col("s").head(5).last(),
        c_mass25=(pl.col("s_gap").head(25).exp().sum()).log(),
        c_stage1_top=pl.col("stage1").max(),
        c_log_n=pl.len().cast(pl.Float64).log(),
        c_formulas25=pl.col("formula").head(25).n_unique().cast(pl.Float64),
        c_formula_gap=(pl.col("s").first() - pl.col("s").filter(pl.col("formula") != pl.col("formula").first()).max())
        .fill_null(10.0).clip(upper_bound=10.0),
        c_generated_top=pl.col("generated").filter(top).first().cast(pl.Float64),
        c_guided_top=pl.col("guided").filter(top).first().cast(pl.Float64),
        c_generated5=pl.col("generated").head(5).cast(pl.Float64).mean(),
        q_cat_top=pl.col("q").filter(top).first(), q_cat_best=pl.col("q").filter(pl.col("q").is_not_nan()).max(),
        top_formula=pl.col("formula").first(),
        m_coconut_top=pl.col("in_coconut").filter(top).first().cast(pl.Float64),
        m_lotus_top=pl.col("in_lotus").filter(top).first().cast(pl.Float64),
        m_pubchem_top=pl.col("in_pubchem").filter(top).first().cast(pl.Float64),
        m_library_top=pl.col("in_library").filter(top).first().cast(pl.Float64),
        m_literature_top=pl.col("pc_literature").filter(top).first().cast(pl.Float64).log1p(),
        m_patents_top=pl.col("pc_patents").filter(top).first().cast(pl.Float64).log1p(),
        m_synonyms_top=pl.col("pc_synonyms").filter(top).first().cast(pl.Float64).log1p(),
        m_np5=(pl.col("in_coconut") | pl.col("in_lotus")).head(5).cast(pl.Float64).mean(),
        m_pubchem5=pl.col("in_pubchem").head(5).cast(pl.Float64).mean(),
    )
    writes = w.group_by("qid").agg(
        w_q_best=pl.col("q").filter(pl.col("q_missing") == 0).max(),
        w_pmi_best=pl.col("pmi").sort_by("q", descending=True).first(),
        w_log_admitted=pl.len().cast(pl.Float64).log1p(),
    )
    # The writer's whole sample, including structures that are shortlist rows (not admitted).
    sample = written.sort("qid", "w_rank").group_by("qid").agg(
        w_sampled1=pl.col("sampled").first(),
        w_sampled12=pl.col("sampled").first() - pl.col("sampled").get(1, null_on_oob=True),
        w_log_distinct=pl.col("distinct").first().cast(pl.Float64).log(),
        w_top_listed=pl.col("listed").first().cast(pl.Float64),
        w_listed10=pl.col("listed").head(10).cast(pl.Float64).mean(),
    )
    scans = bench.scan_meta.with_columns(qid=pl.Series(
        np.repeat(np.arange(nq), np.diff(bench.scan_off)).astype(np.int64)))
    spectrum = scans.group_by("qid").agg(s_scans=pl.len().cast(pl.Float64), s_log_mz=pl.col("precursor_mz").median().log())
    h = (pl.DataFrame({"qid": np.arange(nq, dtype=np.int64)})
         .join(head, on="qid", how="left").join(writes, on="qid", how="left").join(sample, on="qid", how="left")
         .join(spectrum, on="qid", how="left").sort("qid"))
    h = h.with_columns(
        s_heavy=pl.col("top_formula").map_elements(heavy_atoms, return_dtype=pl.Float64),
        w_gap_best=(pl.col("w_q_best") - pl.col("q_cat_best")),
        w_cat_top_vs_best=(pl.col("q_cat_top") - pl.col("q_cat_best")),
    ).with_columns(w_q_atom=pl.col("w_q_best") / pl.col("s_heavy"))
    columns = [c for g in GROUPS.values() for c in g]
    h = h.select("qid", *columns).with_columns([pl.col(c).cast(pl.Float64).fill_nan(None) for c in columns])
    # Neutral fill (unlabelled statistics only): a missing channel takes the population median.
    return h.with_columns([pl.col(c).fill_null(pl.col(c).median()) for c in columns]).drop("qid")
