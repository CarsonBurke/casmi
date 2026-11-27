"""Frozen four-reader ABSENT routing for blind C3 generation on a counted S2o pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi.isoformer.checkpoints import checkpoint_digest
from casmi.queries import read_queries
from casmi.receipt import file_digest, receipt, write
from casmi.setrank_nomination import nominate

FORMAT = "casmi.c3.absent-router.v1"
KEY = ("qid", "ik14")
READERS = ("omni_total", "joint_mean", "anb_wmean", "lib_sim_max")
MODEL_SHA = "39e867c654a4beda05a9495370a7cde86d9c7fed6ee892c83e75e688e2217fc8"
BACKBONE_SHA = "f07f0c89c9b07407beef21fb67e3765b7cdca5748a3f62986ec82336d5a1d3ea"
DEFAULT_BUDGET_PCT = 20
WIDE_BUDGETS = (35, 50)


def acquisition_guard(queries: pl.DataFrame, spectra: Path) -> pl.DataFrame:
    """Admit measured CE or a fully recognized QTOF/timsTOF scan roster."""
    q = queries.select(pl.col("qid"), pl.col("spectra").cast(pl.List(pl.Int64)))
    if q["qid"].null_count() or q["qid"].is_duplicated().any() or q["spectra"].null_count():
        raise ValueError("the C3 route needs one physical acquisition list per query")
    scans = q.explode("spectra", empty_as_null=False).rename({"spectra": "row"})
    if scans["row"].null_count() or scans["row"].min() is not None and scans["row"].min() < 0:
        raise ValueError("C3 route has a missing scan identity")
    if scans["row"].is_duplicated().any():
        raise ValueError("C3 route has a scan in more than one bag")
    if scans.is_empty():
        return q.select("qid").with_columns(pl.lit(False).alias("admit"))
    ce = np.load(spectra / "ce.npy", mmap_mode="r", allow_pickle=False)
    domains = (
        pl.scan_parquet(spectra / "meta.parquet").with_row_index("row")
        .select(pl.col("row").cast(pl.Int64), "domain")
        .join(scans.select("row").lazy(), on="row", how="semi").collect()
    )
    if len(domains) != scans.height or int(scans["row"].max()) >= len(ce):
        raise ValueError("unbound C3 acquisition")
    observed = scans.join(domains, on="row", validate="1:1")
    has_ce = np.isfinite(ce[observed["row"].to_numpy()]).reshape(len(observed), -1).any(1)
    return (
        q.select("qid").join(
            observed.with_columns(measured_ce=pl.Series(has_ce)).group_by("qid").agg(
                admit=pl.col("measured_ce").any() | pl.col("domain").is_in(["timstof", "qtof"]).fill_null(False).all(),
            ), on="qid", how="left", validate="1:1", maintain_order="left",
        ).with_columns(pl.col("admit").fill_null(False))
    )


def request_table(predicted: pl.DataFrame, queries: pl.DataFrame, guard: pl.DataFrame,
                  budget_pct: int = DEFAULT_BUDGET_PCT) -> pl.DataFrame:
    """Allot a fraction of the full roster before applying the acquisition guard."""
    if budget_pct not in (DEFAULT_BUDGET_PCT, *WIDE_BUDGETS):
        raise ValueError("unsupported C3 request budget")
    q = queries.select("qid", "spectra")
    p = predicted.select("qid", pl.col("p_absent").cast(pl.Float64)).cast({"qid": q.schema["qid"]})
    if p["qid"].is_duplicated().any() or p["qid"].null_count() or p.join(
        q.select("qid"), on="qid", how="anti").height:
        raise ValueError("unknown or repeated probability owner")
    bad = p.filter(pl.col("p_absent").is_finite() & ~pl.col("p_absent").is_between(0, 1))
    if bad.height:
        raise ValueError("C3 ABSENT probability is outside [0,1]")
    ranked = (
        p.filter(pl.col("p_absent").is_finite())
        .sort(["p_absent", "qid"], descending=[True, False])
        .head(len(q) * budget_pct // 100)
    )
    if budget_pct != DEFAULT_BUDGET_PCT:
        ranked = ranked.with_row_index("route_rank", offset=1)
    return (
        ranked.join(q, on="qid", validate="1:1", maintain_order="left")
        .join(guard.select("qid", "admit"), on="qid", validate="1:1", maintain_order="left")
        .filter(pl.col("admit") & (pl.col("spectra").list.len() > 0)).drop("admit")
    )


def four_reader_slate(proposals: pl.DataFrame, counted: pl.DataFrame, workers: int) -> pl.DataFrame:
    """Use exact metric-key deduplication and the four readers of the fitted route."""
    rows = proposals
    if "mkey" not in rows.columns:
        from casmi.chem import metric_keys

        labels = metric_keys(rows["smiles"], workers).astype(str)
        rows = rows.with_columns(mkey=pl.Series(labels))
    rows = (
        rows.filter(pl.col("mkey").str.contains(r"^[A-Z]{14}$").fill_null(False) & pl.col("omni_total").is_finite())
        .with_columns(*(pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c) for c in READERS[2:]))
    )
    packed = counted.filter("ok").select(KEY).cast(rows.select(KEY).schema)
    if packed.is_duplicated().any():
        raise ValueError("the counted C3 proposal pack repeats a physical drawing")
    return nominate(rows.join(packed, on=KEY, how="semi"), READERS).select(*KEY, "nomination_rank")


def probabilities(scores: pl.DataFrame) -> pl.DataFrame:
    """Preserve the original router's float64 ABSENT normalization."""
    from casmi.isoformer.eval import bag_absent_probabilities

    ids = scores["qid"].to_numpy()
    scores = scores.select("qid", "score", "z_absent")
    if not (scores["score"].is_finite() & scores["z_absent"].is_finite()).all():
        raise ValueError("the no-RAG C3 reader produced nonfinite scores")
    heads = scores.group_by("qid").agg(z=pl.col("z_absent").first(), n=pl.col("z_absent").n_unique())
    if (heads["n"] != 1).any():
        raise ValueError("inconsistent ABSENT logit within a bag")
    logits = dict(heads.select("qid", "z").iter_rows())
    _, prob = bag_absent_probabilities(scores["score"].to_numpy(), ids, logits)
    return pl.DataFrame({"qid": ids, "p_absent": prob}).unique("qid").sort("qid")


def model_paths(release: Path) -> tuple[Path, Path]:
    """Require the independent admitted head/base pair, with no RAG options."""
    binding = json.loads((release / "router.json").read_text())
    if (binding["format"], binding["ablation"], binding["readers"]) != (FORMAT, "no-rag", list(READERS)):
        raise ValueError("unrecognized C3 serving router")
    if any(Path(binding[k]).name != binding[k] for k in ("checkpoint", "backbone")):
        raise ValueError("router weights must be local to the release")
    checkpoint, backbone = (release / binding[k] for k in ("checkpoint", "backbone"))
    if checkpoint_digest(checkpoint)["sha256"] != MODEL_SHA or file_digest(backbone)["sha256"] != BACKBONE_SHA:
        raise ValueError("C3 router weights differ from the qualified no-RAG pair")
    return checkpoint, backbone


def load_queries(path: Path) -> pl.DataFrame:
    """Follow the incumbent query-ID convention for both test and archived stores."""
    return read_queries(path).select("qid", "spectra")


def run(pack: Path, proposals: Path, queries: Path, spectra: Path, release: Path, out: Path, workers: int,
        budget_pct: int = DEFAULT_BUDGET_PCT) -> dict:
    """Score a label-free live counted slate, then export only guarded requests."""
    import torch

    from casmi.isoformer.kaggle_serve import configure_fp16, materialize_nominees
    from casmi.isoformer.serve import score_packed
    from casmi.omni.serve import readable_queries
    from casmi.spectra import SpectrumStore

    if budget_pct not in (DEFAULT_BUDGET_PCT, *WIDE_BUDGETS):
        raise ValueError("unsupported C3 request budget")
    widened = budget_pct != DEFAULT_BUDGET_PCT
    checkpoint, backbone = model_paths(release)
    raw_queries = load_queries(queries)
    q = readable_queries(raw_queries, SpectrumStore(spectra), raw_queries.schema["qid"])
    guard = acquisition_guard(q, spectra)
    inputs = {"roster": queries, "spectra": spectra / "meta.parquet", "ce": spectra / "ce.npy",
              "router": release / "router.json"}
    slate = pl.DataFrame(schema={"qid": q.schema["qid"], "ik14": pl.String, "nomination_rank": pl.UInt32})
    if not guard["admit"].any():
        report = {"requests": 0, "admitted": 0, "bypass": "acquisition guard"}
        empty = pl.DataFrame(schema=q.schema)
        requests = request_table(empty.with_columns(p_absent=pl.lit(None, pl.Float64)), q, guard, budget_pct)
    else:
        complete = json.loads((pack / "build.json").read_text())
        if complete.get("store") is None or Path(complete["store"]).resolve() != spectra.resolve():
            raise ValueError("the live counted queries and raw route must bind the same physical spectrum store")
        inputs |= {"counted": pack / "build.json", "proposals": proposals}
        raw = pl.read_parquet(proposals)
        slate = four_reader_slate(raw, pl.read_parquet(pack / "table.parquet", columns=[*KEY, "ok"]), workers)
        report = {"requests": 0, "admitted": int(guard["admit"].sum())}
        if slate.is_empty():
            raise ValueError("no counted candidates for the registered four-reader router")
        counted_q = pl.read_parquet(pack / "queries.parquet", columns=["qid", "spectra"]).cast(q.schema)
        if not counted_q.join(q, on=["qid", "spectra"], how="anti").is_empty():
            raise ValueError("counted C3 inputs use a different physical query roster")
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix="c3-route-") as tmp:
            work = Path(tmp)
            if (pack / "row_refs.npy").exists():
                counted = work / "pack"
                counted.mkdir()
                materialize_nominees(pack, counted, slate, workers)
            else:
                counted = pack
            selected, scores = work / "slate.parquet", work / "scores.parquet"
            slate.write_parquet(selected)
            configure_fp16()
            device_bytes = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., 13.5 * 2**30 / device_bytes))
            score_report = score_packed(
                checkpoint, counted, scores, slate=selected, backbone=backbone,
                backbone_sha=BACKBONE_SHA, workers=workers, max_units=1, compile_iso=False,
            )
            p = probabilities(pl.read_parquet(scores, columns=["qid", "score", "z_absent"]))
        requests = request_table(p, q, guard, budget_pct)
        report.update(requests=len(requests), score=score_report)
    out.parent.mkdir(parents=True, exist_ok=True)
    requests.write_parquet(out)
    if widened:
        nominees = out.with_name(f"{out.stem}-nominees.parquet")
        slate.join(requests.select("qid").cast({"qid": slate.schema["qid"]}), on="qid", how="semi",
                   maintain_order="left").write_parquet(nominees)
        report.update(budget_pct=budget_pct, prefix_budget=len(q) * DEFAULT_BUDGET_PCT // 100,
                      route_nominees=file_digest(nominees))
    proof = receipt(inputs | {"checkpoint": checkpoint, "backbone": backbone}, report)
    proof["output"] = file_digest(out)
    write(out.with_suffix(".json"), proof)
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "proposals", "queries", "spectra", "release", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--budget-pct", type=int, choices=(DEFAULT_BUDGET_PCT, *WIDE_BUDGETS), default=DEFAULT_BUDGET_PCT)
    args = cli.parse_args()
    print(run(**vars(args)), flush=True)


if __name__ == "__main__":
    main()
