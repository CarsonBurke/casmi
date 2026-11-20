"""Build the shared frozen weight-2 and W1-formula write universe. Run from astra-toys."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from casmi.cache import CACHE
from casmi.usage import Scope, process

ROOT = Path.cwd()
DATA = ROOT / "data"
EVIDENCE = DATA / "tmp/toys_20261119/astra/challenge_f0_placement/manifest"
OUT = DATA / "eval_lists/v1"
SUB = DATA / "tmp/aligned_20261116/submit"
DB = DATA / "tmp/c2rank_20261119/headroom/serving.parquet"
KEYS = ["qid", "ik14"]
QPATH = DATA / "splits/queries.parquet"
WITNESS = DATA / "tmp/toys_20261119/astra/challenge_c2_witness/per_query.parquet"


def originals():
    return pl.concat([pl.read_parquet(SUB / f"i_w1_{i}/written.parquet") for i in (0, 1)])


def cached(want):
    return (
        pl.scan_parquet(CACHE / "metric_keys_nostereo/*.parquet")
        .join(want.select("smiles").unique().lazy(), on="smiles", how="semi")
        .collect(engine="streaming")
    )


def inventory():
    draw = originals()
    want = draw.select("smiles").unique()
    got = cached(want)
    missing = want.join(got.select("smiles"), on="smiles", how="anti")
    other = (
        pl.concat(
            [
                pl.scan_parquet(DATA / path).select("smiles", "key")
                for path in (
                    "corpus/structures.parquet",
                    "library/structures.parquet",
                    "decoys/decoys.parquet",
                    "decoys/foreign.parquet",
                    "decoys/hard.parquet",
                )
            ]
        )
        .join(missing.lazy(), on="smiles", how="semi")
        .unique()
        .collect(engine="streaming")
    )
    assert not other["smiles"].is_duplicated().any()
    key = pl.concat([got, other])
    key.write_parquet(EVIDENCE / "issued_source_keys.tmp.parquet")
    needed = want.join(key.select("smiles"), on="smiles", how="anti").sort("smiles")
    needed.write_parquet(EVIDENCE / "missing_metric.tmp.parquet")
    return dict(
        draw_rows=draw.height,
        draw_q=draw["qid"].n_unique(),
        distinct_draws=len(want),
        cached_keys=len(got),
        additional_registered_keys=len(other),
        missing_issued=len(needed),
        db_rows=pl.scan_parquet(DB).select(pl.len()).collect().item(),
    )


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode(path):
    """Read exact teacher-forced SMILES from the release store. Every pack had zero random spellings."""
    vocab = json.loads((path / "vocab.json").read_text())["tokens"]
    words = pa.array(["" if tok in ("<pad>", "<bos>", "<eos>") else tok for tok in vocab], type=pa.string())
    csp = np.load(path / "c_sp.npy", mmap_mode="r")
    offs = np.load(path / "sp_off.npy", mmap_mode="r")
    tok = np.load(path / "sp_tok.npy", mmap_mode="r")
    c = pl.read_parquet(path / "cands.parquet", columns=["ik14", "canonical"])
    assert np.array_equal(np.diff(csp), c["canonical"].to_numpy().astype(int))
    result = []
    for i in range(0, len(c), 32768):
        off = offs[csp[i : i + 32769]]
        if len(off) < 2:
            continue
        ids = pa.array(tok[int(off[0]) : int(off[-1])])
        arr = pa.ListArray.from_arrays(pa.array(off - off[0], type=pa.int32()), pc.take(words, ids))
        result.append(pc.binary_join(arr, ""))
    decoded = pl.from_arrow(pa.chunked_array(result)).alias("q_smiles")
    return (
        c.with_columns(decoded)
        .with_columns(pl.when("canonical").then("q_smiles").alias("q_smiles"))
        .drop("canonical")
    )


def prepare():
    import torch
    from casmi.fusion import fused

    from casmi.spectra import SpectrumStore
    from casmi.structure.graph import graph_cache

    release = DATA / "kaggle/casmi-writer-c2-insert"
    header = json.loads((release / "casmi-writer.json").read_text())
    assert header["arguments"] == {
        "weight": 2.0,
        "top": 500,
        "policy": "interleave",
        "draws": "512",
        "insert": "50",
        "bias": "-0.5",
    }
    state = torch.load(release / "run/best.pt", map_location="meta", mmap=True, weights_only=False)
    spectra_cap = state["config"]["spectra"]
    del state
    bag = pl.read_parquet(QPATH).with_row_index("qid")
    spec = SpectrumStore(DATA / "corpus/spectra_store")
    known = spec.adduct_id >= 0
    q_spec = [[s for s in sp if known[s]][:spectra_cap] for sp in bag["spectra"].to_list()]
    bag = bag.with_columns(q_spectra=pl.Series(q_spec, dtype=bag.schema["spectra"]))
    witness = pl.read_parquet(WITNESS)
    weights = witness.filter(pl.col("system") == "W1").select("qid", judge_weight="w")
    bag = bag.join(weights, on="qid", validate="1:1")
    idsources = (
        pl.scan_parquet(DATA / "eval_v2g/pool.parquet")
        .with_row_index("prow")
        .select("prow", "ik14", "in_pubchem")
    )
    listed = pl.read_parquet(
        DB,
        columns=[
            "qid",
            "ik14",
            "prow",
            "rank_score",
            "mkey",
            "smiles",
            "formula",
            "is_true_ranked",
            "generated",
            "guided",
            "in_coconut",
            "in_lotus",
            "in_library",
            "pc_literature",
            "pc_patents",
            "pc_synonyms",
            "edit_kind",
        ],
    ).rename({"rank_score": "w1_score", "mkey": "metric_key"})
    extra = idsources.join(listed.select("prow").lazy(), on="prow", how="semi").collect(engine="streaming")
    listed = listed.join(extra, on=["prow", "ik14"], validate="1:1")
    scores = pl.read_parquet(SUB / "i_w1_*/rows.parquet").select(*KEYS, q_cond="writer")
    listed = listed.join(scores, on=KEYS, how="left", validate="1:1", maintain_order="left")
    scored = fused(listed.select(*KEYS, "formula", "w1_score", "q_cond"), "q_cond", 2.0, ["w1_score"])
    assert scored.select(KEYS).equals(listed.select(KEYS))
    listed = listed.with_columns(weight2_score=scored["w1_score"])
    listed = listed.sort("qid", "w1_score", "ik14", descending=[False, True, False]).with_columns(
        w1_raw_rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid"),
        source=pl.lit("listed"),
        listed=pl.lit(True),
        row=pl.lit(True),
    )
    base = listed.filter(pl.col("w1_raw_rank") == 1).select("qid", w1_formula="formula")
    bag = bag.join(base, on="qid", how="left", validate="1:1").sort("qid")
    assert len(bag) == 2750
    issued = {}
    for name, field in [("W1", "w1_score"), ("fused 2", "weight2_score")]:
        ordered = listed.sort("qid", field, "ik14", descending=[False, True, False]).with_columns(
            raw_rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid")
        )
        distinct = (
            ordered.drop_nulls("metric_key")
            .unique(["qid", "metric_key"], maintain_order=True, keep="first")
            .with_columns(rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid"))
        )
        top = distinct.filter((pl.col("rank") <= 25) & (pl.col("raw_rank") <= 100)).join(
            bag.select("qid", truth="key"), on="qid"
        )
        obtained = top.filter(pl.col("metric_key") == pl.col("truth")).select(
            "qid", rr_ours=1 / pl.col("rank")
        )
        check = (
            witness.filter(pl.col("system") == name).select("qid", "rr").join(obtained, on="qid", how="left")
        )
        assert check.height == 2750 and (check["rr"] - check["rr_ours"].fill_null(0.0)).abs().max() < 1e-12, (
            name
        )
        if name == "fused 2":
            listed = listed.join(
                distinct.select(*KEYS, incumbent_rank="rank", weight2_raw_rank="raw_rank"),
                on=KEYS,
                how="left",
                validate="1:1",
            )
            rank_lookup = distinct.select("qid", "metric_key", issued_key_rank="rank")
        issued[name] = {
            "bags": check.height,
            "mrr": check["rr"].mean(),
            "issued_rows": top.height,
            "ranked_members": distinct.height,
        }
    draw = originals().rename({"place": "w_rank", "writer": "q_cond", "prior": "q_prior"})
    chosen = draw.select("qid", "formula").unique().join(base, on="qid")
    assert chosen.height == draw["qid"].n_unique() and chosen["formula"].equals(chosen["w1_formula"])
    eligible = (
        draw.filter(~pl.col("listed") & (pl.col("w_rank") <= 100))
        .sort("qid", "w_rank")
        .with_columns(eligible_rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid"))
        .select(*KEYS, "eligible_rank")
    )
    draw = draw.join(eligible, on=KEYS, how="left", validate="1:1").with_columns(
        source=pl.lit("written"),
        eligible=pl.col("eligible_rank").is_not_null(),
        admitted50=(pl.col("eligible_rank") <= 50).fill_null(False),
    )
    draw = draw.join(
        pl.read_parquet(EVIDENCE / "issued_source_keys.tmp.parquet").rename({"key": "metric_key"}),
        on="smiles",
        how="left",
        validate="m:1",
    )
    tables = []
    prep_counts = {}
    for source, table, sub in [("listed", listed, "cands"), ("written", draw, "written")]:
        parts = []
        for i in (0, 1):
            part = table.filter(pl.col("qid") % 2 == i)
            qrep = decode(SUB / f"i_w1_{i}/work" / sub)
            part = part.join(qrep, on="ik14", how="left", validate="m:1")
            assert not part.filter(pl.col("q_cond").is_finite() & pl.col("q_smiles").is_null()).height
            parts.append(part)
        this = pl.concat(parts).with_columns(drawn=pl.coalesce("q_smiles", "smiles"))
        prep_counts[source] = dict(
            rows=len(this),
            qids=this["qid"].n_unique(),
            q_cond=this["q_cond"].is_finite().sum(),
            q_smiles=this["q_smiles"].is_not_null().sum(),
            source_spelling_diff=(this["q_smiles"] != this["smiles"]).sum(),
        )
        tables.append(this)
    combined = (
        pl.concat(tables, how="diagonal_relaxed")
        .rename({"smiles": "issued_smiles"})
        .with_columns(
            pl.col("eligible", "admitted50").fill_null(False), admitted=pl.col("admitted50").fill_null(False)
        )
    )
    structs = (
        combined.select(pl.col("drawn").alias("smiles")).unique().sort("smiles").with_row_index("drawing_id")
    )
    assert structs["smiles"].null_count() == 0
    cache = graph_cache()
    assert cache.root.name == "graph_drawn_a9_b3_387346d8e26b"
    known_sid = cache.found(structs["smiles"]).rename({"row": "sid"})
    structs = structs.join(known_sid, on="smiles", how="left", validate="1:1", maintain_order="left")
    rows = (
        combined.join(
            structs.select("drawing_id", pl.col("smiles").alias("drawn")),
            on="drawn",
            how="left",
            validate="m:1",
        )
        .drop("drawn")
        .join(rank_lookup, on=["qid", "metric_key"], how="left", validate="m:1")
    )
    assert not rows["drawing_id"].null_count()
    structs.write_parquet(EVIDENCE / "structures_stage.tmp.parquet")
    rows.write_parquet(EVIDENCE / "rows_stage.tmp.parquet", row_group_size=65536)
    bag.write_parquet(EVIDENCE / "queries_stage.tmp.parquet")
    counts = dict(
        groups=prep_counts,
        issued=issued,
        distinct_drawings=len(structs),
        missing_sids=structs["sid"].null_count(),
        model_spectra_cap=spectra_cap,
        registered_sid_store=str(cache.root),
        graph_generation=cache.generation(),
        draw_admitted50=draw["admitted50"].sum(),
        draw_eligible=draw["eligible"].sum(),
        bags=len(bag),
        corpus_scans=sum(map(len, bag["spectra"])),
        q_scans=sum(map(len, bag["q_spectra"])),
    )
    return counts


def derive_graphs():
    from casmi.structure.graph import graph_cache

    cache = graph_cache()
    structs = pl.read_parquet(EVIDENCE / "structures_stage.tmp.parquet")
    rows = pl.scan_parquet(EVIDENCE / "rows_stage.tmp.parquet")
    bags = pl.scan_parquet(EVIDENCE / "queries_stage.tmp.parquet").select("qid", "w1_formula")
    primary = (
        rows.join(bags, on="qid")
        .filter(
            pl.col("admitted50")
            | ((pl.col("source") == "listed") & (pl.col("formula") == pl.col("w1_formula")))
        )
        .select("drawing_id")
        .unique()
        .collect()
    )
    first = structs.filter(pl.col("sid").is_null()).join(primary, on="drawing_id", how="semi")
    second = structs.filter(pl.col("sid").is_null()).join(primary, on="drawing_id", how="anti")
    levels = []
    for label, missing in [("primary", first), ("remainder", second)]:
        print("Extending registered exact graph rows", label, missing.height, flush=True)
        if len(missing):
            got = cache.rows(missing["smiles"], workers=8, chunk=512, commit_rows=32768)
            back = missing.select("drawing_id").with_columns(new_sid=pl.Series(got))
            structs = (
                structs.join(back, on="drawing_id", how="left", validate="1:1", maintain_order="left")
                .with_columns(sid=pl.coalesce("sid", "new_sid"))
                .drop("new_sid")
            )
        tmp = EVIDENCE / f".sids_{label}.parquet"
        structs.select("drawing_id", "sid").write_parquet(tmp)
        tmp.replace(EVIDENCE / f"sids_{label}.tmp.parquet")
        levels.append(dict(label=label, requested=len(missing), available=structs["sid"].is_not_null().sum()))
    assert structs["sid"].null_count() == 0
    return dict(levels=levels, generation=cache.generation(), size=len(cache))


def derive_keys():
    from casmi.eval.candidates import metric_keys

    need = pl.read_parquet(EVIDENCE / "missing_metric.tmp.parquet")
    # Every chunk is committed to the registered store, so a killed attempt loses at most one chunk.
    # Chunked lookup also lets other users read the append-only cache without holding its lock across hours.
    pieces = []
    for i in range(0, len(need), 32768):
        part = need[i : i + 32768]["smiles"].to_list()
        key = metric_keys(part, 8)
        assert len(key) == len(part)
        pieces.append(key)
        print("Registered issued metric keys", i + len(part), len(need), flush=True)
    got = pl.concat(pieces) if pieces else pl.DataFrame(schema={"smiles": pl.String, "key": pl.String})
    got.write_parquet(EVIDENCE / "extended_keys.tmp.parquet")
    return dict(requested=len(got), null=got["key"].null_count())


def finish():
    from casmi.eval.candidates import metric_keys
    from casmi.structure.graph import graph_cache

    OUT.mkdir(parents=True, exist_ok=True)
    q = pl.read_parquet(EVIDENCE / "queries_stage.tmp.parquet")
    rows = pl.read_parquet(EVIDENCE / "rows_stage.tmp.parquet")
    structs = (
        pl.read_parquet(EVIDENCE / "structures_stage.tmp.parquet")
        .drop("sid")
        .join(pl.read_parquet(EVIDENCE / "sids_remainder.tmp.parquet"), on="drawing_id", validate="1:1")
    )
    extra = pl.read_parquet(EVIDENCE / "extended_keys.tmp.parquet").rename(
        {"smiles": "issued_smiles", "key": "added_key"}
    )
    assert extra["issued_smiles"].is_duplicated().sum() == 0
    rows = (
        rows.join(extra, on="issued_smiles", how="left", validate="m:1")
        .with_columns(metric_key=pl.coalesce("metric_key", "added_key"))
        .drop("added_key", "issued_key_rank")
    )
    assert (
        rows.filter((pl.col("source") == "written") & pl.col("metric_key").is_null()).height
        == extra["added_key"].null_count()
        == 0
    )
    # Every release canonical string is either the encoded original or a stereo-free canonical SMILES
    # of some source for that native candidate key in the shard. Metric identity is invariant to both operations.
    # A collision with competing source identities is resolved by the actual graph string's registered metric key.
    hints = rows.group_by("drawing_id").agg(
        n_metric=pl.col("metric_key").drop_nulls().n_unique(), hint=pl.col("metric_key").drop_nulls().first()
    )
    structs = structs.join(hints, on="drawing_id", validate="1:1")
    ambigu = structs.filter(pl.col("n_metric") != 1).select("smiles")
    exact = cached(structs.select("smiles")).rename({"key": "cached_key"})
    miss = ambigu.join(exact.select("smiles"), on="smiles", how="anti")
    if len(miss):
        exact = pl.concat([exact, metric_keys(miss["smiles"].to_list(), 4).rename({"key": "cached_key"})])
    structs = structs.join(exact, on="smiles", how="left", validate="1:1").with_columns(
        metric_key=pl.when(pl.col("cached_key").is_not_null() | (pl.col("n_metric") != 1))
        .then("cached_key")
        .otherwise("hint"),
        graph_key_source=pl.when(pl.col("cached_key").is_not_null())
        .then(pl.lit("registered_metric_key"))
        .when(pl.col("n_metric") == 1)
        .then(pl.lit("stereo_free_spelling"))
        .otherwise(pl.lit("unkeyed")),
    )
    cache = graph_cache()
    assert structs["sid"].null_count() == 0 and structs["sid"].n_unique() == len(structs)
    sid = structs["sid"].to_numpy()
    status = np.memmap(cache.root / "status.bin", np.uint8, "r")
    atom = np.memmap(cache.root / "atom_off.bin", np.int64, "r")
    structs = structs.with_columns(
        graph_status=pl.Series(status[sid]), n_atoms=pl.Series((atom[sid + 1] - atom[sid]).astype(np.uint16))
    )
    structs = structs.select(
        "drawing_id", "smiles", "sid", "metric_key", "graph_key_source", "graph_status", "n_atoms"
    ).sort("drawing_id")
    issued_graphs = rows.select(pl.col("issued_smiles").alias("smiles")).unique().sort("smiles")
    old_issued = cache.found(issued_graphs["smiles"]).rename({"row": "issued_sid"})
    need_issued = issued_graphs.join(old_issued.select("smiles"), on="smiles", how="anti")
    if len(need_issued):
        extra_sids = cache.rows(need_issued["smiles"], workers=8, chunk=512, commit_rows=32768)
        old_issued = pl.concat([old_issued, need_issued.with_columns(issued_sid=pl.Series(extra_sids))])
    assert len(old_issued) == len(issued_graphs)
    rows = rows.join(old_issued.rename({"smiles": "issued_smiles"}), on="issued_smiles", validate="m:1")
    rows = (
        rows.join(
            structs.select("drawing_id", drawn_metric_key="metric_key"), on="drawing_id", validate="m:1"
        )
        .join(q.select("qid", "w1_formula", truth_key="key"), on="qid", validate="m:1")
        .with_columns(
            is_true=(pl.col("metric_key") == pl.col("truth_key")).fill_null(False),
            q_drawing_matches_key=pl.col("metric_key") == pl.col("drawn_metric_key"),
            in_chosen_formula=(pl.col("formula") == pl.col("w1_formula")).fill_null(False),
        )
        .drop("truth_key", "w1_formula")
    )
    # One native row can occur in both source channels. Identity-wise reference is plain W1's earliest listed row,
    # otherwise the first fresh proposal. This reference participates in metadata lookup only.
    ordered = (
        rows.filter(pl.col("metric_key").is_not_null())
        .sort("qid", "source", "w1_raw_rank", "w_rank", "ik14", nulls_last=True)
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .select(
            "qid",
            "metric_key",
            key_rep="drawing_id",
            key_rep_sid="issued_sid",
            key_rep_source="source",
            key_rep_ik14="ik14",
        )
    )
    ranks = rows.filter(pl.col("incumbent_rank").is_not_null()).select(
        "qid", "metric_key", issued_key_rank="incumbent_rank"
    )
    rows = (
        rows.join(ordered, on=["qid", "metric_key"], how="left", validate="m:1")
        .join(ranks, on=["qid", "metric_key"], how="left", validate="m:1")
        .with_columns(
            is_key_rep=(pl.col("ik14") == pl.col("key_rep_ik14"))
            & (pl.col("source") == pl.col("key_rep_source")),
            issued25=((pl.col("incumbent_rank") <= 25) & (pl.col("weight2_raw_rank") <= 100)).fill_null(
                False
            ),
        )
    )
    assert rows.filter("is_key_rep").height == ordered.height
    assert rows.select(pl.struct("qid", "source", "ik14").n_unique()).item() == rows.height
    assert len(q) == 2750 and q["qid"].equals(pl.Series("qid", np.arange(len(q), dtype=np.uint32)))
    # Raw rank present for every listed row, including a discarded duplicate-key drawing.
    all_ranks = (
        rows.filter(pl.col("source") == "listed")
        .select(*KEYS, "weight2_score")
        .sort("qid", "weight2_score", "ik14", descending=[False, True, False])
        .with_columns(raw_rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid"))
        .select(*KEYS, "raw_rank")
    )
    rows = (
        rows.join(all_ranks, on=KEYS, how="left", validate="m:1")
        .with_columns(weight2_raw_rank=pl.when(pl.col("source") == "listed").then("raw_rank"))
        .drop("raw_rank")
    )
    # Recover catalogue facts for duplicate written/native shortlist rows, leaving unassessed provenance null.
    facts = [
        "generated",
        "guided",
        "in_pubchem",
        "in_coconut",
        "in_lotus",
        "in_library",
        "pc_literature",
        "pc_patents",
        "pc_synonyms",
        "edit_kind",
    ]
    listed = rows.filter(pl.col("source") == "listed")
    draw = (
        rows.filter(pl.col("source") == "written")
        .drop(facts)
        .join(listed.select(*KEYS, *facts), on=KEYS, how="left", validate="1:1")
    )
    rows = pl.concat([listed, draw.select(listed.columns)]).sort(
        "qid", "source", "weight2_raw_rank", "w_rank", nulls_last=True
    )
    # An independent read of the full natural-list release. The two baselines use different public weights.
    report = {}
    for k, table in rows.group_by("source"):
        report[k[0]] = dict(
            rows=len(table),
            queries=table["qid"].n_unique(),
            unique_drawings=table["drawing_id"].n_unique(),
            metric_key=table["metric_key"].is_not_null().sum(),
            missing_q_cond=table["q_cond"].is_null().sum(),
            graph_key_differences=(~table["q_drawing_matches_key"]).sum(),
            true_rows=table["is_true"].sum(),
        )
    rep = rows.filter(pl.col("incumbent_rank").is_not_null()).join(q.select("qid", "key"), on="qid")
    replay = (
        q.select("qid")
        .join(
            rep.filter(pl.col("issued25") & (pl.col("metric_key") == pl.col("key"))).select(
                "qid", rr_ours=1 / pl.col("incumbent_rank")
            ),
            on="qid",
            how="left",
        )
        .with_columns(pl.col("rr_ours").fill_null(0.0))
    )
    witness = pl.read_parquet(WITNESS).filter(pl.col("system") == "fused 2").select("qid", "rr")
    cmp = replay.join(witness, on="qid", validate="1:1")
    assert len(cmp) == 2750 and (cmp["rr_ours"] - cmp["rr"]).abs().max() < 1e-12
    archive = pl.read_parquet(DB, columns=[*KEYS, "c2_canon"])
    compare = listed.select(*KEYS, "q_cond").join(archive, on=KEYS, validate="1:1")
    both = compare.filter(pl.col("q_cond").is_finite() & pl.col("c2_canon").is_finite())
    delta = (both["q_cond"] - both["c2_canon"]).abs()
    overlap = listed.select(*KEYS, listed_q="q_cond", listed_d="drawing_id").join(
        draw.select(*KEYS, "q_cond", "drawing_id"), on=KEYS, validate="1:1"
    )
    od = (overlap["listed_q"] - overlap["q_cond"]).abs().drop_nulls()
    report["scores"] = dict(
        listed_both_old_headroom_q=len(both),
        old_release_equal=(delta < 1e-10).sum(),
        old_release_abs_p99=delta.quantile(0.99),
        old_release_abs_max=delta.max(),
        native_cross_source_pairs=len(overlap),
        native_overlap_unequal_drawings=(overlap["listed_d"] != overlap["drawing_id"]).sum(),
        native_overlap_both_q=len(od),
        native_overlap_q_abs_p99=od.quantile(0.99),
        native_overlap_q_abs_max=od.max(),
    )
    coverage = []
    by_query = rows.group_by("qid", "source").agg(
        pl.len().alias("n"),
        pl.col("metric_key").is_not_null().sum().alias("keys"),
        pl.col("q_cond").is_finite().sum().alias("q_scores"),
        pl.col("admitted50").sum().alias("admitted"),
        pl.col("eligible").sum().alias("eligible"),
        pl.col("in_chosen_formula").sum().alias("chosen"),
    )
    for cell, part in q.select("qid", "pool", "cls").group_by("pool", "cls"):
        bags = part.height
        for src in ("listed", "written"):
            sub = by_query.filter(pl.col("source") == src).join(part, on="qid", how="semi")
            coverage.append(
                dict(
                    pool=cell[0],
                    cls=cell[1],
                    source=src,
                    bags=bags,
                    nonempty=sub.height,
                    rows=sub["n"].sum(),
                    keys=sub["keys"].sum(),
                    q_scores=sub["q_scores"].sum(),
                    admitted50=sub["admitted"].sum(),
                    eligible=sub["eligible"].sum(),
                    w1_formula=sub["chosen"].sum(),
                )
            )
    report["coverage_by_pool_class"] = coverage
    report["slot_parity"] = json.loads((EVIDENCE / "parity.json").read_text())["result"]
    report["issuance"] = dict(
        qids=len(q),
        raw_mean_rr=cmp["rr_ours"].mean(),
        rr_different=0,
        issued25_rows=rows["issued25"].sum(),
        nonempty_lists=rep["qid"].n_unique(),
        keyless_bags=q.join(rep.select("qid").unique(), on="qid", how="anti")["qid"].to_list(),
        admitted=draw["admitted50"].sum(),
        eligible=draw["eligible"].sum(),
        unique_keys_per_q=len(ordered),
    )
    report["graph"] = dict(
        store=str(cache.root.resolve()),
        generation=cache.generation(),
        drawings=len(structs),
        missing_sids=structs["sid"].null_count(),
        graph_status=structs.group_by("graph_status").len().to_dicts(),
        key_source=structs.group_by("graph_key_source").len().to_dicts(),
        ambiguous_assignments=len(ambigu),
        ambiguity_canonicalised=len(miss),
        distinct_issued_drawings=len(issued_graphs),
        additional_issued_sids=len(need_issued),
    )
    outputs = {"rows.parquet": rows, "structures.parquet": structs, "queries.parquet": q}
    sizes = {}
    for name, frame in outputs.items():
        path = OUT / name
        if name == "queries.parquet" and path.exists():
            assert pl.read_parquet(path).equals(q)
        else:
            draft = OUT / f".{name}.tmp"
            frame.write_parquet(draft, row_group_size=65536)
            draft.replace(path)
        sizes[name] = dict(rows=len(frame), bytes=path.stat().st_size, sha256=hash_file(path))
        dst = EVIDENCE / name
        if not dst.exists():
            dst.symlink_to(os.path.relpath(path, dst.parent))
    inputs = [
        DB,
        QPATH,
        WITNESS,
        DATA / "eval_v2g/pool.parquet",
        DATA / "corpus/spectra_store/meta.parquet",
        DATA / "kaggle/casmi-writer-c2-insert/casmi-writer.json",
        DATA / "kaggle/casmi-writer-c2-insert/run/best.pt",
        Path("scripts/toys/challenge_f0_manifest.py"),
        EVIDENCE / "sids_remainder.tmp.parquet",
        EVIDENCE / "parity.json",
        EVIDENCE / "issued_source_keys.tmp.parquet",
        EVIDENCE / "extended_keys.tmp.parquet",
    ]
    inputs.extend(sorted((CACHE / "metric_keys_nostereo").glob("*.parquet")))
    for shard in (0, 1):
        d = SUB / f"i_w1_{shard}"
        inputs.extend([d / "rows.parquet", d / "written.parquet"])
        for folder in ("written", "cands"):
            inputs.extend(sorted((d / "work" / folder).glob("*")))
    hashes = {str(path.resolve()): dict(bytes=path.stat().st_size, sha256=hash_file(path)) for path in inputs}
    doc = dict(
        version=1,
        builder="scripts/toys/challenge_f0_manifest.py",
        inputs=hashes,
        outputs=sizes,
        report=report,
        preparation=json.loads((EVIDENCE / "prepare.json").read_text())["result"],
    )
    draft = OUT / ".build.json.tmp"
    draft.write_text(json.dumps(doc, indent=2) + "\n")
    draft.replace(OUT / "build.json")
    if not (EVIDENCE / "build.json").exists():
        (EVIDENCE / "build.json").symlink_to(os.path.relpath(OUT / "build.json", EVIDENCE))
    return report


def slot_parity():
    # Execute release's own ordered-answer writer. The shared read-only identity lookup is a semantic substitute
    # only for its lock-taking cached metric_keys call; every supplied answer is already in that registered cache.
    from casmi.aligned import serve

    from casmi import submit
    from casmi.eval import candidates

    sys.path.insert(0, str(SUB))
    from local_eval import ranking

    staged = pl.read_parquet(EVIDENCE / "rows_stage.tmp.parquet").filter(pl.col("source") == "listed")
    known = staged.select(smiles="issued_smiles", key="metric_key").unique()
    assert not known["smiles"].is_duplicated().any()

    def lookup(smiles, workers):
        want = pl.DataFrame({"smiles": smiles}, schema={"smiles": pl.String})
        # Raw out-of-shortlist sentinel truth rows have no serving SMILES and occupy no output slot.
        out = want.join(known, on="smiles", how="left", validate="m:1")
        assert not want.drop_nulls("smiles").join(known, on="smiles", how="anti").height
        return out

    candidates.metric_keys = lookup
    got = []
    for i in (0, 1):
        ranked, _, _ = ranking((i, 2))
        short = (
            ranked.sort("qid", "score", "ik14", descending=[False, True, False])
            .group_by("qid", maintain_order=True)
            .head(500)
        )
        heads, report = serve.fuse(short.drop("smiles"), pl.read_parquet(SUB / f"i_w1_{i}/rows.parquet"), 2.0)
        baseline = ranked.update(heads.select(*KEYS, "score"), on=KEYS)
        # Include the entire W1 evaluation view in the independent issuance, including any off-shortlist truth stubs.
        out = (
            submit.top_answers(baseline, "score", 4)
            .with_columns(r=pl.int_ranges(1, pl.col("smiles").list.len() + 1, dtype=pl.UInt32))
            .explode(["smiles", "r"], empty_as_null=False)
            .join(known, on="smiles", how="left", validate="m:1", maintain_order="left")
        )
        got.append(out)
    actual = pl.concat(got).sort("qid", "r")
    ours = (
        staged.filter((pl.col("incumbent_rank") <= 25) & (pl.col("weight2_raw_rank") <= 100))
        .select("qid", r="incumbent_rank", key="metric_key")
        .sort("qid", "r")
    )
    diff = ours.join(
        actual.select("qid", "r", actual="key"), on=["qid", "r"], how="full", coalesce=True, validate="1:1"
    ).filter(~pl.col("key").eq_missing(pl.col("actual")))
    diff.write_parquet(EVIDENCE / "slot_differences.parquet")
    assert diff.is_empty(), f"{len(diff)} issued slot differences"
    return dict(
        verified_slots=ours.height,
        actual_slots=actual.height,
        nonempty_queries=actual["qid"].n_unique(),
        all_queries=2750,
        different_slots=len(diff),
        note="native release stage, actual complete pre-fusion evaluation ranking and top_answers",
    )


def main():
    phases = {
        "inventory": inventory,
        "prepare": prepare,
        "graphs": derive_graphs,
        "keys": derive_keys,
        "parity": slot_parity,
        "finish": finish,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=list(phases))
    args = parser.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    with Scope(interval=0.1, whole=True) as scope:
        result = phases[args.phase]()
    (EVIDENCE / f"{args.phase}.json").write_text(
        json.dumps(dict(result=result, scope=scope.report(), main=process()), indent=2) + "\n"
    )
    print(result, flush=True)


if __name__ == "__main__":
    main()
