"""A complete independently issued catalogue + C2 pool. Keep emissions even when a bag has no truth hit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import write_part
from casmi.denovo.tokens import Vocab
from casmi.receipt import file_digest
from scripts.hardneg import judge


def nominees(owners, cat, c2, protected):
    raw_catalogue = cat.select(
        *judge.PHYSICAL,
        issuer=pl.lit("blind_catalogue_top96"),
        source=pl.lit("formula_isomer"),
        producer="issuer",
        rank="blind_rank",
        kind=pl.lit(0),
        hypothesis="formula",
        candidate_formula="formula",
    )
    raw_c2 = c2.select(
        *judge.PHYSICAL,
        issuer=pl.lit("c2_emission"),
        source=pl.col("source"),
        producer=pl.col("producer"),
        rank=pl.col("rank"),
        kind=pl.lit(2),
        hypothesis="native_hypothesis_formula",
        candidate_formula=pl.col("candidate_formula"),
    )
    attempts = (
        pl.concat([raw_catalogue, raw_c2], how="vertical_relaxed")
        .join(owners.select("bag", "bag_id", "truth_key", "formula"), on="bag_id", how="left", validate="m:1")
        .with_columns(
            embargoed=pl.col("metric_key").is_in(protected),
            is_true=pl.col("metric_key") == pl.col("truth_key"),
        )
    )
    if attempts["bag"].null_count():
        raise ValueError("unbound independent issuer owner")
    usable = attempts.filter(pl.col("metric_key").is_not_null() & ~pl.col("embargoed"))
    # Query-independent representative among all concrete issuers: catalogue, then native writer order.
    one = (
        usable.sort("bag", "metric_key", "kind", "rank", "smiles")
        .unique(judge.IDENTITY, keep="first", maintain_order=True)
        .with_columns(
            graph_sid=pl.lit(None, pl.UInt64),
            native_hypothesis_formula=pl.col("hypothesis"),
            prov=pl.col("kind").cast(pl.Int64),
        )
    )
    origins = usable.group_by(judge.IDENTITY).agg(pl.col("issuer").unique().sort().alias("issuers"))
    return attempts, one.join(origins, on=judge.IDENTITY, validate="1:1", maintain_order="left")


def catalogue_tokens(cat):
    source = Path("data/tmp/v13/execution_root_v4/arrays")
    vocab = Vocab(tuple(json.loads(Path("data/denovo/corpus/vocab.json").read_text())["tokens"]))
    target = json.loads(Path("data/aligned/wpack2/vocab.json").read_text())["tokens"]
    if list(vocab.tokens) != target:
        raise ValueError("historical catalogue encoding does not match c2 vocabulary")
    packed = np.load(source / "tokens.npy", mmap_mode="r")
    found = {}
    for smiles, i in cat.select("smiles", "frozen_row").unique("smiles").iter_rows():
        padded = packed[i]
        seq = padded[padded != vocab.pad].astype(np.uint8)
        if not len(seq) or seq[0] != vocab.bos or seq[-1] != vocab.eos or vocab.decode(seq) != smiles:
            raise ValueError("raw catalogue spelling bytes differ from nominated physical string")
        found[smiles] = seq
    return found


def build(store, iterations, out, owners, graphs, cat, emitted, protected, archives, c2_denominator):
    attempts, rows = nominees(owners, cat, emitted, protected)
    # Existing graph SIDs from the historical arm remain valid; only missing physical spellings hit the graph registry.
    known = graphs.select("smiles", "graph_sid", "graph_available").unique("smiles")
    known_rows = rows.drop("graph_sid").join(known, on="smiles", how="inner", validate="m:1")
    residual = rows.join(known.select("smiles"), on="smiles", how="anti")
    if len(residual):
        missing, _ = judge.bind_graphs(residual)
        resolved = pl.concat([known_rows, missing.select(known_rows.columns)]).sort("bag", "metric_key")
    else:
        resolved = known_rows.sort("bag", "metric_key")
    prepared = judge.prepare_side(
        store,
        iterations,
        out,
        Path("data/aligned/wpack2"),
        physical_roster=(owners, resolved),
        archives=archives,
        declared_pool=True,
        stored_tokens=catalogue_tokens(cat),
    )
    native = pl.read_parquet(out / "pairs.parquet").with_row_index("feature_row")
    denominator = (
        owners.select("bag_id", "bag", "fold", "e180")
        .join(
            attempts.group_by("bag_id").agg(
                pl.len().alias("producer_rows"),
                pl.col("metric_key").null_count().alias("unkeyed"),
                pl.col("embargoed").sum().alias("embargoed"),
            ),
            on="bag_id",
            how="left",
        )
        .join(
            resolved.group_by("bag_id").agg(
                pl.len().alias("eligible_keys"),
                pl.col("is_true").sum().alias("hits"),
                (~pl.col("graph_available")).sum().alias("unavailable_graphs"),
            ),
            on="bag_id",
            how="left",
        )
        .join(native.group_by("bag_id").len().rename({"len": "native_pairs"}), on="bag_id", how="left")
    )
    den = c2_denominator.select("bag_id", c2_status="status", c2_emitted="emitted", c2_keyed="keyed")
    if not den.select("bag_id").sort("bag_id").equals(owners.select("bag_id").sort("bag_id")):
        raise ValueError("independent C2 attempt ledger differs from selected bag cohort")
    denominator = denominator.join(den, on="bag_id", validate="1:1", maintain_order="left").with_columns(
        c2_trajectories=pl.when(pl.col("c2_status") == "decoded").then(512).otherwise(0)
    )
    cols = [
        "producer_rows",
        "unkeyed",
        "embargoed",
        "eligible_keys",
        "hits",
        "unavailable_graphs",
        "native_pairs",
    ]
    denominator = denominator.with_columns(pl.col(cols).fill_null(0)).with_columns(
        strict_eligible=(pl.col("c2_status") == "decoded")
        & (pl.col("hits") == 1)
        & (pl.col("eligible_keys") >= 2)
        & (pl.col("unkeyed") == 0)
        & (pl.col("unavailable_graphs") == 0)
        & (pl.col("eligible_keys") == pl.col("native_pairs"))
    )
    native = native.join(
        denominator.select("bag_id", "fold", "e180", "strict_eligible"),
        on="bag_id",
        validate="m:1",
        maintain_order="left",
    ).with_columns(strict_provenance=pl.lit(True), kind_available=pl.col("strict_eligible"))
    graph_rows = (
        resolved.join(
            denominator.select("bag_id", "fold", "e180", "strict_eligible"),
            on="bag_id",
            validate="m:1",
            maintain_order="left",
        )
        .join(
            native.select(*judge.PHYSICAL, "feature_row"),
            on=judge.PHYSICAL,
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .with_row_index("graph_pair")
    )
    write_part(native, out / "pairs.parquet")
    write_part(graph_rows, out / "graph_pairs.parquet")
    write_part(owners, out / "graph_bags.parquet")
    write_part(denominator, out / "denominator.parquet")
    write_part(attempts, out / "emissions.parquet")
    write_part(owners.select("bag_id", "formula", "fold"), out / "folds.parquet")
    write_part(
        native.select("feature_row", *judge.PHYSICAL, "hypothesis", "c", "spelling", "graph_sid"),
        out / "row_order.parquet",
    )
    reasons = denominator.select(
        c2_incomplete=pl.col("c2_status") != "decoded",
        unhit=pl.col("hits") == 0,
        unresolved=pl.col("unkeyed") > 0,
        no_rival=pl.col("eligible_keys") < 2,
        missing_graph=pl.col("unavailable_graphs") > 0,
        unreadable_drawing=pl.col("eligible_keys") != pl.col("native_pairs"),
    )
    issued = attempts.filter(pl.col("metric_key").is_not_null() & ~pl.col("embargoed")).unique(
        [*judge.IDENTITY, "issuer"]
    )
    shared = resolved.filter(pl.col("issuers").list.len() > 1)
    return {
        "preparation": prepared,
        "pre_read_failure_bags": reasons.sum().row(0, named=True),
        "overlapping_causes": reasons.group_by(reasons.columns).len().sort(reasons.columns).to_dicts(),
        "all_issuer_keys": issued.group_by("issuer", "is_true").len().sort("issuer", "is_true").to_dicts(),
        "multi_issuer_keys": len(shared),
        "multi_issuer_truths": shared.filter("is_true").height,
        "graphs": len(resolved),
        "native_pairs": len(native),
        "bags": len(owners),
        "strict_bags": int(denominator["strict_eligible"].sum()),
        "hit_bags": int(denominator["hits"].sum()),
        "unkeyed": int(denominator["unkeyed"].sum()),
        "embargoed": int(denominator["embargoed"].sum()),
        "complete_support": native.filter("strict_eligible")
        .group_by("kind", "is_true")
        .len()
        .sort("kind", "is_true")
        .to_dicts(),
        "all_support": graph_rows.group_by("kind", "is_true").len().sort("kind", "is_true").to_dicts(),
        "pairs_sha256": file_digest(out / "pairs.parquet")["sha256"],
        "graph_pairs_sha256": file_digest(out / "graph_pairs.parquet")["sha256"],
        "canonical_order_sha256": file_digest(out / "row_order.parquet")["sha256"],
    }
