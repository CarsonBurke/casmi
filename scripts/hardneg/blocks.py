"""Combine the same logical training arm across immutable, disjoint cohort blocks."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from casmi.receipt import file_digest
from scripts.hardneg import judge


def reader_identity(binding):
    """Compare the scored layout, numeric runtime and precision; archived adapters can be byte-distinct."""
    runtime = dict(binding.get("runtime") or {})
    # The signed first128 adapter and bcbedf1 have identical Python ASTs for read_terms,
    # _read_terms_locked and _read_cpu; bcbedf1 extracted the separate pre-read literal spelling cache.
    original = "99a932b63c5d141a7b175c112d8e54a844994d009285175e3e8df3b6e46d20c5"
    lexical_refactor = "beb2f19d3e1e4455a641add98863b91335f257d3a5200d2faea558f935d5117d"
    if runtime.get("adapter") == lexical_refactor:
        runtime["adapter"] = original
    return binding["checkpoint_sha256"], binding.get("device"), runtime, binding["inputs"]["cands/vocab.json"]


def _blocks(sides):
    """Read the signed owner denominator, including lists ineligible for supervised learning."""
    seen = set()
    expected = None
    if not sides:
        raise ValueError("at least one signed cohort block is required")
    for block, item in enumerate(sides):
        side = Path(item)
        blind = side.name == "blind"
        root = side.parent if blind else side
        if (root / "RETIRED.json").exists():
            raise ValueError("this side was retired before training use")
        manifest = json.loads((root / "side.json").read_text())
        prefix = "blind/" if blind else ""
        cohort = manifest["inputs"]["selection"]["sha256"]
        identity = (
            blind,
            manifest["graph_cache"],
            manifest["inputs"]["guard_parent"],
            manifest["inputs"]["protected_keys"],
        )
        if expected is not None and identity != expected:
            raise ValueError("blocks must share a logical arm, graph store and external embargo")
        expected = identity
        for name in ("graph_bags.parquet", "graph_pairs.parquet", "pairs.parquet"):
            if manifest["files"][prefix + name] != file_digest(side / name):
                raise ValueError(f"block no longer has its signed {name}")
        owners = pl.read_parquet(side / "graph_bags.parquet")
        ids = set(owners["bag_id"])
        if len(ids) != len(owners) or seen.intersection(ids):
            raise ValueError("cohort blocks must have disjoint physical owners")
        seen.update(ids)
        count = manifest["independent_pool"]["native_pairs"] if blind else manifest["pairs"]
        yield side, owners, block, cohort, count


def _rows(rows, block, cohort, pair_start, bag_start):
    return rows.with_columns(
        block=pl.lit(block, pl.UInt32),
        cohort=pl.lit(cohort),
        local_bag=pl.col("bag"),
        bag=(pl.col("bag").cast(pl.UInt64) + bag_start),
        local_feature_row=pl.col("feature_row"),
        feature_row=(pl.col("feature_row").cast(pl.UInt64) + pair_start),
    )


def combined_graph_roster(sides):
    """Return (bags, graphs); graph_sid and ordered corpus spectra directly index their shared stores."""
    parts, owner_parts = [], []
    pair_start = bag_start = 0
    for side, owners, block, cohort, pairs in _blocks(sides):
        if sorted(owners["bag"]) != list(range(len(owners))):
            raise ValueError("local owner indices disagree with the signed denominator")
        rows = pl.read_parquet(side / "graph_pairs.parquet")
        parts.append(
            _rows(rows, block, cohort, pair_start, bag_start).rename({"graph_pair": "local_graph_pair"})
        )
        owner_parts.append(
            owners.with_columns(
                block=pl.lit(block, pl.UInt32),
                cohort=pl.lit(cohort),
                local_bag=pl.col("bag"),
                bag=(pl.col("bag").cast(pl.UInt64) + bag_start),
            )
        )
        pair_start += pairs
        bag_start += len(owners)
    graphs = pl.concat(parts).with_row_index("graph_pair")
    return pl.concat(owner_parts), graphs


def combined_pair_table(sides, device="cpu"):
    """Return eligible rows and a native PairTable. Offsets count every physical row, including masked rows."""
    import torch
    from casmi.aligned.head import PairTable

    parts, tokens, terms = [], [], []
    offsets = [torch.zeros(1, dtype=torch.long)]
    pair_start = token_start = bag_start = 0
    expected = None
    for side, owners, block, cohort, count in _blocks(sides):
        rows, table = judge.pair_table(side, "cpu")
        binding = json.loads((side / "read/read.json").read_text())
        identity = reader_identity(binding)
        if expected is not None and identity != expected:
            raise ValueError("cannot combine different token checkpoints, runtimes or vocabularies")
        if table.pairs != count:
            raise ValueError("native feature rows disagree with their source block")
        expected = identity
        parts.append(_rows(rows, block, cohort, pair_start, bag_start))
        tokens.append(table.tokens)
        terms.append(table.terms)
        offsets.append(table.off[1:] + token_start)
        pair_start += table.pairs
        token_start += len(table.tokens)
        bag_start += len(owners)
    combined = PairTable(
        torch.cat(tokens).to(device), torch.cat(terms).to(device), torch.cat(offsets).to(device)
    )
    return pl.concat(parts).sort("bag_id", "metric_key"), combined
