"""Bind archived same-formula and W1 seed-exchange TRAIN candidates to their exact writer bags.

prepare projects native scores and physical spellings, reusing signed keys; finish resolves remaining
spellings through the shared metric cache and joins the admitted training bag registry. The 1024
preselected full rosters retain the archive's complete finite scored draw (up to 96 per origin).
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi.receipt import file_digest
from casmi.usage import Scope, Workers, process

SOURCES = {
    "catalogue": ("formula_isomer", "c5@3000:formula-catalogue-96:canonical-conditional-logp"),
    "reach": ("search_pool", "c5@3000:w1-seed-exchange-v7-96:canonical-conditional-logp"),
}


def digest(path):
    return file_digest(path)["sha256"]


def write_frame(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.replace(path)


def decode(store, rows, vocab):
    """The exact archived token sequence on which the score was evaluated."""
    off = np.load(store / "off.npy", mmap_mode="r")
    tok = np.load(store / "tok.npy", mmap_mode="r")
    lo, hi = off[rows], off[rows + 1]
    if not ((hi - lo >= 3).all() and (tok[lo] == 1).all() and (tok[hi - 1] == 2).all()):
        raise ValueError(f"invalid spelling boundary in {store}")
    return ["".join(vocab[i] for i in tok[a + 1 : b - 1].tobytes()) for a, b in zip(lo, hi, strict=True)]


def project(data, limit, full_count):
    contests = data / "aligned/contests"
    own = (
        pl.read_parquet(
            contests / "own/table.parquet", columns=["mol", "is_true", "ik14", "canon", "prior", "e180"]
        )
        .filter("is_true")
        .select(
            pl.col("mol").cast(pl.UInt32),
            "e180",
            truth=pl.col("ik14").str.strip_prefix("t:"),
            own_canon="canon",
            own_prior="prior",
        )
    )
    if own["mol"].n_unique() != len(own):
        raise ValueError("own store lacks one positive per owner")
    # Select full bags before observing candidate counts, keys or scores, evenly across native halves.
    own = own.sort(pl.col("mol").hash(seed=447601), "mol").with_columns(
        full_pool=pl.int_range(pl.len()).over("e180") < full_count // 2
    )
    projected = []
    for native, (source, producer) in SOURCES.items():
        store = contests / native
        meta = json.loads((store / "meta.json").read_text())
        if (meta["source"], Path(meta["run"]).name, meta["step"]) != (native, "c5", 3000):
            raise ValueError(f"unexpected source or checkpoint for {store}")
        vocab = json.loads((contests / (native + "_rows") / "vocab.json").read_text())["tokens"]
        if vocab[:3] != ["<pad>", "<bos>", "<eos>"]:
            raise ValueError("unrecognized archive vocabulary")
        first = np.load(store / "first.npy", mmap_mode="r")
        rows = (
            pl.scan_parquet(store / "table.parquet", row_index_name="native_row")
            .join(own.lazy(), on=["mol", "e180"], how="inner")
            .select(
                "native_row",
                "contest",
                "mol",
                "mol_id",
                "is_true",
                "ik14",
                "order",
                "canon",
                "prior",
                "truth",
                "own_canon",
                "own_prior",
                "full_pool",
            )
            .collect()
        )
        rows = rows.with_columns(
            native_rank=pl.col("native_row") - pl.Series(first[rows["contest"].to_numpy()]).cast(pl.UInt32)
        )
        truth = rows.filter("is_true")
        if (
            len(truth) != len(own)
            or truth.filter(
                (pl.col("ik14").str.strip_prefix("t:") != pl.col("truth")) | (pl.col("native_rank") != 0)
            ).height
        ):
            raise ValueError(f"{native} does not share all own positive identities")
        # Rebatched floating-point reductions may differ slightly at the same C5 checkpoint.
        if truth.select(
            ((pl.col("canon") - pl.col("own_canon")).abs() > 1e-3).any()
            | ((pl.col("prior") - pl.col("own_prior")).abs() > 1e-3).any()
        ).item():
            raise ValueError(f"{native} native scores do not match own-score positive controls")
        rows = rows.filter(pl.col("full_pool") | (pl.col("native_rank") <= limit))
        scored = rows.with_columns(
            smiles=pl.Series(decode(store, rows["native_row"].to_numpy(), vocab)),
            source=pl.lit(source),
            producer=pl.lit(producer),
        )
        projected.append(scored.drop("contest", "own_canon", "own_prior"))
    return pl.concat(projected)


def catalogue_keys(data, rows):
    """Only use corpus-key sidecar entries when the actual scored drawing matches literally."""
    frozen = data / "tmp/v13/execution_root_v4/arrays"
    corpus_path = data / "denovo/corpus/corpus.parquet"
    manifest = json.loads((frozen / "manifest.json").read_text())
    if (
        digest(corpus_path) != manifest["inputs"]["corpus.parquet"]
        or digest(frozen / "keys.npy") != manifest["outputs"]["keys.npy"]
    ):
        raise ValueError("unbound corpus metric-key array")
    idx = (
        rows.filter((pl.col("source") == "formula_isomer") & ~pl.col("is_true"))
        .select("order", "smiles")
        .unique()
    )
    if idx["order"].min() < 0:
        raise ValueError("negative catalogue address")
    # 'order' indexes the filtered prior. erow is a different identifier. Preserve physical row
    # position in the frozen parquet for lookup in the unfiltered metric-key sidecar.
    corpus = (
        pl.scan_parquet(corpus_path, row_index_name="frozen_row")
        .filter(~pl.col("excluded"))
        .select("frozen_row", "smiles", "formula")
        .with_row_index("order")
        .join(idx.lazy().select(pl.col("order").cast(pl.UInt32)).unique(), on="order", how="semi")
        .collect()
    )
    x = idx.join(corpus.rename({"smiles": "corpus_smiles"}), on="order", how="left", validate="m:1")
    if x["frozen_row"].null_count():
        raise ValueError("catalogue prior row outside frozen prefix")
    key_array = np.load(frozen / "keys.npy", mmap_mode="r")
    named = x.with_columns(metric_key=pl.Series(key_array[x["frozen_row"].to_numpy()]).cast(pl.String))
    return (
        named.filter(
            (pl.col("smiles") == pl.col("corpus_smiles")) & (pl.col("metric_key").str.len_chars() == 14)
        )
        .select("smiles", "metric_key")
        .unique(),
        corpus.select("order", "formula").rename({"formula": "candidate_formula"}),
    )


def key_lookup(data, want):
    """Actual drawings only. A graph SID or an as-drawn digest is not a metric key."""
    from casmi.eval.candidates import LEGACY_KEY_CACHE as KEY_CACHE

    parts = sorted(KEY_CACHE.glob("*.parquet"))
    cache = (
        (
            pl.scan_parquet(parts)
            .select("smiles", metric_key="key")
            .join(want.lazy(), on="smiles", how="semi")
            .unique()
            .collect(engine="streaming")
        )
        if parts
        else pl.DataFrame(schema={"smiles": pl.String, "metric_key": pl.String})
    )
    remaining = want.join(cache, on="smiles", how="anti")
    # Some stored metric keys describe an identity with a different physical spelling. Join literally.
    manifest = (
        pl.scan_parquet(data / "eval_lists/v1/structures.parquet")
        .join(remaining.lazy(), on="smiles", how="semi")
        .select("smiles", "metric_key")
        .filter(pl.col("metric_key").is_not_null())
        .unique()
        .collect()
    )
    keys = pl.concat([cache, manifest])
    if keys["smiles"].n_unique() != len(keys):
        raise ValueError("conflicting key for same physical spelling")
    return keys


def prepare(args):
    rows = project(args.data, args.limit, args.full_bags)
    known, formulas = catalogue_keys(args.data, rows)
    want = rows.select("smiles").unique().join(known, on="smiles", how="anti")
    known = pl.concat([known, key_lookup(args.data, want)]).unique()
    if known["smiles"].n_unique() != len(known):
        raise ValueError("same spelling assigned conflicting keys")
    rows = rows.join(known, on="smiles", how="left").join(
        formulas.with_columns(source=pl.lit("formula_isomer")), on=["order", "source"], how="left"
    )
    # Do not infer a positive's metric key from its training label: the scored raw spelling
    # also needs a certified physical identity. It is checked against the label in finish.
    write_frame(rows, args.out / "projected.parquet")
    remaining = (
        rows.filter(pl.col("metric_key").is_null())
        .select("smiles", "full_pool")
        .group_by("smiles")
        .agg(pl.col("full_pool").any())
    )
    write_frame(remaining, args.out / "unresolved.parquet")
    return {
        "candidate_rows": len(rows),
        "missing_distinct": len(remaining),
        "full_pool_missing_distinct": remaining["full_pool"].sum(),
        "per_source": rows.group_by("source")
        .agg(pl.len(), pl.col("metric_key").is_not_null().sum().alias("known_rows"))
        .to_dicts(),
    }


def enrich(args):
    """Bounded joins for exact physical identities omitted by the shared SMILES cache."""
    rows = pl.read_parquet(
        args.out / "projected.parquet", columns=["smiles", "metric_key", "source", "mol_id", "order"]
    )
    missing = rows.filter(pl.col("metric_key").is_null())
    want = missing.select("smiles").unique()
    mapped = []
    matched = {}
    for path in ("corpus/structures.parquet", "library/structures.parquet"):
        k = (
            pl.scan_parquet(args.data / path)
            .select("smiles", "key")
            .join(want.lazy(), on="smiles", how="semi")
            .drop_nulls("key")
            .unique()
            .collect(engine="streaming")
        )
        mapped.append(k)
        want = want.join(k, on="smiles", how="anti")
        matched[path] = len(k)
    frozen = args.data / "tmp/v13/execution_root_v4/arrays"
    prior = (
        pl.scan_parquet(args.data / "denovo/corpus/corpus.parquet", row_index_name="frozen_row")
        .select("smiles", "frozen_row")
        .join(want.lazy(), on="smiles", how="semi")
        .collect(engine="streaming")
    )
    normalized = np.load(frozen / "keys.npy", mmap_mode="r")[prior["frozen_row"].to_numpy()]
    prior = (
        prior.select("smiles", key=pl.Series(normalized).cast(pl.String))
        .filter(pl.col("key").str.len_chars() == 14)
        .unique()
    )
    mapped.append(prior)
    matched["frozen_prior"] = len(prior)
    # The sealed generator calculates metric keys for the owner's-skeleton subset, independently
    # of the c5 draw. Its (mol_id, order) addresses exactly the edit copied into reach_rows.
    known = (
        pl.scan_parquet(args.data / "decoys/reach/splits/parts_v7/sealed/rows.parquet")
        .select("mol_id", pl.col("order").cast(pl.Int32), "key")
        .drop_nulls("key")
        .collect(engine="streaming")
    )
    signed = (
        missing.filter(pl.col("source") == "search_pool")
        .join(known, on=["mol_id", "order"], validate="m:1")
        .select("smiles", "key")
        .unique()
    )
    mapped.append(signed)
    matched["native_sealed"] = len(signed)
    union = pl.concat(mapped).unique()
    if union["smiles"].n_unique() != len(union):
        raise ValueError("conflicting source keys for a literal spelling")
    write_frame(union, args.out / "resolved-registered-0.parquet")
    return {
        "counts": matched,
        "distinct_reused": len(union),
        "unresolved_before": len(missing.select("smiles").unique()),
    }


def resolve(args):
    """Materialize the still-unknown, actually requested drawings once in the shared cache."""
    from casmi.eval.candidates import metric_keys

    destination = args.out / f"resolved-{args.keys}-{args.sample}.parquet"
    if destination.exists():
        stored = pl.read_parquet(destination)
        return {
            "requested": len(stored),
            "returned": len(stored),
            "failed": stored["key"].null_count(),
            "reused_stage": True,
        }
    rows = pl.read_parquet(
        args.out / "projected.parquet", columns=["mol", "smiles", "metric_key", "is_true", "full_pool"]
    )
    if args.bags.exists():
        rows = rows.join(pl.read_parquet(args.bags, columns=["mol"]), on="mol", how="semi")
    missing = rows.filter(pl.col("metric_key").is_null())
    if args.keys == "full":
        missing = missing.filter(pl.col("full_pool") | pl.col("is_true"))
    want = missing.select("smiles").unique()
    for known in sorted(args.out.glob("resolved-*.parquet")):
        want = want.join(pl.read_parquet(known, columns=["smiles"]), on="smiles", how="anti")
    want = want.sort(pl.col("smiles").hash(seed=447602))
    if args.sample:
        want = want.head(args.sample)
    start = time.monotonic()
    known = metric_keys(want["smiles"].to_list(), workers=args.workers)
    write_frame(known, destination)
    return {
        "requested": len(want),
        "returned": len(known),
        "failed": known["key"].null_count(),
        "seconds": time.monotonic() - start,
    }


def measured_key_batch(smiles, usage_dir):
    """Record a worker's cumulative process() after each batch; only the last sample per PID is summed."""
    from casmi.chem import metric_key

    keys = [(metric_key(s),) for s in smiles]
    stats = process()
    (Path(usage_dir) / f"{stats['pid']}.json").write_text(json.dumps(stats))
    return keys


def signed_keys(missing, args):
    from casmi.cache import cached_values
    from casmi.eval.candidates import LEGACY_KEY_CACHE as KEY_CACHE

    workers = Workers()
    with TemporaryDirectory(dir=args.out, prefix=".key-usage-") as usage_dir:
        keys = cached_values(
            KEY_CACHE,
            missing["smiles"].unique().to_list(),
            partial(measured_key_batch, usage_dir=usage_dir),
            {"key": pl.String},
            workers=args.workers,
            chunk=128,
        )
        for path in Path(usage_dir).glob("*.json"):
            workers.add(json.loads(path.read_text()))
    return keys.unique().rename({"key": "computed_key"}), workers.report()


def finish(args):
    rows = pl.read_parquet(args.out / "projected.parquet")
    bags = pl.read_parquet(args.bags, columns=["mol", "mol_id", "truth_key", "bag_id", "formula"])
    if bags["mol"].n_unique() != len(bags) or bags["bag_id"].n_unique() != len(bags):
        raise ValueError("ambiguous training registry")
    rows = rows.join(bags, on=["mol", "mol_id"], how="inner", validate="m:1")
    if rows["bag_id"].n_unique() != len(bags) or rows.filter(pl.col("truth") != pl.col("truth_key")).height:
        raise ValueError("native owner does not bind admitted bag registry")
    resolved = sorted(args.out.glob("resolved-*.parquet"))
    if resolved:
        available = pl.read_parquet(resolved).unique().rename({"key": "reused_key"})
        rows = (
            rows.join(available, on="smiles", how="left", validate="m:1")
            .with_columns(metric_key=pl.coalesce("metric_key", "reused_key"))
            .drop("reused_key")
        )
    missing = rows.filter(pl.col("metric_key").is_null())
    if args.keys == "full":
        missing = missing.filter(pl.col("full_pool") | pl.col("is_true"))
    worker_stats = Workers().report()
    if args.keys in ("all", "full") and len(missing):
        computed, worker_stats = signed_keys(missing, args)
        rows = (
            rows.join(computed, on="smiles", how="left", validate="m:1")
            .with_columns(metric_key=pl.coalesce("metric_key", "computed_key"))
            .drop("computed_key")
        )
    wrong = rows.filter(
        pl.col("is_true") & pl.col("metric_key").is_not_null() & (pl.col("metric_key") != pl.col("truth_key"))
    )
    # Some legacy corpus labels refer to a different drawing; reporting those bags is safer than
    # attaching their native truth likelihood to an unmatched target.
    bad = (
        rows.filter(
            pl.col("is_true")
            & (pl.col("metric_key").is_null() | (pl.col("metric_key") != pl.col("truth_key")))
        )
        .select("bag_id")
        .unique()
    )
    excluded = pl.read_parquet(args.excluded_keys, columns=["metric_key"]).unique()
    if len(bags.join(excluded, left_on="truth_key", right_on="metric_key", how="semi")):
        raise ValueError("training registry admitted a held-out identity")
    bound = rows.join(bad, on="bag_id", how="anti")
    held = bound.join(excluded, on="metric_key", how="semi")
    bound = bound.join(excluded, on="metric_key", how="anti")
    # A row with no signed physical identity is not a complete search roster. Keep its
    # certified alternatives for bootstrap, and downgrade that bag's full-roster flag.
    incomplete = bound.filter(pl.col("full_pool") & pl.col("metric_key").is_null()).select("bag_id").unique()
    full_pool_missing = bound.filter("full_pool")["metric_key"].null_count()
    bound = bound.with_columns(
        full_pool=pl.col("full_pool") & ~pl.col("bag_id").is_in(incomplete["bag_id"].implode())
    )
    alias = bound.filter(~pl.col("is_true") & (pl.col("metric_key") == pl.col("truth_key")))
    signed = (
        bound.filter(
            pl.col("metric_key").str.contains("^[A-Z]{14}$")
            & (pl.col("is_true") | (pl.col("metric_key") != pl.col("truth_key")))
        )
        .with_columns(candidate_formula=pl.when("is_true").then("formula").otherwise("candidate_formula"))
        .sort(["bag_id", "source", "native_rank"])
        .unique(["bag_id", "source", "metric_key"], keep="first", maintain_order=True)
        .with_columns(
            rank=pl.int_range(0, pl.len(), dtype=pl.UInt32).over(["bag_id", "source"]),
            score_margin=pl.col("canon")
            - pl.col("canon").filter(pl.col("is_true")).first().over(["bag_id", "source"]),
        )
    )
    if signed.filter(pl.col("is_true") != (pl.col("rank") == 0)).height:
        raise ValueError("signed pool lost native positive rank")
    signed = signed.select(
        "bag_id",
        "metric_key",
        "smiles",
        "is_true",
        "source",
        "producer",
        "canon",
        "prior",
        "score_margin",
        "candidate_formula",
        pl.col("formula").alias("native_hypothesis_formula"),
        "rank",
        "native_row",
        "native_rank",
        "order",
        "full_pool",
    )
    proposals = signed.filter(~pl.col("is_true") & (pl.col("rank") <= args.limit)).select(
        "bag_id",
        "metric_key",
        "smiles",
        "source",
        "producer",
        "rank",
        "score_margin",
        "candidate_formula",
        "native_hypothesis_formula",
    )
    write_frame(signed, args.out / "pool.parquet")
    write_frame(proposals, args.out / "observations.parquet")
    contests = args.data / "aligned/contests"
    files = [args.bags, args.excluded_keys, args.out / "pool.parquet", args.out / "observations.parquet"]
    files += [
        contests / origin / f
        for origin in SOURCES
        for f in ("table.parquet", "meta.json", "off.npy", "tok.npy", "first.npy")
    ]
    files += [contests / (origin + "_rows") / f for origin in SOURCES for f in ("build.json", "vocab.json")]
    files += [contests / "own" / f for f in ("meta.json", "table.parquet")]
    files += [
        p
        for p in [
            args.data / "tmp/v13/execution_root_v4/arrays/manifest.json",
            args.data / "decoys/reach/splits/parts_v7/sealed/manifest.json",
            args.out / "preflight.json",
            args.out / "registered.json",
            args.bags.parent / "bag_binding.json",
        ]
        if p.exists()
    ]
    checkpoint = Path(json.loads((contests / "catalogue/meta.json").read_text())["run"]) / "best.pt"
    files.append(checkpoint)
    return {
        "rows": len(proposals),
        "bags": proposals["bag_id"].n_unique(),
        "positive_key_mismatch_bags": wrong["bag_id"].n_unique(),
        "unsigned_positive_bags": len(bad),
        "heldout_candidate_rows": len(held),
        "native_negative_truth_alias_rows": len(alias),
        "missing_key_rows": bound["metric_key"].null_count(),
        "full_pool_missing_key_rows": full_pool_missing,
        "incomplete_full_bags": len(incomplete),
        "full_pool_bags": signed.filter("full_pool")["bag_id"].n_unique(),
        "per_source": proposals.group_by("source")
        .agg(pl.len(), pl.col("bag_id").n_unique().alias("bags"))
        .to_dicts(),
        "pool_counts": signed.group_by("source", "full_pool", "is_true").len().to_dicts(),
        "key_workers": worker_stats,
        "key_policy": args.keys,
        "cap_per_source": args.limit,
        "full_bag_draw": args.full_bags,
        "signed_inputs": {str(p): digest(p) for p in files},
        "outputs": {
            key: file_digest(path)
            for key, path in {
                "bags": args.bags,
                "excluded_keys": args.excluded_keys,
                "observations": args.out / "observations.parquet",
                "pool": args.out / "pool.parquet",
            }.items()
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    experiment = Path("data/tmp/hardneg_20261120")
    ap.add_argument("phase", choices=["prepare", "enrich", "resolve", "finish"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=experiment / "retrieval")
    ap.add_argument("--bags", type=Path, default=experiment / "own/registry_v2/bags.parquet")
    ap.add_argument(
        "--excluded-keys", type=Path, default=experiment / "own/registry_v2/excluded_keys.parquet"
    )
    ap.add_argument("--sample", type=int, default=0, help="profile this many new keys in resolve")
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--full-bags", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keys", choices=["known", "full", "all"], default="all")
    args = ap.parse_args()
    if not 0 < args.limit <= 96 or args.full_bags < 0 or args.full_bags % 2:
        ap.error("limit must be 1..96 and full-bags must be a nonnegative even number")
    args.out.mkdir(parents=True, exist_ok=True)
    with Scope(whole=True) as scope:
        result = {"prepare": prepare, "enrich": enrich, "resolve": resolve, "finish": finish}[args.phase](
            args
        )
    result.update(scope=scope.report(), main=process())
    receipt = (
        args.out
        / {
            "prepare": "preflight.json",
            "enrich": "registered.json",
            "resolve": f"resolve-{args.keys}-{args.sample}.json",
            "finish": "binding.json",
        }[args.phase]
    )
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
