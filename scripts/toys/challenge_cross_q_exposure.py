"""Join the exact metric identities of wpack training rows to both writers' training exposure."""

import argparse
import json

import numpy as np
import polars as pl
from challenge_cross_q_eval import DATA, MAN, OUT, ROOT

from casmi.denovo.prepare_hash import digest
from casmi.usage import Scope

PACK = DATA / "aligned/wpack2"
SCORING = ROOT / "cross_writer/scoring"
FROZEN = DATA / "tmp/v13/execution_root_v4"
CORPUS = DATA / "denovo/corpus/corpus.parquet"


def verify_appended():
    """Audit the appended rows under the same definition as the full corpus metric-key cache."""
    from casmi.eval.candidates import metric_keys

    added = pl.read_parquet(PACK / "prior_added.parquet", columns=["key"])
    offsets = np.load(PACK / "prior_off.npy", mmap_mode="r")[-(len(added) + 1) :]
    tokens = np.load(PACK / "prior_tok.npy", mmap_mode="r")
    vocab = json.loads((PACK / "vocab.json").read_text())["tokens"]
    starts = offsets[:-1]
    stops = offsets[1:]
    assert (tokens[starts] == vocab.index("<bos>")).all() and (
        tokens[stops - 1] == vocab.index("<eos>")
    ).all()
    smiles = ["".join(vocab[t] for t in tokens[x + 1 : y - 1]) for x, y in zip(starts, stops, strict=True)]
    found = metric_keys(smiles, workers=1).rename({"key": "actual"})
    check = added.with_columns(smiles=pl.Series(smiles)).join(found, on="smiles", validate="m:1")
    assert len(check) == len(added)
    bad = check.filter(pl.col("actual").is_null() | (pl.col("actual") != pl.col("key")))
    return dict(
        appended=len(added),
        distinct_exact_strings=len(found),
        matches=len(added) - len(bad),
        discrepancies=bad.to_dicts(),
    )


def run():
    from casmi.chem import parse_formula

    def heavy(f):
        return tuple(sorted((k, v) for k, v in parse_formula(f).items() if k != "H"))

    keys_path = FROZEN / "arrays/keys.npy"
    proof = json.loads((FROZEN / "arrays/manifest.json").read_text())
    assert digest(CORPUS) == proof["inputs"]["corpus.parquet"]
    assert digest(keys_path) == proof["outputs"]["keys.npy"]
    assert digest(FROZEN / "source/src/casmi/chem.py") == digest(DATA.resolve().parent / "src/casmi/chem.py")
    corpus = pl.read_parquet(CORPUS, columns=["excluded", "ik14", "formula"])
    array = np.load(keys_path, mmap_mode="r")
    assert array.dtype == "S14" and len(array) == len(corpus) == proof["rows"]
    mask = ~corpus["excluded"].to_numpy()
    assert (array[~mask] == b"").all()
    prior = corpus.filter(pl.Series(mask))
    metric = array[mask]
    missing = metric == b""
    assert missing.sum() == 1
    unknown_heavy = {heavy(f) for f in prior.filter(pl.Series(missing))["formula"]}
    added = pl.read_parquet(PACK / "prior_added.parquet", columns=["key"])["key"]
    archived = np.load(PACK / "prior_key.npy", mmap_mode="r")
    prior_native = pl.concat([prior["ik14"], added])
    assert len(archived) == len(prior_native) == 8380876
    # Verify all row addresses with the identical base-26 uint64 encoding read by aligned.pack.key_ids.
    pos = 0
    for s in prior_native.to_frame().iter_slices(n_rows=131072):
        raw = np.frombuffer("".join(s.to_series()).encode(), np.uint8).reshape(-1, 14)
        indices = np.zeros(len(raw), dtype=np.uint64)
        for col in raw.T:
            indices = indices * np.uint64(26) + (col - 65)
        assert np.array_equal(indices, archived[pos : pos + len(raw)])
        pos += len(raw)
    old = np.load(DATA / "aligned/wpack/prior_key.npy", mmap_mode="r")
    assert len(old) == len(prior) and np.array_equal(old, archived[: len(old)])
    all_keys = pl.concat([pl.Series(metric).cast(pl.String), added]).alias("metric_key")
    truth = pl.read_parquet(MAN / "queries.parquet", columns=["key", "formula"]).rename({"key": "metric_key"})
    inventory = (
        pl.concat([pl.read_parquet(MAN / "rows.parquet", columns=["metric_key", "formula"]), truth])
        .drop_nulls("metric_key")
        .unique()
    )
    unknown = [f for f in inventory["formula"].drop_nulls().unique() if heavy(f) in unknown_heavy]
    wanted = inventory.group_by("metric_key").agg(
        (pl.col("formula").is_null() | pl.col("formula").is_in(unknown)).all().alias("unknown_prior_alias")
    )
    rows = all_keys.to_frame().with_row_index("row").join(wanted, on="metric_key", how="semi")
    idx = rows["row"].to_numpy()
    counts = np.load(SCORING / "training_draws.npz")
    assert len(archived) == len(counts["c2_synth_eligible"])
    old_syn = np.load(DATA / "aligned/synth/present.npy", mmap_mode="r").any(axis=1)
    c2_syn = counts["c2_synth_eligible"].copy()
    old_only = int((old_syn & ~c2_syn[: len(old)]).sum())
    c2_syn[: len(old)] |= old_syn
    focus = np.load(DATA / "tmp/basin_20261119/a1/focus.npy")
    restored = np.zeros(len(archived), dtype=bool)
    restored[focus] = True
    cols = {
        "c2_prior": np.ones(len(archived), dtype=bool),
        "c2_synth": c2_syn,
        "a_prior": counts["aprime_prior_eligible"],
        "a_synth": counts["aprime_synth_eligible"],
        "a_prior_seen": (counts["trunk_prior_draws"] > 0) | (counts["branch_prior_draws"] > 0),
        "a_synth_seen": (counts["trunk_synth_draws"] > 0) | (counts["branch_synth_draws"] > 0),
        "a_restored_seen": restored & (counts["branch_synth_draws"] > 0),
    }
    lookup = (
        rows.with_columns(pl.Series(k, a[idx]) for k, a in cols.items())
        .group_by("metric_key")
        .agg(
            pl.len().alias("prior_rows"),
            pl.col(*cols).any(),
        )
    )
    wanted = (
        wanted.join(lookup, on="metric_key", how="left", validate="1:1")
        .with_columns(pl.col(*cols).fill_null(False), pl.col("prior_rows").fill_null(0))
        .with_columns(certified_neither=~pl.col("c2_prior") & ~pl.col("unknown_prior_alias"))
    )
    wanted.sort("metric_key").write_parquet(OUT / "exposure.parquet")
    return dict(
        prior_total=len(archived),
        corpus=len(prior),
        prior_added=len(added),
        corpus_sha256=proof["inputs"]["corpus.parquet"],
        array_sha256=proof["outputs"]["keys.npy"],
        array_bytes=keys_path.stat().st_size,
        present_metric_rows=int((~missing).sum()) + len(added),
        unresolved_prior_rows=int(missing.sum()),
        unresolved_prior_formula=prior.filter(pl.Series(missing))["formula"].to_list(),
        matching_unknown_candidate_formulas=unknown,
        predecessor_synthetic_additions=old_only,
        candidate_and_truth_keys=len(wanted),
        matched_rows=len(rows),
        distinct_matched_keys=len(lookup),
        flags=wanted.select(pl.col(pl.Boolean).sum()).row(0, named=True),
        old_pretraining_c2="ws0 masks may further exclude evaluated truths from old prior/synthetic sampling; only union eligibility is used",
        scope="Prior and synthetic sampling across native address aliases sharing an exact competition key. A′ actual counts include trunk and branch, c2 is eligible only. The one missing key is unknown for that heavy-element composition.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-appended", action="store_true")
    args = parser.parse_args()
    with Scope(interval=0.1, whole=True) as scope:
        result = verify_appended() if args.verify_appended else run()
    path = OUT / ("added_spellings.json" if args.verify_appended else "exposure.json")
    path.write_text(json.dumps(dict(**result, usage=scope.report()), indent=2) + "\n")
