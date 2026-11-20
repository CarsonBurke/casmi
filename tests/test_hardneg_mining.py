import json
from types import SimpleNamespace

import polars as pl
import pytest

from casmi import hardneg
from scripts.hardneg.loop import proposal_binding, propose, refresh, score_binding, select_errors


def inputs():
    bags = pl.DataFrame({"bag_id": ["A", "B"], "truth_key": ["truth-a", "truth-b"]})
    rows = [
        ("A", "truth-a", "true1", 1.0),
        ("A", "truth-a", "true2", 4.0),
        ("A", "wrong", "candidate1", 5.0),
        ("A", "wrong", "candidate2", 6.0),
        ("A", "near", "candidate3", 4.0),
        ("A", "easy", "candidate4", 2.5),
        ("B", "truth-b", "true-b", 9.0),
        ("B", "wrong", "candidate2", 2.0),
    ]
    scores = pl.DataFrame(rows, schema=["bag_id", "metric_key", "smiles", "score"], orient="row")
    return bags, scores.drop("score"), scores.with_columns(model_id=pl.lit("round-zero"))


def test_refresh_mines_winning_identities_on_their_own_bag():
    bags, pool, scores = inputs()
    found, audit = select_errors(bags, pool, scores, judge="round-zero", per_bag=4)
    assert found.select("metric_key", "smiles", "score_margin", "rank", "source", "producer").rows() == [
        ("wrong", "candidate2", 2.0, 1, "judge_search", "round-zero"),
        ("near", "candidate3", 0.0, 2, "judge_search", "round-zero"),
    ]
    assert audit == {
        "scored_bags": 2,
        "scored_drawings": 8,
        "candidate_identities": 6,
        "rivals_at_or_above_truth": 2,
        "bags_with_errors": 1,
        "selected": 2,
    }
    smaller, _ = select_errors(bags, pool, scores.reverse(), judge="round-zero", per_bag=1)
    assert smaller["metric_key"].to_list() == ["wrong"]


def test_refresh_requires_positive_scores_and_identical_physical_candidate_rows():
    bags, pool, scores = inputs()
    with pytest.raises(ValueError, match="cover.*exactly"):
        select_errors(bags, pool, scores.slice(1), judge="round-zero", per_bag=8)
    no_truth = scores.filter(pl.col("metric_key") != "truth-a")
    with pytest.raises(ValueError, match="truth anchor"):
        select_errors(bags, no_truth.drop("score"), no_truth, judge="round-zero", per_bag=8)
    with pytest.raises(ValueError, match="unknown training bag"):
        select_errors(bags.head(1), pool, scores, judge="round-zero", per_bag=8)
    with pytest.raises(ValueError, match="different judge"):
        select_errors(
            bags,
            pool,
            scores.rename({"model_id": "checkpoint"}).with_columns(checkpoint=pl.lit("other")),
            judge="round-zero",
            per_bag=8,
        )


def test_refresh_requires_the_score_producers_actual_weights_and_snapshot(tmp_path):
    registry = hardneg.with_bag_ids(
        pl.DataFrame(
            {
                "mol_id": [9],
                "truth_key": ["t"],
                "truth_smiles": ["true"],
                "formula": ["C4H6O"],
                "lib": ["training"],
                "spectra": [[2, 5]],
            }
        )
    )
    bag = registry["bag_id"][0]
    empty = pl.DataFrame(schema=hardneg.NEGATIVE_SCHEMA)
    store = tmp_path / "store"
    hardneg.publish_round(
        store,
        0,
        registry,
        empty,
        excluded_keys=["holdout"],
        excluded_spectra=[99],
        inputs={"producer": "fixture"},
    )
    args = SimpleNamespace(
        store=store,
        iteration=1,
        trained_through=0,
        judge="judge-v1",
        per_bag=3,
        model=tmp_path / "model.bin",
        pool=tmp_path / "pool.parquet",
        scores=tmp_path / "scores.parquet",
        score_binding=tmp_path / "score_binding.json",
    )
    pool = pl.DataFrame({"bag_id": [bag, bag], "metric_key": ["t", "r"], "smiles": ["true", "rival"]})
    pool.write_parquet(args.pool)
    pool.with_columns(score=pl.Series([1.0, 2.0]), model_id=pl.lit(args.judge)).write_parquet(args.scores)
    args.model.write_bytes(b"judge-v1 exact weights")
    signature = score_binding(
        store=store, trained_through=0, judge=args.judge, model=args.model, pool=args.pool, scores=args.scores
    )
    args.score_binding.write_text(json.dumps(signature))
    args.model.write_bytes(b"different weights with the same name")
    with pytest.raises(ValueError, match="differs from its producer receipt"):
        refresh(args)
    assert not (store / "rounds" / "00000001").exists()
    args.model.write_bytes(b"judge-v1 exact weights")
    result = refresh(args)
    assert result["observations"] == 1
    assert result["inputs"]["selection"]["selected_outside_training_roster"] == 1
    assert refresh(args) == result

    # The next writer can introduce genuinely new drawings on this physical bag.
    # Its output cannot be replaced after the generator certifies the batch.
    proposal = SimpleNamespace(
        store=store,
        iteration=2,
        based_on=1,
        producer="writer-v2",
        source="own_write",
        artifact=tmp_path / "writer.bin",
        proposals=tmp_path / "draws.parquet",
        binding=tmp_path / "draws.json",
    )
    proposal.artifact.write_bytes(b"new writer weights")
    emitted = pl.DataFrame(
        {
            "bag_id": [bag, bag],
            "smiles": ["another-rival", "true"],
            "metric_key": ["s", "t"],
            "source": ["own_write"] * 2,
            "producer": ["writer-v2"] * 2,
            "rank": [1, 2],
        }
    )
    emitted.write_parquet(proposal.proposals)
    binding = proposal_binding(
        store=store,
        based_on=1,
        producer="writer-v2",
        model=proposal.artifact,
        proposals=proposal.proposals,
        source="own_write",
    )
    proposal.binding.write_text(json.dumps(binding))
    observed = propose(proposal)
    assert (observed["observations"], observed["target_aliases"]) == (1, 1)
    assert propose(proposal) == observed
    assert set(hardneg.training_pairs(store).collect()["metric_key"]) == {"r", "s", "t"}
    emitted.head(1).write_parquet(proposal.proposals)
    with pytest.raises(ValueError, match="producer receipt"):
        propose(proposal)
