import polars as pl
import pytest

from casmi import receipt
from casmi.absent.evolve import Parent, _build_wire
from casmi.chem import metric_key
from scripts.editsearch.c3_evolve_witness import _load_reads, _witness


def _parents(*drawings: str) -> list[Parent]:
    return [Parent(s, metric_key(s), .8, _build_wire(s)) for s in drawings]


def test_witness_requires_exact_rooted_graph_and_distinct_keys():
    truth = "CCCOCC"
    direct = _witness(_parents("CCOC", "CCCBr"), truth, metric_key(truth))
    assert direct.distinct_parents and direct.both_pieces
    assert direct.confirmations_failed == 0 and len(set(direct.donor_keys)) == 2
    assert direct.certified_bridges == 5 == direct.truth_bridges

    # Branched C3H7 can fill the formula slot but is a different rooted graph.
    roots = _witness(_parents("CCOC", "CC(C)Br"), truth, metric_key(truth))
    assert not roots.both_pieces and not roots.donor_keys

    matched = _witness(_parents(truth, "c1ccccc1"), truth, metric_key(truth))
    assert matched.both_pieces and not matched.distinct_parents and not matched.donor_keys


def test_symmetrical_half_can_use_two_independent_parents():
    truth = "CCCC"
    result = _witness(_parents("CCBr", "CCCl"), truth, metric_key(truth))
    assert result.distinct_parents and len(set(result.donor_keys)) == 2


def test_witness_confirmation_rechecks_metric_key():
    result = _witness(_parents("CCOC", "CCCBr"), "CCCOCC", metric_key("CC(C)OCC"))
    assert result.distinct_parents and result.confirmations_failed > 0 and not result.donor_keys


def test_large_rooted_halves_use_exact_array_certificate():
    truth = "C" * 29
    result = _witness(_parents("C" * 14 + "Br", "C" * 15 + "Cl"), truth, metric_key(truth))
    assert result.distinct_parents and len(set(result.donor_keys)) == 2


def test_round_and_support_bind_the_nomination_rows(tmp_path):
    inputs, support = tmp_path / "inputs", tmp_path / "support"
    inputs.mkdir()
    support.mkdir()
    query = pl.DataFrame({"panel": ["np500"], "qid": [0], "pool": ["np500"]})
    true = query.with_columns(formula=pl.lit("C4H10"), smiles=pl.lit("CCCC"), mkey=pl.lit(metric_key("CCCC")))
    truths = inputs / "truths.parquet"
    true.write_parquet(truths)
    fixed = [inputs / name for name in ("queries.parquet", "guard_keys.parquet", "seeds.parquet")]
    for path in fixed:
        query.write_parquet(path)
    receipt.write(inputs / "panels.json", {"outputs": {truths.name: {"path": str(truths), **receipt.file_digest(truths)}}})
    rounds = tmp_path / "round1.parquet"
    candidates = query.with_columns(ik14=pl.lit("@CCCC"), smiles=pl.lit("CCCC"), move=pl.lit("cross2"), depth=pl.lit(1))
    candidates.write_parquet(rounds)
    query.with_columns(direct=pl.lit(False), nominated=pl.lit(True), one_edit_witness=pl.lit(False)).write_parquet(
        support / "support.parquet")
    reference = receipt.file_digest(fixed[0])
    receipt.write(rounds.with_suffix(".json"), {"config": {"depth": 1, "seed_cap": 24, "rows": 1},
                  "inputs": {"files": [reference, *(receipt.file_digest(path) for path in fixed)]}})
    receipt.write(support / "read.json", {"inputs": {"reference": reference, "truths": receipt.file_digest(truths),
                  "rounds": [receipt.file_digest(rounds)]}})
    seed_cap, _, nominees, flags = _load_reads(inputs, rounds, support)
    assert seed_cap == 24 and nominees.height == flags.height == 1
    candidates.with_columns(smiles=pl.lit("CC(C)C")).write_parquet(rounds)
    with pytest.raises(ValueError, match="fixed round-one slate"):
        _load_reads(inputs, rounds, support)
