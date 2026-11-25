from pathlib import Path

import polars as pl
import pytest

from casmi import receipt
from casmi.absent.evolve import _build_wire, _encode_formula
from casmi.chem import ELEMENT_INDEX
from casmi.generate.delta import counts
from scripts.editsearch.c3_macro_autopsy import (
    _archival_k32,
    _baseline,
    _bridge,
    _features,
    _formula_class,
    _formula_tier,
    _signed_formula,
    _witnesses,
)


def _wire(drawing: str) -> bytes:
    result = _build_wire(drawing)
    assert result is not None
    return result


def test_exact_bridge_tail_edits_and_attachment_sites():
    butane, butanol, amine = map(_wire, ("CCCC", "CCCCO", "CCCCN"))
    assert "append" in _witnesses(butanol, butane)
    assert "drop" in _witnesses(butane, butanol)
    assert "swap" in _witnesses(butanol, amine)
    terminal, internal = map(_wire, ("OCCCCCC", "CCC(O)CCC"))
    assert "relocate" in _witnesses(internal, terminal)
    assert not _witnesses(terminal, terminal)


def test_local_swap_retains_at_least_six_heavy_atoms_and_half_of_both_graphs():
    small = _witnesses(_wire("CCCCO"), _wire("CCCCN"))
    assert "swap" in small and "local_swap" not in small
    local = _witnesses(_wire("CCCCCCO"), _wire("CCCCCCN"))
    assert {"swap", "local_swap"} <= local
    unequal = _witnesses(_wire("CCCCCCO"), _wire("CCCCCCNCCCCCCCCCC"))
    assert "swap" in unequal and "local_swap" not in unequal


def test_local_swap_bank_requires_the_exact_rooted_motif_formula_and_host():
    truth, founder = map(_wire, ("CCCCCCO", "CCCCCCN"))
    lookup = next(port.motif_key for port in _features(truth).ports
                  if port.local and port.motif_key[0] == _encode_formula(counts("HO")))
    formula, host, certificate = lookup
    assert host == ELEMENT_INDEX["C"]
    assert {"local_swap", "bank_swap"} <= _witnesses(truth, founder, frozenset({lookup}))
    for wrong in ((formula - 1, host, certificate), (formula, ELEMENT_INDEX["N"], certificate),
                  (formula, host, b"different rooted motif")):
        witnesses = _witnesses(truth, founder, frozenset({wrong}))
        assert "local_swap" in witnesses and "bank_swap" not in witnesses


def test_ring_cut_and_formula_labels_are_distinct_observations():
    open_chain, ring, alkene = map(_wire, ("CCCCC", "C1CCCC1", "C=CCCC"))
    assert "ring_open" in _witnesses(open_chain, ring)
    assert "ring_close" in _witnesses(ring, open_chain)
    assert "ring_open" not in _witnesses(open_chain, alkene)
    assert _formula_tier(counts("H2")) == 1
    assert _formula_class(counts("C6H10O5")) == "hexosyl_add"
    assert _formula_class(tuple(-x for x in counts("C5H8"))) == "prenyl_drop"
    signed = tuple(a - b for a, b in zip(counts("O"), counts("CH2"), strict=True))
    assert _signed_formula(signed) == "+O-CH2"


def test_two_founder_bridge_witness_requires_distinct_founders():
    truth = _features(_wire("CCOC"))
    first, second = map(_wire, ("CCCl", "COC"))
    assert _bridge(truth, {"ethyl": first, "methoxy": second})
    assert not _bridge(truth, {"ethyl": first})


def test_miss_selection_requires_the_complete_registered_baseline(tmp_path: Path):
    slate = tmp_path / "slates.json"
    slate.write_text("{}")
    queries = pl.DataFrame({"panel": ["w1", "clean_z"], "qid": [7, 7], "pool": ["w1_c3", "z_np"]})
    flags = queries.with_columns(pl.lit("baseline").alias("arm"), raw_reach_all=pl.Series([True, False]))
    path = tmp_path / "per_query.parquet"
    stamp = tmp_path / "read.json"
    for frame in (flags, flags.head(1)):
        frame.write_parquet(path)
        receipt.write(stamp, {"inputs": {"slates": receipt.file_digest(slate)},
                              "outputs": {"per_query.parquet": receipt.file_digest(path)}})
        if frame.height == queries.height:
            result, actual, arm = _baseline(tmp_path, slate, queries, None)
            assert actual == stamp and arm == "baseline"
            assert result.filter(~pl.col("raw_reach_all"))["pool"].to_list() == ["z_np"]
        else:
            with pytest.raises(ValueError, match="one exact support verdict"):
                _baseline(tmp_path, slate, queries, "baseline")


def test_archival_k32_matches_w1_crosswalk_and_full_reach(tmp_path: Path):
    old, wide, read = (tmp_path / name for name in ("old", "wide", "read"))
    for path in (old, wide, read):
        path.mkdir()
    original = old / "slates.json"
    original.write_text("{}")
    draws = wide / "draws.json"
    receipt.write(draws, {"inputs": {"baseline": receipt.file_digest(original)}})
    q = pl.DataFrame({"panel": ["w1", "w1", "clean_z"], "qid": [1, 2, 1],
                      "subset": ["pub", "e180", None], "pool": ["w1_c3", "w1_c3", "z_np"]})
    report = read / "per-query.parquet"
    q.filter(pl.col("panel") == "w1").select("panel", "qid", "subset").with_columns(
        pl.lit("k32").alias("arm"), rank=pl.Series([27, None]), found=pl.Series([True, False])
    ).reverse().write_parquet(report)
    receipt.write(read / "read.json", {
        "inputs": {"baseline": receipt.file_digest(original), "draws": receipt.file_digest(draws)},
        "outputs": {report.name: receipt.file_digest(report)},
        "config": {"summary": [{"arm": "k32", "pool": "all", "queries": 2, "reach": 1}]},
    })
    coverage, artifacts = _archival_k32(read, old, q)
    assert coverage["raw_reach_all"].to_list() == [True, False]
    assert artifacts["archival_k32_draws"] == draws
    with pytest.raises(ValueError, match="complete masked W1"):
        _archival_k32(read, old, q.head(1))
