from string import ascii_uppercase

import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch import c3_shift_read as shift

KEY = "A" * 14


def _fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(shift, "SIZES", {"z_np": 3})
    truths = tmp_path / "truths.parquet"
    q = pl.DataFrame({"panel": ["clean_z"] * 3, "qid": [11, 22, 33], "pool": ["z_np"] * 3})
    q.with_columns(mkey=pl.lit(KEY), formula=pl.lit("CH4"), smiles=pl.lit("test")).write_parquet(truths)
    monkeypatch.setattr(shift, "_truth_path", lambda _: truths)
    diagnostics = tmp_path / "diagnostics.parquet"
    q.with_columns(*(pl.Series(c, [2, 1, 0]) for c in shift.COUNTS)).write_parquet(diagnostics)
    proposals = tmp_path / "proposals.parquet"
    cases = []
    for arm in shift.ARMS:
        cases.extend(((11, arm, 1, KEY if arm == "formula" else "B" * 14),
                      (22, arm, 1, KEY if arm == "shift" else "B" * 14)))
        cases.extend((33, arm, n + 1, char * 14) for n, char in enumerate(ascii_uppercase[1:]))
        cases.append((33, arm, 26, KEY if arm == "shift" else "BC" * 7))
    (pl.DataFrame(cases, schema=["qid", "arm", "rank", "ik14"], orient="row").with_columns(
        panel=pl.lit("clean_z"), formula=pl.lit("CH4"), smiles=pl.lit("test"),
        donor_key=pl.lit("D" * 14), score=pl.lit(1.0))).write_parquet(proposals)
    return proposals, diagnostics


def _row(result, arm, scope="all"):
    return next(row for row in result["metrics"] if (row["pool"], row["arm"], row["scope"]) == ("z_np", arm, scope))


def test_shift_reach_preserves_denominator_and_uses_sealed_issue_ranks(tmp_path, monkeypatch):
    candidates, diagnostics = _fixture(tmp_path, monkeypatch)
    results = shift.read(tmp_path, candidates, diagnostics)
    assert results["reference"] is None
    case = _row(results, "shift")
    assert case["queries"] == 3 and case["reach"]["25"] == {
        "hits": 1, "reach": 1 / 3, "rescues_vs_formula": 1, "losses_vs_formula": 1, "net_vs_formula": 0,
        "vs_shuffle": {"rescues": 1, "losses": 0},
    }
    assert case["reach"]["96"]["hits"] == 2
    assert _row(results, "shift", "covered")["reach"]["96"]["hits"] == 1
    assert _row(results, "shuffle")["reach"]["96"]["losses_vs_formula"] == 1
    pl.read_parquet(diagnostics).head(2).write_parquet(diagnostics)
    with pytest.raises(ValueError, match="every held query"):
        shift.read(tmp_path, candidates, diagnostics)


def test_reference_adds_same_signed_support_to_each_arm(tmp_path, monkeypatch):
    candidates, diagnostics = _fixture(tmp_path, monkeypatch)
    for name in ("queries", "seeds"):
        pl.DataFrame({"v": [1]}).write_parquet(tmp_path / f"{name}.parquet")
    archive = tmp_path / "reference"
    archive.mkdir()
    rows = archive / "rows.parquet"
    pl.DataFrame({"panel": ["clean_z"] * 2, "qid": [11, 22], "direct": [True, False],
                  "incumbent": [False, True]}).write_parquet(rows)
    receipt.write(archive / "reference.json", {"inputs": {k: receipt.file_digest(tmp_path / f"{k}.parquet")
                                                         for k in ("queries", "seeds")},
                                               "config": {"outputs": {rows.name: receipt.file_digest(rows)}}})
    monkeypatch.setattr(shift, "_label", lambda part, _: part.with_columns(is_true=pl.lit(True)))
    results = shift.read(tmp_path, candidates, diagnostics, archive)
    entry = _row(results, "shift")["reach"]["25"]
    assert entry["with_direct"]["hits"] == 2 and entry["with_direct"]["rescues_vs_formula"] == 1
    assert entry["with_direct"]["losses_vs_formula"] == 0
    assert entry["with_incumbent"]["hits"] == 2 and entry["with_incumbent"]["rescues_vs_formula"] == 0
    rows.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed frozen reference"):
        shift.read(tmp_path, candidates, diagnostics, archive)
