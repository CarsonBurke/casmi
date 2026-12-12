"""Exercise local issuance with real chemistry and synthetic LiveReader results."""

import csv

import numpy as np
import polars as pl
import pytest

from casmi.chem import MetricKeys, scorer_key
from casmi.metric import MAX_RANK, reciprocal_rank
from casmi.v32.input import CURATED_FALLBACK_SMILES, CachedMetricKeys, guarantee_unique_top_k
from casmi.v35 import ranking
from scripts.v35 import submit_contract
from scripts.v35.live_reader import Result, _rank
from scripts.v35.submit_contract import write_submission


@pytest.fixture
def key_of(tmp_path):
    # The run-local resolver has no shared catalogue and memoizes distinct spellings.
    return CachedMetricKeys(MetricKeys(tmp_path / "keys"))


def _slots(key_of, names, smiles):
    return pl.DataFrame(
        {
            "molecule_id": names,
            "smiles": smiles,
            "key": [key_of(s) for s in smiles],
            "direct": np.ones(len(names)),
        }
    ).with_row_index("slot")


def _read(owners, slots, scores, support):
    groups = [np.flatnonzero((slots["molecule_id"] == name).to_numpy()) for name in owners]
    order = np.concatenate(groups)
    incumbent = ranking.validate(
        np.r_[0, np.cumsum(list(map(len, groups)))],
        slots["key"].to_numpy()[order],
        slots["direct"].to_numpy()[order],
    )
    scores = np.asarray(scores, dtype=np.float64)
    scans = np.asarray(support, dtype=np.int64)
    return Result({"full": scores, "n_scans": scans}, _rank(incumbent, order, scores, scans > 0))


def _csv(path):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        assert next(reader) == ["molecule_id", "smiles"]
        return [(owner, row.split(";")) for owner, row in reader]


def test_interleaved_ties_charged_cutoff_and_explicit_fallback(tmp_path, key_of):
    chain = ["C" * i for i in range(1, 28)]
    # Every Direct score ties. Sorting the final scores again would lose the
    # challenger order and change the key assigned to the final paid position.
    first = CURATED_FALLBACK_SMILES[0]
    slots = _slots(
        key_of,
        ["001", "x,y", "001", "x,y"] + ["001"] * 25,
        [chain[0], first, chain[1], "C[C@H](N)O", *chain[2:]],
    )
    owners, required = ["x,y", "001"], ["001", "missing", "x,y"]
    result = _read(owners, slots, [0, np.nan, 1, np.nan, *range(2, 27)], [1, 0, 1, 0] + [1] * 25)
    out = write_submission(
        tmp_path / "local" / "submission.csv",
        required,
        owners,
        slots,
        result,
        key_of=key_of,
        fallback_ids={"missing", "x,y"},
    )
    assert out.missing == ("missing",)
    assert out.padded == {"x,y": 23, "missing": 25}
    assert out.direct_ranks == {"x,y": (1, 2)}
    rows = _csv(out.path)
    assert [name for name, _ in rows] == required
    for _, values in rows:
        assert len(values) == MAX_RANK == len(set(map(key_of, values)))
        assert all(scorer_key(s) == key_of(s) for s in values)
    longest, missing, short = (values for _, values in rows)
    assert longest == chain[::-1][:MAX_RANK]
    assert reciprocal_rank(longest, key_of(chain[2]), {s: key_of(s) for s in chain}) == 1 / MAX_RANK
    assert chain[1] not in longest
    assert missing == guarantee_unique_top_k([], top_k=MAX_RANK, mk_fn=key_of)
    assert short.count(first) == 1
    assert [key_of(s) for s in short[:2]] == sorted([key_of(first), key_of("C[C@H](N)O")])
    assert short[2:] == missing[1:24]


def test_unsupported_slot_inside_tie_and_exact_id_consent(tmp_path, key_of):
    names = ["a"]
    smiles = sorted(["C" * i for i in range(1, 26)], key=key_of)
    slots = _slots(key_of, names * 25, smiles)
    values = np.arange(25, dtype=float)
    values[1] = np.nan
    result = _read(names, slots, values, np.isfinite(values))
    path = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="fallback_ids"):
        write_submission(path, names, names, slots, result, key_of=key_of)
    out = write_submission(path, names, names, slots, result, key_of=key_of, fallback_ids=names)
    assert out.direct_ranks == {"a": (2,)} and not out.padded
    assert _csv(path)[0][1] == [smiles[-1], smiles[1], *smiles[-2:1:-1], smiles[0]]


def test_full_rows_need_no_padding_and_are_permutation_stable(tmp_path, key_of):
    smiles = ["C" * i for i in range(1, 28)]
    written = []
    for index in (list(range(27)), list(reversed(range(27)))):
        slots = _slots(key_of, ["001"] * 27, [smiles[i] for i in index])
        result = _read(["001"], slots, index, [2] * 27)
        out = write_submission(tmp_path / "pred.csv", ["001"], ["001"], slots, result, key_of=key_of)
        assert not out.missing and not out.padded and not out.direct_ranks
        written.append(out.path.read_bytes())
    assert written[0] == written[1]


def test_bad_rosters_slots_keys_and_fallback_never_replace_an_existing_file(tmp_path, key_of):
    ids = ["a", "b"]
    slots = _slots(key_of, ["a", "b", "a"], ["CCO", "CCO", "CN"])
    result = _read(ids, slots, [1, 0, 2], [1, 1, 1])
    path = tmp_path / "pred.csv"
    path.write_bytes(b"prior")
    for required, owners, frame, fallback in (
        (["a"], ids, slots, ids),
        (["a", "a", "b"], ids, slots, ids),
        (["a", "b", "c"], ids, slots, ids),
        (ids, ["a", "a"], slots, ids),
        (ids, ids[::-1], slots, ids),
        (ids, ids, slots, []),
        (ids, ids, slots, ["a", "b", "c"]),
        (ids, ids, slots.with_columns(pl.lit("c").alias("molecule_id")), ids),
        (ids, ids, slots.reverse(), ids),
        (ids, ids, slots.with_columns(pl.lit(0).alias("slot")), ids),
        (ids, ids, slots.with_columns(pl.col("direct").cast(pl.Float32)), ids),
        (ids, ids, slots.with_columns(pl.lit("CC;O").alias("smiles")), ids),
        (ids, ids, slots.with_columns(pl.lit("CCO").alias("smiles")), ids),
        (ids, ids, slots.with_columns(pl.lit(key_of("CCO")).alias("key")), ids),
    ):
        with pytest.raises(ValueError):
            write_submission(path, required, owners, frame, result, key_of=key_of, fallback_ids=fallback)
        assert path.read_bytes() == b"prior"


def test_invalid_tail_and_malformed_reader_result_fail_closed(tmp_path, key_of):
    names = ["a"]
    slots = _slots(key_of, ["a"] * 26, ["C" * i for i in range(1, 27)])
    result = _read(names, slots, -np.arange(26), [1] * 26)
    path = tmp_path / "out.csv"
    wrong = slots.with_columns(
        pl.when(pl.col("slot") == 25).then(pl.lit("CO")).otherwise("smiles").alias("smiles")
    )
    with pytest.raises(ValueError, match="Canonical key mismatch"):
        write_submission(path, names, names, wrong, result, key_of=key_of)
    ranks = result.ranking
    for invalid in (
        result._replace(ranking=None),
        result._replace(scores={"n_scans": np.ones(26, dtype=int)}),
        result._replace(scores=dict(result.scores, n_scans=np.ones(26, dtype=bool))),
        result._replace(scores=dict(result.scores, n_scans=np.zeros(26, dtype=int))),
        result._replace(scores=dict(result.scores, full=np.ones(25))),
        result._replace(ranking=ranks._replace(start=np.array([0, 24]))),
        result._replace(ranking=ranks._replace(scores=ranks.scores + 1)),
        result._replace(ranking=ranks._replace(order=np.r_[ranks.order[:-1], 0])),
        result._replace(ranking=ranks._replace(order=np.r_[ranks.order[:-1], 25])),
    ):
        with pytest.raises(ValueError):
            write_submission(path, names, names, slots, invalid, key_of=key_of)
    assert not path.exists()


def test_stereo_rewrite_must_preserve_exact_key(tmp_path, key_of, monkeypatch):
    names = ["a"]
    slots = _slots(key_of, names, ["C[C@H](N)O"])
    result = _read(names, slots, [1], [1])
    monkeypatch.setattr(submit_contract, "strip_stereo_smiles", lambda _: "CCC")
    with pytest.raises(ValueError, match="Stereo removal"):
        write_submission(tmp_path / "out.csv", names, names, slots, result, key_of=key_of, fallback_ids=names)


def test_matching_malformed_key_in_cache_and_roster_is_insufficient(tmp_path, key_of, monkeypatch):
    monkeypatch.setattr(CachedMetricKeys, "__call__", lambda self, smiles: "BAD")
    names = ["a"]
    slots = _slots(key_of, names, ["CO"])
    result = _read(names, slots, [1], [1])
    with pytest.raises(ValueError, match="Canonical key mismatch"):
        write_submission(tmp_path / "out.csv", names, names, slots, result, key_of=key_of, fallback_ids=names)
