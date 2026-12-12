"""Independent warm-only checks. No live data, resolver code, or molecular parsing."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.discovery import free_verification as v


def scenario():
    # Owner a has two equal-scoring spellings of one key and a high-scoring
    # repetition outside the short budget. Owner b has no completed draws.
    ids = np.full((2, 256), -1, dtype=np.int32)
    scores = np.full((2, 256), np.nan, dtype=np.float32)
    for draw, literal, score in [(1, 0, 4), (3, 0, 4), (4, 1, 4), (81, 0, 8), (160, 0, 9), (224, 2, 1)]:
        ids[0, draw] = literal
        scores[0, draw] = score
    keys = ["A" * 14, "B" * 14, "C" * 14]
    frames = {}
    for suffix, first in (("", 81), ("128", 1)):
        frames["counts" + suffix] = pl.DataFrame(
            {"molecule_id": ["a", "b"], "count": pl.Series([3, 0], dtype=pl.UInt16)}
        )
        j = [first, 4, 224]
        forms = ["CH4", "CH4", "H4N+"]
        frames["offers" + suffix] = pl.DataFrame(
            dict(
                molecule_id=["a"] * 3,
                rank=[1, 2, 3],
                metric_key=keys,
                smiles=["x", "y", "z"],
                formula=forms,
                exact_mass=[v.mass(f) for f in forms],
            )
        )
        frames["origins" + suffix] = pl.DataFrame(
            dict(
                molecule_id=["a"] * 3,
                rank=[1, 2, 3],
                route=[0, 0, 2],
                draw=j,
                route_draw=[first, 4, 0],
                score_cond=scores[0, j],
            )
        )
    return v.Stream(
        [[v.signature("CH4"), v.signature("NH3"), v.signature("NH4")]] * 2, scores, ids, frames
    ), keys


def audit(data, keys, described=3):
    counts = dict(held=sum(k is not None for k in keys), new_keys=0, literals=len(keys), described=described)
    return v.audit({"native": data, "free": data}, ["a", "b"], keys, counts)


def test_exhaustive_stable_ties_formula_and_empty():
    data, keys = scenario()
    result = audit(data, keys)
    for arm in ("native", "free"):
        row = result[arm + "_128"]
        assert row["uncontested_rows"] == 2 and row["empty"] == 1
        assert row["tied_draws"] == 2 and row["winners"] == 3 and row["incompatible_formula"] == 1
    assert result["support"]["witnessed_literals"] == 3


def test_cold_key_and_warm_formula_unknown_are_never_proven_negative():
    data, keys = scenario()
    data.literal[0, [0, 2]] = [3, 4]
    data.score[0, [0, 2]] = [7, 6]
    keys.extend([None, "D" * 14])
    report = audit(data, keys, described=5)
    assert report["support"]["cold_distinct"] == report["support"]["warm_unwitnessed_distinct"] == 1
    assert report["native_128"]["uncontested_rows"] == 1
    assert report["native_128"]["uncontested_winners"] == 0
    assert report["native_256"]["uncontested_winners"] == 1
    with pytest.raises(ValueError, match="descriptor count"):
        audit(data, keys, described=4)


@pytest.mark.parametrize(
    "case,reason",
    [
        ("alias_tie", "qualifying draw"),
        ("skip_empty", "qualifying draw"),
        ("score", "altered score"),
        ("incomplete", "incomplete"),
        ("budget", "nested budget"),
        ("owner", "response axis"),
        ("key", "unbacked"),
        ("route", "wrong route"),
        ("formula", "wrong formula"),
        ("drawing", "conflicting output"),
    ],
)
def test_catches_mutations(case, reason):
    data, keys = scenario()
    frame = data.frames["origins128"]
    if case == "alias_tie":
        frame[0, "draw"] = frame[0, "route_draw"] = 3
    elif case == "skip_empty":
        data.literal[1, 1] = 0
        data.score[1, 1] = 1
    elif case == "score":
        frame[0, "score_cond"] = 4.000001
    elif case == "incomplete":
        data.literal[0, 1] = -1
    elif case == "budget":
        frame[0, "draw"] = frame[0, "route_draw"] = 81
    elif case == "owner":
        data.frames["counts128"] = data.frames["counts128"].reverse()
    elif case == "key":
        keys[0] = "Z" * 14
    elif case == "route":
        frame[0, "route"] = 2
    elif case == "formula":
        data.frames["offers128"][0, "formula"] = "CH3"
    elif case == "drawing":
        data.frames["offers128"][0, "smiles"] = "w"
    with pytest.raises(ValueError, match=reason):
        audit(data, keys)


def test_token_join_and_warm_projection():
    decoder = v.Decoder(["<bos>", "<pad>", "<eos>", "C", "O", "CO"])
    assert [
        decoder.decode(np.asarray(x, np.uint8)) for x in ([0, 1, 3, 4, 2, 3], [5, 2], [4, 2], [3, 2])
    ] == [0, 0, 1, 2]
    rows = pl.DataFrame({"smiles": ["C", "CO"], "key": [b"", b"B" * 14]})
    store = SimpleNamespace(held=lambda _: rows)
    keys, digest = v.warm(decoder.index, store)
    assert keys == ["B" * 14, None, ""]
    assert v.warm(decoder.index, SimpleNamespace(held=lambda _: rows.reverse()))[1] == digest


def test_raw_binding_refuses_unexpected_digest(tmp_path):
    path = tmp_path / "input.json"
    path.write_text("{}")
    pin = v.receipt.file_digest(path)
    assert v.read_json(path, pin) == {}
    path.write_text("[]")
    with pytest.raises(ValueError, match="digest mismatch"):
        v.read_json(path, pin)
    with pytest.raises(ValueError, match="unexpected release"):
        v.bind("0" * 64)
