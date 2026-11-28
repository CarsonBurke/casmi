import polars as pl
import pytest

from scripts.specworld.pack_specreader_negatives import assemble

TRUTH = "AAAAAAAAAAAAAA"
NEGATIVE = "BBBBBBBBBBBBBB"


def source(qid, key=NEGATIVE, formula="C2H6", smiles="CC", *, flag=1):
    feature = {1: "catalogue_rank", 2: "writer_rank", 4: "edit_moves"}[flag]
    return pl.DataFrame({
        "qid": [qid], "metric_key": [key], "smiles": [smiles], "formula": [formula],
        feature: [1], "source_flags": [flag],
    })


def test_pack_deduplicates_sources_with_original_drawing_and_sparse_owner_offsets():
    owners = pl.DataFrame({
        "qid": [12, 10, 8], "metric_key": [TRUTH] * 3, "formula": ["C2H6"] * 3,
    })
    empty_blocked = pl.DataFrame(schema={"metric_key": pl.String})
    packed, offsets, coverage = assemble(owners, empty_blocked, {
        "catalogue": source(10),
        "writer": source(10, smiles="C(C)", flag=2),
        "edits": source(12, flag=4),
    })
    assert packed["source_flags"].to_list() == [3, 4]
    assert packed["smiles"].to_list() == ["CC", "CC"]
    assert packed["writer_rank"].to_list() == [1, None]
    assert coverage["writer"]["rows"] == 1
    assert offsets.select("qid", "negative_offset", "negative_count").rows() == [
        (8, 0, 0), (10, 0, 1), (12, 1, 1),
    ]


@pytest.mark.parametrize("kind", ["truth", "blocked", "wrong_owner", "wrong_formula"])
def test_pack_rejects_inadmissible_source_keys(kind):
    owners = pl.DataFrame({"qid": [1], "metric_key": [TRUTH], "formula": ["C2H6"]})
    blocked = pl.DataFrame({"metric_key": ["CCCCCCCCCCCCCC"]})
    qid = 2 if kind == "wrong_owner" else 1
    key = {"truth": TRUTH, "blocked": "CCCCCCCCCCCCCC"}.get(kind, NEGATIVE)
    formula = "C3H8" if kind == "wrong_formula" else "C2H6"
    with pytest.raises(ValueError):
        assemble(owners, blocked, {"catalogue": source(qid, key, formula)})


def test_writer_profile_cannot_seal_training_fold(tmp_path):
    import json

    from scripts.specworld.pack_specreader_negatives import SOURCE_FORMATS, Inputs, _source

    (tmp_path / "manifest.json").write_text(json.dumps({
        "format": SOURCE_FORMATS["writer"], "fold": 0, "profile_size": 512,
        "counts": {"owners": 512},
    }))
    with pytest.raises(ValueError, match="full signed fold"):
        _source(tmp_path, "writer", Inputs(), tmp_path, 0, 512)
