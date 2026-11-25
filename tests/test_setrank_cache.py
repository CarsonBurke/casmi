import polars as pl
import pytest

from casmi.receipt import write
from casmi.setrank_cache import EXPOSURE_ROLES, ScoreRoster, group_fold, load_scores, score_manifest

CHECKPOINT = "1" * 64


@pytest.fixture
def cache(tmp_path):
    queries, candidates, scores, held, manifest = (
        tmp_path / name for name in
        ("queries.parquet", "candidates.parquet", "scores.parquet", "held.parquet", "manifest.json")
    )
    pl.DataFrame({
        "qid": [2, 9],
        "metric_key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
        "family": [5, 7],
        "scans": [["gnps:scan-8"], ["gnps:scan-1"]],
    }).write_parquet(queries)
    pl.DataFrame({"qid": [9, 2, 2], "smiles": ["CCO", "NCC", "CCN"]}).write_parquet(candidates)
    pl.DataFrame({
        "qid": [2, 9],
        "smiles": ["CCN", "CCO"],
        "checkpoint": [CHECKPOINT] * 2,
        "spectral": [5.0, float("nan")],
        "pc_synonyms": [3, 6],
    }).write_parquet(scores)
    pl.read_parquet(queries, columns=["qid", "metric_key", "family"]).join(
        pl.DataFrame({"role": EXPOSURE_ROLES}), how="cross",
    ).with_columns(checkpoint=pl.lit(CHECKPOINT)).write_parquet(held)
    source = tmp_path / "source.json"
    write(source, {"fold": "external-fixture", "complete": True})
    lineage = {CHECKPOINT: dict.fromkeys(EXPOSURE_ROLES, source)}
    roster = ScoreRoster.open(queries, candidates)
    write(manifest, score_manifest(roster, scores, held, lineage))
    return roster, scores, held, manifest, lineage


def test_scores_keep_roster_order_and_make_missing_rows_explicit(cache):
    roster, scores, held, manifest, lineage = cache
    features = load_scores(roster, scores, held, manifest, channels=["spectral"], lineage=lineage)
    assert features.columns == ["qid", "smiles", "spectral"]
    assert features.rows() == [(9, "CCO", None), (2, "NCC", None), (2, "CCN", 5.0)]


def test_changed_scan_invalidates_score_cache(cache, tmp_path):
    roster, scores, held, manifest, lineage = cache
    changed_queries = tmp_path / "reacquired.parquet"
    roster.queries.with_columns(
        pl.Series("scans", [["another:scan-8"], ["gnps:scan-1"]]),
    ).write_parquet(changed_queries)
    reacquired = ScoreRoster.open(changed_queries, tmp_path / "candidates.parquet")
    with pytest.raises(ValueError, match="queries.sha256"):
        load_scores(reacquired, scores, held, manifest, channels=["spectral"], lineage=lineage)


@pytest.mark.parametrize(
    "corruption, message",
    [
        ("wrong_drawing", "score sites are outside the roster"),
        ("wrong_family", "held query metric key or family"),
        ("missing_copy_role", "missing a held exposure witness"),
        ("duplicate_score", "scores has duplicate identities"),
        ("unscored_channel", "channel spectral has no finite coverage"),
    ],
)
def test_bound_exports_reject_bad_sites_and_invalid_exposure_witnesses(cache, corruption, message):
    roster, scores, held, manifest, lineage = cache
    if corruption == "wrong_drawing":
        pl.read_parquet(scores).with_columns(pl.col("smiles").replace("CCN", "CN")).write_parquet(scores)
    elif corruption == "wrong_family":
        pl.read_parquet(held).with_columns(pl.col("family") + 1).write_parquet(held)
    elif corruption == "missing_copy_role":
        pl.read_parquet(held).filter((pl.col("qid") != 2) | (pl.col("role") != "copies")).write_parquet(held)
    elif corruption == "duplicate_score":
        rows = pl.read_parquet(scores)
        pl.concat([rows, rows.head(1)]).write_parquet(scores)
    else:
        pl.read_parquet(scores).with_columns(spectral=pl.lit(None, pl.Float64)).write_parquet(scores)
    write(manifest, score_manifest(roster, scores, held, lineage))
    with pytest.raises(ValueError, match=message):
        load_scores(roster, scores, held, manifest, channels=["spectral"], lineage=lineage)


def test_manifest_binds_independently_provided_source_receipts(cache):
    roster, scores, held, manifest, lineage = cache
    write(lineage[CHECKPOINT]["fit"], {"fold": "rewritten"})
    with pytest.raises(ValueError, match="lineage"):
        load_scores(roster, scores, held, manifest, channels=["spectral"], lineage=lineage)


def test_one_reader_cache_cannot_mix_checkpoints_within_a_query(cache):
    roster, scores, held, manifest, lineage = cache
    second = "2" * 64
    lineage[second] = lineage[CHECKPOINT]
    rows = pl.read_parquet(scores)
    pl.concat([rows, rows.head(1).with_columns(smiles=pl.lit("NCC"), checkpoint=pl.lit(second))]).write_parquet(scores)
    witness = pl.read_parquet(held)
    pl.concat([witness, witness.filter(pl.col("qid") == 2).with_columns(checkpoint=pl.lit(second))]).write_parquet(held)
    write(manifest, score_manifest(roster, scores, held, lineage))
    with pytest.raises(ValueError, match="checkpoint assignments has duplicate identities"):
        load_scores(roster, scores, held, manifest, channels=["spectral"], lineage=lineage)


@pytest.fixture
def folds(tmp_path):
    queries, candidates = tmp_path / "queries.parquet", tmp_path / "candidates.parquet"
    qids = list(range(7))
    pl.DataFrame({"qid": qids, "metric_key": [letter * 14 for letter in "ABCDEFG"],
                  "family": [0, 1, 2, 3, 4, 3, 6], "scans": [[i] for i in qids]}).write_parquet(queries)
    pl.DataFrame({"qid": qids, "smiles": ["CCO"] * 7}).write_parquet(candidates)
    return ScoreRoster.open(queries, candidates), pl.DataFrame({"qid": qids, "fold": [0, 1, 2, 3, 4, 3, 3]})


def test_group_fold_vetoes_held_and_external_truths_even_as_training_rivals(folds):
    roster, assignments = folds
    external = pl.DataFrame({"metric_key": ["F" * 14], "family": [99]})
    result = group_fold(roster, assignments, 0, external=external)
    slots = pl.DataFrame({"qid": [0, 2, 2, 2, 2, 2, 3],
                         "metric_key": [letter * 14 for letter in "CADFBCC"]})
    assert result.fit_candidates(slots).rows() == [(2, "C" * 14)]
    assert result.queries.select("qid", "role").rows() == [
        (0, "test"), (1, "calibration"), (2, "fit"), (4, "fit"), (6, "fit"),
    ]


def test_group_fold_rejects_family_crossing(folds):
    roster, assignments = folds
    crossed = assignments.with_columns(fold=pl.when(pl.col("qid") == 5).then(4).otherwise(pl.col("fold")))
    with pytest.raises(ValueError, match="family crosses"):
        group_fold(roster, crossed, 0)
