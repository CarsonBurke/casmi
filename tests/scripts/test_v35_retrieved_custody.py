"""Owner-level catalogue exposure checks on synthetic historical slates."""

import polars as pl
import pytest
from scripts.v35.retrieved_fit import quarantine

MASKED, ALIAS, MEMBER, DECOY = (x * 14 for x in "ABCD")


@pytest.fixture
def questions():
    # Owner 4 has no issued proposals. Its aliases still belong to the mask.
    return pl.DataFrame(
        {
            "owner_id": [1, 2, 3, 4],
            "regime": ["C3", "C2", "C3", "C3"],
            "aliases": [[MASKED, ALIAS], [MEMBER], ["E" * 14], ["F" * 14]],
        }
    )


def rows(*extra):
    # A generated exact hit, a catalogue member hit, and an ordinary miss.
    return pl.DataFrame(
        [
            (1, MASKED, MASKED, MASKED, 1),
            (2, MEMBER, MEMBER, MEMBER, 0),
            (3, DECOY, DECOY, DECOY, 0),
            *extra,
        ],
        schema=["owner_id", "metric_key", "ik14", "issued_key", "is_c3"],
        orient="row",
    )


def test_miss_or_generated_answer_is_not_a_catalogue_exposure(questions):
    assert quarantine(questions, rows()) == set()


@pytest.mark.parametrize("column", ["ik14", "metric_key", "issued_key"])
def test_catalogue_alias_in_another_owners_discarded_hypothesis(questions, column):
    # Every historical field except one is stale. The archived truth flag and
    # alternate-hypothesis filter must never suppress the exposure check.
    raw = rows((2, DECOY, DECOY, DECOY, 0)).with_row_index("ordinal")
    last = pl.col("ordinal") == 3
    raw = raw.with_columns(
        pl.when(last).then(pl.lit(ALIAS)).otherwise(pl.col(column)).alias(column),
        last.cast(pl.Int8).alias("is_alt_precursor_hyp"),
        pl.lit(0).alias("is_true"),
    )
    assert quarantine(questions, raw) == {2}
    assert quarantine(questions.reverse(), raw.reverse()) == {2}


def test_pre_dedup_canonical_collision_quarantines_the_query(questions):
    # A generated hit was also present as an unmarked catalogue seed. Removing
    # only the seed or labelling the result a miss would retain the exposure.
    raw = rows((1, DECOY, DECOY, MASKED, 0), (1, DECOY, DECOY, MASKED, 0))
    assert quarantine(questions, raw) == {1}


def test_no_support_does_not_shrink_the_mask(questions):
    raw = rows((3, DECOY, DECOY, "F" * 14, 0))
    assert quarantine(questions, raw) == {3}
