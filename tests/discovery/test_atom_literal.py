import numpy as np
import polars as pl

from scripts.discovery import atom_literal_grade as grade


def test_source_mass_and_schedule():
    # Repeated formula on interleaved owners. Only rows 0 and 3 can swap.
    slots = pl.DataFrame(
        dict(
            qid=[1, 2, 1, 1, 1],
            formula=["A", "A", "A", "A", "B"],
            ik14=list("abcde"),
        )
    )
    base = np.array([2.0, 20.0, 1.0, 0.0, -1.0])
    member = np.array([True, True, False, True, True])
    source = grade.ref.source_positions(slots, base, member)
    raw = np.array([-6.0, 150.0, 50.0, 6.0, 100.0])
    z = grade.mass(source, raw)
    assert np.array_equal(z[[1, 2, 4]], base[[1, 2, 4]])
    assert np.isclose(np.logaddexp(z[0], z[3]), np.logaddexp(base[0], base[3]))
    assert z[3] > z[0]
    assert np.array_equal(source.adjust(raw, 0.25), -source.rank[[3, 1, 2, 0, 4]].astype(float))


def test_family_pair():
    values = dict(left=np.array([1.0, 1.0, 0.0]), right=np.array([1.0, 0.0, 1.0]))
    record = grade.summarize(np.array([0, 0, 1]), dict(all=np.ones(3, bool)), values, [("left", "right")])[
        "all"
    ]
    entry = record["contrasts"]["left - right"]
    assert record["families"] == 2 and entry["wins"] == entry["losses"] == 1
    assert entry["delta"] == 0 and entry["ci95"] == [-1.0, 0.5]
