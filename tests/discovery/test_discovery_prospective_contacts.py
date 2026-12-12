import numpy as np
import polars as pl

from scripts.discovery import prospective_contacts as contacts
from scripts.discovery import prospective_library_cover as cover


def test_direct_and_transitive_recordings_quarantined_separately():
    # A hidden recording and a pair at +.0008 then +.0016 form one component.
    # An orthogonal donor and an opposite-polarity donor remain.
    query = np.arange(4, dtype=np.float64)
    ref = np.concatenate((query + 0.0008, query + 0.0016, query + 1, query))
    received = contacts.donor_counts(
        np.array([[0, 4]]),
        np.array([1], np.int32),
        np.array([0, 1]),
        np.array([200.0]),
        np.array([1], np.int8),
        np.array([2], np.int32),
        np.array([0, 4]),
        query,
        np.ones(4, np.float32),
        np.arange(4, dtype=np.uint32),
        np.array([2, 2, 2, -1], np.int32),
        np.full(4, 200.0),
        np.array([1, 1, 1, -1], np.int8),
        np.array([2, 2, 2, 3], np.int32),
        np.ones(4, bool),
        np.arange(5) * 4,
        ref,
        np.ones(len(ref), np.float32),
    )
    assert received.tolist() == [[4, 2, 1, 1, 1]]


def test_closure_uses_aliases_from_middle_references():
    table = pl.DataFrame(
        {"key": ["a", "b", "c", "d"], "train_ik14s": [["x"], ["x", "y"], ["y"], None], "mol_id": np.arange(4)}
    )
    denied = cover.closed(table, np.array([False, False, True, False]))
    assert denied.tolist() == [True, True, True, False]
