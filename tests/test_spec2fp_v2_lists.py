import numpy as np
import polars as pl

from casmi.chem import MORGAN_BITS
from casmi.inverse.fingerprint import FP_DIM
from casmi.spec2fp.fingerprints import BITS
from scripts.spec2fp.v2_lists import measured_lists


def test_measured_lists_keep_exact_formulas_and_distinct_metric_keys():
    groups = pl.DataFrame({
        "group": list(range(8)),
        "owner": [7, 0, 1, 2, 3, 0, 5, 6],
        "stratum": ["e180", "public_np", "public_np", "public_np", "public_np",
                    "public_other", "public_other", "public_other"],
    })
    members = pl.DataFrame({
        "owner": list(range(8)),
        "formula": ["C2H6O"] * 5 + ["C2H4O"] * 2 + ["C2H6O"],
        "metric_key": ["A", "A", "B", "C", "C", "D", "E", "F"],
        "known_formula": [True] * 7 + [False],
    })
    packed = np.zeros((8, BITS // 8), dtype=np.uint8)
    packed[:, FP_DIM // 8] = [0b0111, 0b0111, 0b1111, 0b0011, 0b0011, 0b0111, 0b0111, 0b0111]

    ids, rows, geometry = measured_lists(groups, members, packed, np.array([1], dtype=np.int32))

    # The native A anchor excludes its alternative drawing only in its own cohort.
    assert ids.tolist() == [3, 4, 5, 6, 7]
    assert rows[:, :3].tolist() == [[2, 0, 3], [3, 0, 2], [0, 2, 3], [5, 6, -1], [6, 5, -1]]
    assert (rows[:, 3:] == -1).all()
    assert geometry["strata"]["public_np"]["measured_rows"] == 2
    assert geometry["strata"]["public_other"]["measured_rows"] == 3


def test_measured_lists_break_similarity_ties_by_owner_ordinal():
    groups = pl.DataFrame({"group": [0], "owner": [0], "stratum": ["public_np"]})
    members = pl.DataFrame({
        "owner": [0, 1, 2], "formula": ["C3H6O"] * 3,
        "metric_key": ["A", "B", "C"], "known_formula": [True] * 3,
    })
    packed = np.zeros((3, BITS // 8), dtype=np.uint8)
    # Use the last r2 byte so testing catches an accidental slice of the preceding bit families.
    packed[:, (FP_DIM + MORGAN_BITS) // 8 - 1] = [0b0011, 0b0001, 0b0010]
    _, rows, _ = measured_lists(groups, members, packed, np.empty(0, dtype=np.int32))
    assert rows[0, :3].tolist() == [0, 1, 2]
