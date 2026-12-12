import numpy as np
import polars as pl

from scripts.discovery.bio_position import support
from scripts.discovery.bio_position_grade import effects


def test_leave_formula_out_and_keep_largest_matching_core():
    cuts = pl.DataFrame(
        {
            "ik14": ["X", "Y", "U", "V", "Z", "X", "Y", "A", "B", "C"],
            "core": ["A", "B", "B", "B", "B", "C", "D", "C", "C", "C"],
            "free": ["ab"] * 5 + ["cd"] * 5,
            "sub": ["g", "g", "isom", "p", "q", "h", "h", "u", "v", "w"],
            "sub_formula": ["F", "F", "F", "P", "Q", "H", "H", "U", "V", "W"],
            "n_core": [9] * 5 + [6] * 5,
        }
    ).with_columns(pl.col("ik14").alias("key"))
    rows = pl.DataFrame({"i": [0, 0, 0], "j": [0, 1, 2], "ik14": ["X", "Y", "Z"], "key": ["X", "Y", "Z"]})
    values = effects(rows, support(cuts), (1, 3))
    np.testing.assert_allclose(values["exact"], [[np.nan, np.log(3), np.nan]])
    np.testing.assert_allclose(values["broad"], [[np.nan, np.log(3 / 4), np.log(3 / 4)]])
