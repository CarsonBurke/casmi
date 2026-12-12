import numpy as np
import polars as pl
import pytest

from scripts.discovery import atom_local_grade as local


def test_intervention_is_subtracted_before_log_mass_transport():
    slots = pl.DataFrame(dict(qid=[0, 0, 0], formula=["A"] * 3, ik14=list("abc")))
    base = np.array([0.0, -1.0, -2.0])
    source = local.grade.ref.source_positions(slots, base, np.array([True, True, False]))
    scores = {f"x_endpoint_{arm}": np.array([1.0, -2.0, 40.0], np.float32) for arm in local.issue.ARMS}
    scores["x_endpoint_intact"] = np.array([-3.0, 2.0, -9.0], np.float32)
    raw = local.extract(scores, "x", "endpoint")
    assert np.array_equal(raw["local"], [-4.0, 4.0, -49.0])
    values, primary, diagnostics = local.compare(
        source, lambda x, listed=False: x, dict.fromkeys(local.MODELS, raw)
    )
    assert len(set(primary)) == 6 and not set(primary).intersection(diagnostics)
    z = values["mass_endpoint_local"]
    assert np.allclose(z, [-1.0, 0.0, -2.0])
    assert np.array_equal(values["fixed_grounded_local"], [-1.0, 0.0, -2.0])
    scores["x_endpoint_count"][0] = np.nan
    with pytest.raises(ValueError, match="invalid scores"):
        local.extract(scores, "x", "endpoint")
