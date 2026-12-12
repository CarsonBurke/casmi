"""Fit-only input validation, query randomization and relative targets."""

import numpy as np
import pytest
from test_v34_nomination_grid import fixture

from scripts.v34 import nomination_grid as grid
from scripts.v35 import choices


def _source():
    d, old, extra = fixture()
    old["obs"][:, :, 4] = 0.1
    old["obs"][:, :, 6] = 0
    old["obs"][:, :, -2:] = np.repeat(old["global"][:, :, 1::-1], np.diff(d["off"]), axis=0)
    old["obs"][d["off"][2] : d["off"][4]] = np.nan
    return d, old, extra


def test_only_fit_measurements_survive_permutation_and_recover_real_target():
    d, old, extra = _source()
    direct = choices._pack(d, old, extra)
    original = grid.assemble(d, old, extra)
    uniform = choices._pack_uniform(d, original)
    assert set(direct) == set(uniform) == {"obs", "global", "start", "ion_off", "target"}
    for key in direct:
        np.testing.assert_array_equal(direct[key], uniform[key])
        assert direct[key].flags.c_contiguous
    choices._validate(direct, empty_queries=1)
    # Each old global score identifies its scan and side independently of
    # the implementation of the random permutation.
    expected = old["global"][d["original"], np.arange(len(d["original"])) % 2]
    index = direct["start"][:-1] + direct["target"]
    actual = direct["global"][index]
    assert not np.array_equal(actual, expected)
    np.testing.assert_array_equal(actual[np.argsort(actual[:, 0])], expected)
    assert (direct["target"] < np.diff(direct["start"])).all()
    assert not np.array_equal(original["global"], direct["global"])
    for i, rec in enumerate(direct["global"]):
        (src,) = np.flatnonzero(np.all(rec == original["global"], axis=1))
        a, b = direct["ion_off"][i : i + 2]
        x, y = original["ion_off"][src : src + 2]
        np.testing.assert_array_equal(direct["obs"][a:b], original["obs"][x:y])


@pytest.mark.parametrize("bad", ["global", "blank", "obs", "missing", "target", "count", "broadcast"])
def test_rejects_bad_measurements_even_in_a_global_only_query(bad):
    d, old, extra = _source()
    out = choices._pack(d, old, extra)
    blank = np.flatnonzero(np.diff(out["ion_off"]) == 0)[0]
    if bad == "global":
        out["global"][blank, 2] = np.inf
    elif bad == "blank":
        out["global"][blank] = 0
    elif bad == "obs":
        out["obs"][0, 3] = np.nan
    elif bad == "missing":
        out["obs"][0, 6] = 1
    elif bad == "broadcast":
        out["obs"][0, 14] += 1
    elif bad == "count":
        out["ion_off"][1] += 1
    else:
        out["target"][0] = out["start"][1]
    with pytest.raises(ValueError):
        choices._validate(out, empty_queries=1)


def test_reject_misrouted_sources_and_missing_answers():
    d, old, extra = _source()
    src = grid.assemble(d, old, extra)
    with pytest.raises(ValueError, match="uniform"):
        choices._pack_uniform(d, src | dict(candidate=src["candidate"][::-1]))
    with pytest.raises(ValueError, match="choice"):
        choices._shuffle(d | dict(start=np.zeros_like(d["start"])))
    extra["position"][0] = extra["position"][1]
    with pytest.raises(ValueError, match="membership"):
        choices._pack(d, old, extra)
    d["candidate"][0] = 1
    with pytest.raises(ValueError, match="correct drawing"):
        choices._shuffle(d)


def test_rejects_unsigned_grid_before_accessing_any_role():
    with pytest.raises(ValueError, match="training grid"):
        choices.fit(grid_sha="different")
