from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.path_ion_full.pack import select_instances
from scripts.specworld.physics_v5_fold import Plan, check_epoch, complement_roles


def test_complement_roles_excludes_held_families_and_keeps_the_physical_order():
    routes = pl.DataFrame({"scan": [12, 32, 17, 20], "mol_id": [3, 1, 2, 3], "fold": [2, 0, 1, 2]})
    roles = pl.DataFrame({
        "qid": [3, 2, 1], "fold": [2, 1, 0], "group": ["g3", "g2", "g1"], "family": ["f3", "f2", "f1"],
    })
    selected, ancestry, count = complement_roles(routes, roles, 2)
    assert count == 2
    assert ancestry.rows() == [("g1", "f1"), ("g2", "f2")]
    np.testing.assert_array_equal(selected, [17, 32])
    drawing, physical = select_instances(np.array([202, 303, 101, 303]), np.array([17, 12, 32, 20]), selected)
    np.testing.assert_array_equal(drawing, [202, 101])
    np.testing.assert_array_equal(physical, [17, 32])


def test_complement_rejects_a_group_or_family_crossing_the_held_fold():
    routes = pl.DataFrame({"scan": [12, 17, 20], "mol_id": [3, 2, 1], "fold": [2, 1, 0]})
    roles = pl.DataFrame({
        "qid": [3, 2, 1], "fold": [2, 1, 0], "group": ["g3", "g2", "g1"], "family": ["f3", "f1", "f1"],
    })
    with pytest.raises(ValueError, match="family crosses"):
        complement_roles(routes, roles, 1)
    with pytest.raises(ValueError, match="differ from signed owners"):
        complement_roles(routes.head(2), roles, 1)


def test_prepared_epoch_checks_each_scan_and_inherited_drawing():
    parent = SimpleNamespace(adducts=("[M+H]+",), hits=17, roster=np.array([[105, 5], [101, 1], [104, 4]]))
    source = {"held_fold": 1}
    plan = Plan(parent, np.array([4, 5]), pl.DataFrame(), source, Path("audit.json"), Path("features"))
    expanded = SimpleNamespace(
        adducts=parent.adducts, hits=parent.hits, source={"selection": source}, roster=np.array([[105, 5], [104, 4]]),
    )
    check_epoch(plan, expanded)
    expanded.roster[1, 0] = 106
    with pytest.raises(ValueError, match="inherited physical drawing"):
        check_epoch(plan, expanded)
