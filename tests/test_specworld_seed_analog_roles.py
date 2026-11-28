import json
from types import SimpleNamespace

import numpy as np
import pytest

from casmi import receipt
from casmi.e2s import coupling, graphs
from scripts.specworld import seed_analog_roles as roles


def test_near_alignment_uses_a_feasible_integral_label_certificate():
    left, right = graphs.tensors("CCO"), graphs.tensors("COC")
    result = roles.near_alignment(left, right)
    actual = coupling._read(left, right, result.target_to_donor, across=True)
    assert result.lower <= result.upper == actual.n_diff <= roles.MAX_DISTANCE
    assert result.target_to_donor.dtype == np.int16

    left, right = graphs.tensors("CC"), graphs.tensors("CCC")
    result = roles.near_alignment(left, right)
    assert result.upper == coupling._read(left, right, result.target_to_donor, across=True).n_diff == 4
    assert roles.near_alignment(left, graphs.tensors("CCCCCCCCCCCCCC")) is None
    with pytest.raises(ValueError, match="integral"):
        roles.near_alignment(left, graphs.tensors("c1ccccc1"))


def test_signed_role_pack_reverses_native_map_and_refuses_selection_donors(tmp_path):
    # First physical graph in the solve order is the second measured owner.
    data = SimpleNamespace(
        fit=np.array([0, 1]), keys=np.array(["a", "b", "c"]), binding={"fit": 2},
        graph_data=SimpleNamespace(
            rows=np.array([0, 1, 2]), atom_offsets=np.array([0, 2, 5, 6]),
            atom_counts=np.array([2, 3, 1]), atom=np.zeros((6, 9), np.int8),
        ),
        kekule=SimpleNamespace(member_supported=np.ones(3, bool), member_row=np.array([7, 3, 8])),
        kekule_binding={"exact": True},
        flow=SimpleNamespace(
            max_analogs=2, scan_member=np.array([0, 1, 2]),
            _donors=lambda _: np.array([[1, 2], [-1, -1]]),
        ),
    )
    admitted = roles._admitted(data)
    np.testing.assert_array_equal(admitted, [[0, 1, 1, 1]])
    task = np.array([[3, 7, 2]])
    solution = {0: roles.NearAlignment(2, 4, np.array([1, -1, 0], np.int16))}
    pack = roles._tables(data, task, admitted, np.array([0]), solution)
    outputs = {}
    for name, values in zip(roles.ARRAYS, pack, strict=True):
        file = tmp_path / f"{name}.npy"
        np.save(file, values, allow_pickle=False)
        outputs[name] = receipt.file_digest(file)
    stamp = tmp_path / "manifest.json"
    stamp.write_text(json.dumps({
        "format": roles.FORMAT, "columns": roles.COLUMNS, "distance_cap": roles.MAX_DISTANCE,
        "outputs": outputs, "flow": data.binding, "bond_labels": data.kekule_binding,
    }))
    opened = roles.SeedAnalogRoles.open(tmp_path, data)
    index = opened.for_target(0)
    np.testing.assert_array_equal(opened.pairs[index], [[0, 1, 1, 1, 2, 4]])
    np.testing.assert_array_equal(opened.alignment(index.start), [2, 0])
    assert opened.for_target(1).start == opened.for_target(1).stop
    assert opened.binding == receipt.file_digest(stamp)
    pack[0][0, 1] = 2
    with pytest.raises(ValueError, match="do not replay"):
        roles._validate(roles.SeedAnalogRoles(*pack, {}), data)
