"""The same chemical class may recur in several slots for several owners."""

import numpy as np
import pytest
import torch

from casmi.inverse import trajectory_ladder_pack as pack
from scripts.discovery import trajectory_ladder_plan as plan


def fixture():
    # Three drawings, one empty, twice under a different observation.
    return dict(
        signature=np.arange(3 * 56, dtype=np.uint8).reshape(3, 56),
        mass=np.array([0, 1, 0], np.int32),
        entry=np.array([[1, 0, 3, 3, 0], [0, 0, 3, 0, 2]], np.int32),
        cut_off=np.array([0, 2, 2, 3], np.int32),
        code=np.array([1, 0, 2], np.int32),
        hit_off=np.array([0, 1, 3, 3, 4], np.int32),
        hit_count=np.array([3, 0, 1, 1, 0, 0], np.uint16),
        hits=np.array([[t, 0, 0, 4, 0, 0, 0, 0] for t in range(4)], np.uint8),
        moments=np.arange(256, dtype=np.uint8).reshape(4, 2, 32),
    )


def test_duplicate_classes_and_sentinel_padding():
    table = fixture()
    ids = np.array([1, 0, 0], np.int32)
    valid = np.array([True, True, False])
    cost = plan.costs(table["entry"], table["cut_off"], table["hit_count"], 4)
    np.testing.assert_array_equal(cost, [[5, 5], [1, 0]])
    got = pack.reference(table, ids, valid, 4)
    assert got.output.tolist() == [1, 2, 6, 6, 3, 4, 5, 0, 6, 6, 6, 6]
    b = got.batch
    assert b.candidate.tolist() == [1, 4, 4, 6, 7, 7]
    assert b.hit[:, 0].tolist() == [1, 2, 0, 0, 3]
    assert b.hit[:, 1].tolist() == [0, 0, 1, 0, 0]
    assert b.edge.tolist() == [1, 1, 2, 3, 4]
    torch.testing.assert_close(got.moments[2], got.moments[3])
    pack.check(table, ids, valid, 4, got)
    b.edge[0] = 2
    with pytest.raises(ValueError, match="edge"):
        pack.check(table, ids, valid, 4, got)


def test_reject_crossed_addresses():
    f = fixture()
    starts = np.array([0, 3, 6])
    drawing = np.zeros(2, np.int64)
    plan.validate(f["entry"], 6, starts, drawing)
    f["entry"][0, 3] = 0
    with pytest.raises(ValueError, match="crossed owner"):
        plan.validate(f["entry"], 6, starts, drawing)


def test_one_machine_word_holds_both_endpoint_fields():
    row = torch.arange(24, dtype=torch.uint8).view(3, 2, 4)
    words = row.flatten(1).view(torch.int64)
    assert words.shape == (3, 1)
    torch.testing.assert_close(words.view(torch.uint8).view_as(row), row)


def test_packed_kernel_offline_typecheck():
    # Explicit architecture, no device access. Reject constexpr collisions,
    # pointer-width mismatches and unrepresentable packed reductions.
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    names = pack._pack.arg_names
    types = (
        ["*i32"] * 5
        + ["*i64", "*i32", "*i32", "*i64"]
        + ["*i64"] * 3
        + ["*i32", "*i32", "*i64", "*i32", "*i32", "constexpr", "constexpr"]
    )
    src = ASTSource(
        pack._pack, signature=dict(zip(names, types, strict=True)), constexprs={"C": 162048, "H": 139264}
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 1})
    assert compiled.asm["ptx"]
