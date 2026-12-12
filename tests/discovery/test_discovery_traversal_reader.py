"""Frozen V5 geometry controls on small synthetic evidence and nonzero projections."""

import numpy as np
import pytest
import torch
from test_discovery_density_oracle import _fixture
from test_discovery_density_oracle import writer as writer
from test_v33_live_writer import bundle as bundle

from casmi.aligned.writer import evidence_fields
from scripts.discovery import density
from scripts.discovery import traversal_cost as cost
from scripts.discovery.traversal_reader import projected_reads


@pytest.mark.parametrize("condition", density.CONDITIONS)
@torch.inference_mode()
def test_nontrivial_context_and_repeated_owner_addresses(writer, condition):
    m = writer.model
    a = _fixture(writer, False)
    formula = torch.from_numpy(a["formula"])
    ev = {k: torch.from_numpy(a[k]) for k in evidence_fields(m.config)}
    if condition == "repaired":
        ev["p_sw"] = torch.from_numpy(a["p_sw_repaired"])
    ctx = {k: torch.from_numpy(a[k]) for k in density.CONTEXT}
    encoded = density._encode(m, formula, ev, ctx, condition)
    indices = ([2, 1, 0, 3, 0], [1, 4, 4, 8], [5, 7, 8, 1])
    blocks = [
        (torch.from_numpy(a["tokens"][ids, :width]).long(), torch.from_numpy(a["index"][ids]))
        for ids, width in zip(indices, (8, 6, 9), strict=True)
    ]
    reference = [m.read(tok, ix, formula, *encoded) for tok, ix in blocks]
    seen = []
    handle = m.decoder[0].cross_kv.register_forward_hook(lambda mod, inputs, out: seen.append(len(out)))
    try:
        actual = projected_reads(m, formula, encoded, blocks)
    finally:
        handle.remove()
    assert seen == ([5, 4, 4] if condition == "prior" else [4])
    for expected, score in zip(reference, actual, strict=True):
        torch.testing.assert_close(score, expected, rtol=0, atol=1e-5)
        assert not score.requires_grad
    assert projected_reads(m, formula, encoded, []) == []
    with pytest.raises(ValueError, match="memory rows"):
        projected_reads(m, formula[:-1], encoded, blocks)
    with pytest.raises(ValueError, match="evaluation"):
        projected_reads(m.train(), formula, encoded, blocks)


def test_matched_plan_and_causal_states():
    raw = np.array([[1, 4, 2, 0], [1, 4, 5, 2], [1, 4, 2, 0], [0, 0, 0, 0]], np.uint8)
    other = raw.copy()
    other[1] = [1, 5, 4, 2]
    index = np.array([0, 0, 1, -1])
    length = (raw != 0).sum(1)
    plan = list(
        cost.paired_plan(
            {"index": index, "length": length}, length, (raw != other).any(1), group_batch=2, slot_batch=2
        )
    )
    flat = np.stack((raw, other), 1).reshape(-1, 4)
    included = []
    for _, group, blocks in plan:
        for target, owner, width in blocks:
            assert np.array_equal(index[target // 2], group[owner])
            assert width >= (flat[target] != 0).sum(1).max()
            included.extend(target)
    assert sorted(included) == [0, 2, 3, 4]
    info = cost.prefix_cost(
        flat[included], index[np.array(included) // 2], np.ones((2, 16)), np.array([True, False])
    )
    # First group has BOS, 4, 45, 5 and 54. The second adds BOS, 4 for
    # free only. Prior may merge the same prefixes across equal compositions.
    assert info["targets"] == 10
    assert info["grouped"] == 7
    assert info["prior"] == 5
    assert info["distinct"] == 17
    assert cost.projections(plan)["rows"] == 4
