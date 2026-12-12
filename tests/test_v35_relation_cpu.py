"""FP64 values, ties and masks against the original complete-batch model."""

import pytest
import torch

from casmi.v35.relation_cpu import score
from casmi.v35.relational import ARMS
from scripts.v35.profile_relation_cpu import models, random_inputs


@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_aligned_tiles_keep_every_logit_including_real_ties_and_padding(arm):
    model = models()[arm]
    for shape in [(9, 41, 48), (7, 41, 39), (72, 4, 39), (85, 1, 48), (10, 7, 1), (3, 4, 0)]:
        args = random_inputs(*shape)
        x, g, w, valid = args
        original = tuple(a.clone() for a in args)
        ref = model(*args)
        got = score(model, x, g, w, valid)
        assert torch.equal(ref, got)
        assert torch.isneginf(got[~valid]).all()
        assert torch.isfinite(got[valid]).all()
        if shape[1] > 1:
            # The original CPU kernels can split byte-identical evidence by
            # one ULP. Preserve every actual tie and every strict comparison.
            expected = (ref[::2, 0] - ref[::2, 1]).sign()
            assert (expected == 0).any()
            assert torch.equal(expected, (got[::2, 0] - got[::2, 1]).sign())
        assert all(torch.equal(a, b) for a, b in zip(original, args, strict=True))


def test_carry_short_tail_and_keep_complete_scan_axes():
    model = models()["recycled"]
    shapes = []
    hook = model.register_forward_pre_hook(lambda m, args: shapes.append(tuple(args[0].shape)))
    try:
        score(model, *random_inputs(169, 1, 48))
        assert shapes == [(84, 1, 48, 16), (85, 1, 48, 16)]
        shapes.clear()
        score(model, *random_inputs(10, 41, 48))
        assert shapes == [(4, 41, 48, 16), (4, 41, 48, 16), (2, 41, 48, 16)]
    finally:
        hook.remove()


def test_no_training_or_precision_fallback():
    model = models()["local"]
    x, g, w, valid = random_inputs(2, 4, 1)
    with pytest.raises(ValueError):
        score(model.train(), x, g, w, valid)
    model.eval()
    for wrong in (x.float(), x.to("meta"), x[:1]):
        with pytest.raises(ValueError):
            score(model, wrong, g, w, valid)
