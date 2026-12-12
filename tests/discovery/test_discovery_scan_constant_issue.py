import torch
from test_inverse_observable_products import _args

from scripts.discovery import scan_constant_issue as issue


def _constants():
    return dict(
        vectors={k: [0.0] * size for k, size in issue.constants.WIDTH.items()},
        groups={
            k: {"moments": {arm: dict(scale=0.4 + 0.1 * i) for arm in issue.constants.CHECKPOINTS}}
            for i, k in enumerate(("all", *issue.constants.CELLS))
        },
    )


def test_scale_band_boundaries_and_padding():
    constants = issue.Anchors(_constants(), "cpu")
    peaks = torch.zeros(8, 3, 16)
    peaks[:, 0, 9] = torch.tensor([0, 1, 2, 3, 4, 8, 9, 105])
    original = torch.arange(16, dtype=torch.float32).view(8, 2)
    global_score, by_length = constants.scale("complete", original, peaks)
    torch.testing.assert_close(global_score, 0.4 * original)
    torch.testing.assert_close(
        by_length, torch.tensor([0.4, 0.5, 0.6, 0.6, 0.7, 0.7, 0.8, 0.8])[:, None] * original
    )


@torch.no_grad()
def test_constants_and_density_preserve_original_arms():
    torch.manual_seed(9)
    nets = {k: issue.TRAIN.make(k) for k in issue.constants.CHECKPOINTS}
    for net in nets.values():
        net.encode[-1].weight.normal_(std=0.8)
        net.exposure.rule[-1].weight.normal_(std=0.8)
    context = torch.randn(1, 2, 48).bfloat16()
    args = _args()[:-1]
    constants = issue.Anchors(_constants(), "cpu")
    result = issue.intervene(nets, args, context, constants)
    assert set(result) == set(issue.ARMS) - {"cross", "repeat"}
    for k in nets:
        assert torch.equal(result[k], nets[k](*args, context))
    assert torch.equal(
        result["mean_owner"], issue.parent.interventions(nets["complete"], args, context)["mean_owner"]
    )
    for k in ("global_projection", "input_mean", "erased"):
        assert torch.equal(result[k], nets["complete"](*args, context, mode="erased"))
    assert torch.equal(result["quality_constant"], nets["quality"](*args, context, mode="erased"))
    for key, cols in (("density", slice(8, None)), ("other", slice(0, 8))):
        modified = context.clone()
        modified[..., cols] = 0
        assert torch.equal(result[key], nets["complete"](*args, modified))
    assert all(torch.isfinite(v).all() and not v[0, 1:].any() for v in result.values())
