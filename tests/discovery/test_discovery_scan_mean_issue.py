"""Two independent scan projections and their exact repeated reader controls."""

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import scan_marks
from scripts.discovery import event_grade
from scripts.discovery import scan_mean_issue as issue


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_group_means_ignore_missing_and_keep_discontiguous_scan_owners_separate(dtype):
    peaks = torch.zeros(3, 6, 16)
    peaks[:, :, 5] = torch.tensor([0, 1, 0, 1, 2, 0])
    peaks[0, :5, 2] = 1
    peaks[1, :3, 2] = 1
    latent = torch.arange(18, dtype=dtype).reshape(3, 6, 1)
    latent[peaks[..., 2] == 0] = torch.nan
    scan, owner = issue.group_means(peaks, latent)
    assert scan.dtype == owner.dtype == dtype
    assert scan[..., 0].tolist() == [[1, 2, 1, 2, 4, 0], [7, 7, 7, 0, 0, 0], [0] * 6]
    assert owner[..., 0].tolist() == [[2, 2, 2, 2, 2, 0], [7, 7, 7, 0, 0, 0], [0] * 6]
    perm = torch.tensor([5, 1, 4, 3, 0, 2])
    other = issue.group_means(peaks[:, perm], latent[:, perm])
    for actual, expected in zip(other, (scan, owner), strict=True):
        assert torch.equal(actual, expected[:, perm])


@torch.no_grad()
def test_exact_controls_and_independent_reliability_and_assignment_branches():
    torch.manual_seed(1)
    net = scan_marks.Reader("complete").eval()
    net.encode[-1].weight.normal_(std=0.8)
    net.exposure.rule[-1].weight.normal_(std=0.8)
    args = _args()[:-1]
    context = torch.randn(1, 2, 48).bfloat16()
    effects = issue.interventions(net, args, context)
    for name, mode in (("complete", "aligned"), ("reverse", "reverse"), ("erased", "erased")):
        assert torch.equal(effects[name], net(*args, context, mode=mode))
    assert torch.equal(effects["mean_scan"], effects["mean_owner"])
    assert not torch.equal(effects["complete"], effects["mean_scan"])
    for name, flag in (("quality_only", "assignments"), ("assignments_only", "quality")):
        setattr(net, flag, False)
        assert torch.equal(effects[name], net(*args, context))
        setattr(net, flag, True)
    # One anchor per scan. Replacing scan means now preserves both coordinates.
    args[1][0, 1, 5] = 2
    per_peak = issue.interventions(net, args, context)
    for key in ("quality_aligned", "assignments_aligned", "mean_scan", "reverse"):
        assert torch.equal(per_peak[key], per_peak["complete"])
    assert torch.equal(per_peak["quality_scan"], per_peak["quality_only"])
    assert torch.equal(per_peak["assignments_scan"], per_peak["assignments_only"])
    assert all(torch.isfinite(v).all() and not v[0, 1:].any() for v in per_peak.values())
    event_grade.declaration(issue)
