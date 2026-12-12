import numpy as np
import pytest
import torch

from scripts.v34.finalists import project


def test_preserve_published_feature_scales_and_arm_ranges():
    off, q = np.array([0, 2, 2, 5]), np.zeros((5, 8), np.float32)
    widths = {"paths": 78, "physics": 16, "edit": 32}
    norm = {name: (torch.zeros(w), torch.ones(w)) for name, w in widths.items()}
    blocks = {name: np.ones((5, 2, w), np.float32) * w for name, w in widths.items()}
    data = project(off, q, blocks, norm)
    for key, w in widths.items():
        start, end = data.sections[key]
        v = data.features[..., start:end]
        assert v.shape == (5, 2, w)
        torch.testing.assert_close(
            v, torch.asinh(torch.asinh(torch.full_like(v, float(w), dtype=torch.float))).bfloat16()
        )
    assert data.select("physics").sections == {"physics": (0, 16)}
    torch.testing.assert_close(
        data.select("no_edit").select("physics").features, data.select("physics").features
    )
    with pytest.raises(ValueError):
        project(np.array([0, 3, 2, 5]), q, blocks, norm)
    with pytest.raises(ValueError):
        project(off, q, {**blocks, "physics": blocks["edit"]}, norm)
