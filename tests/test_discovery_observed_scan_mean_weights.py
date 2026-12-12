import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import scan_marks
from scripts.discovery import observed_scan_mean_weights as audit


def test_secant_at_coincident_and_negative_activations():
    x = torch.tensor([-8.0, -1.5, 0.0, 2.0], dtype=torch.float64)
    p = x.sigmoid()
    slope = p * (1 - p)
    assert torch.allclose(audit._secant(x, x), slope)
    assert torch.allclose(audit._secant(x, x + 1e-10, silu=True), p + x * slope)
    assert torch.allclose(audit._secant(x, -x, silu=True) * (2 * x), x)


@torch.no_grad()
def test_foreground_secant_closure_and_signed_hidden_partition():
    torch.manual_seed(14)
    net = scan_marks.Reader("complete")
    net.encode[-1].weight.normal_(std=0.3)
    net.exposure.rule[-1].weight.normal_()
    net.repeat.weight.normal_()
    peaks = torch.zeros(3, 5, 16)
    peaks[:2, :2] = _args()[1]
    peaks[1, 1, 5] = 1
    x = torch.randn(3, 5, 48).bfloat16()
    x[0, 0, 0] = 8
    x[1, :, 0] = 2
    result = audit.inspect(net, peaks, x)
    assert result["discrepancy"] < 2e-6
    cell = result["cells"]["all"]
    assert cell["anchors"] == 4
    assert sum(v["mean"] for v in cell["fields"].values()) == pytest.approx(cell["delta"]["mean"], abs=1e-6)
    assert sum(v["mean"] for v in cell["groups"].values()) == pytest.approx(cell["delta"]["mean"], abs=1e-6)
    for summary in result["projections"].values():
        assert summary["within"] + summary["between"] + summary["owner"] == pytest.approx(1.0)
        for axis in ("all", "residual"):
            for level in ("fields", "groups"):
                assert sum(summary[axis][level].values()) == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(ValueError, match="development"):
        audit.observations("test")
