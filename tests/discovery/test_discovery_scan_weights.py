import numpy as np
import torch

from casmi.inverse.scan_pair import ScanPair
from scripts.discovery import scan_intervene as audit
from scripts.discovery import scan_weights, weight_pairs


def test_observed_and_diagonal_change_only_off_diagonal_covariance():
    x = torch.tensor([[0.7, 0, 0.7], [0, 0.7, 0.7], [0, 0.7, 0.0]])
    ptr = torch.tensor([0, 2, 3, 3])
    mean = torch.stack([x[:2].mean(0), x[-1]])
    variance = torch.stack([x[:2].var(0, correction=0), torch.zeros_like(x[0])])
    index = torch.tensor([[1, 3], [2, 3]])
    values = torch.tensor([[0.3, 0], [0.5, 0]])
    for arm in ["paired", "diagonal"]:
        model = ScanPair(arm, ion_width=3, rank=3, width=3, hidden=8, channels=(8,)).eval()
        aux = (x, ptr) if arm == "paired" else (mean, variance)
        signals, _ = audit.projected(model, index, values, (x, ptr), (mean, variance))
        assert model.scan_arm == arm
        torch.testing.assert_close(signals[arm], model.project((index, *aux), values))
        torch.testing.assert_close(audit.readout(model, signals[arm]), model.spectrum(index, values, *aux)[0])
        torch.testing.assert_close(signals["paired"][1], signals["diagonal"][1])
        torch.testing.assert_close(signals["off"], values[:, :1] * model.mass[[1, 2]])
        assert not torch.allclose(signals["paired"][0], signals["diagonal"][0])


def test_signed_exchange_and_outcome_accounting():
    margins = dict(
        native=np.array([[2.0, -1.0], [0.1, 0.2], [-0.3, -0.2]]),
        changed=np.array([[1.0, 1.0], [0.5, -0.1], [0.4, -0.1]]),
    )
    result = audit.summarize(margins, "native", np.arange(6).reshape(3, 2), np.ones(3, dtype=bool))
    a, b = result["arms"].values()
    assert (a["both"], a["assigned"], a["strict"]) == (1, 2, 3)
    assert (b["both"], b["assigned"], b["strict"]) == (1, 3, 4)
    assert (b["gained"], b["lost"], b["flips"]) == (2, 1, 3)


def test_geometry_and_drawn_support():
    assert scan_weights.profile(torch.eye(5))["participation"] == 5
    bits = np.zeros((4, 1152), np.uint8)
    bits[:, 0] = [5, 3, 15, 9]
    bits[1, 256:] = 255
    a, b, t = weight_pairs.build(bits, np.array([0, 0, 0, 1]))
    assert list(zip(a, b, strict=True)) == [(0, 1), (0, 2), (1, 2)]
    np.testing.assert_allclose(t, [1 / 3, 0.5, 0.5])
