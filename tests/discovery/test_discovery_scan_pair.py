from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import isomer, scan_pair
from scripts.discovery.scan_inputs import Rows


def sample():
    # Equal marginals, different pairings at four increasing energies.
    x = np.eye(4, dtype=np.float32)
    a = x[[0, 1]].sum(0)
    b = x[[0, 3]].sum(0)
    data = np.stack([a, 1 - a, 1 - a, a, b, 1 - b, 1 - b, b, a]) / np.float32(np.sqrt(2))
    row, col = np.nonzero(data)
    return SimpleNamespace(
        owners=np.arange(3),
        owner_offsets=np.array([0, 4, 8, 9]),
        indptr=np.r_[0, np.bincount(row).cumsum()],
        indices=col,
        values=data[row, col],
    )


def models():
    options = dict(ion_width=4, rank=4, width=5, hidden=8, channels=(8,))
    a, b = (scan_pair.ScanPair(arm, **options).eval() for arm in scan_pair.ARMS)
    with torch.no_grad():
        a.pair.weight.copy_(torch.eye(4).repeat(2, 1))
    b.load_state_dict(a.state_dict())
    return a, b


def test_collision_and_marginals():
    x = sample()
    r = Rows(x, x.owners, "cpu", width=4)
    a, b = models()
    ix = torch.arange(3)
    full = a.moment(*r.batch(ix)).view(-1, 4, 4)
    diag = b.moment(*r.batch(ix, arm="diagonal")).view(-1, 4, 4)
    torch.testing.assert_close(r.mean[0], r.mean[1])
    torch.testing.assert_close(diag[0], diag[1])
    torch.testing.assert_close(full.diagonal(dim1=1, dim2=2), diag.diagonal(dim1=1, dim2=2))
    torch.testing.assert_close(full[-1], diag[-1])
    assert full[0, 0, 1].item() == pytest.approx(0.25)
    assert full[1, 0, 1].item() == 0
    assert diag[1, 0, 1].item() == pytest.approx(0.125)
    energy = torch.tensor([-3.0, -1.0, 1.0, 3.0])
    torch.testing.assert_close(energy @ r.scans[:4], energy @ r.scans[4:8])


@pytest.mark.parametrize("arm", scan_pair.ARMS)
def test_moment_and_derivative_match_dense_reference(arm):
    x = sample()
    r = Rows(x, x.owners, "cpu", width=4)
    m = scan_pair.ScanPair(arm, ion_width=4, rank=3, width=5, hidden=8, channels=(8,))
    ids = torch.tensor([2, 1, 1, 0])
    p = m.moment(*r.batch(ids, capacity=19, arm=arm))
    la, lb = m.pair.weight.chunk(2)
    ref = []
    for i in ids:
        v = r.scans[r.offsets[i] : r.offsets[i + 1]]
        matrix = v.T @ v / len(v)
        if arm == "diagonal":
            matrix = torch.outer(v.mean(0), v.mean(0)) + torch.diag(v.var(0, correction=0))
        ref.append(la @ matrix @ lb.T)
    q = torch.stack(ref).flatten(1)
    torch.testing.assert_close(p, q)
    g = torch.randn_like(p)

    def grad(y):
        return torch.autograd.grad(y, m.pair.weight, g)[0]

    torch.testing.assert_close(grad(p), grad(q))
    # Padding and row order must never influence a score.
    r.scans[:4] = r.scans[:4].flip(0)
    torch.testing.assert_close(p, m.moment(*r.batch(ids, arm=arm)))


def test_model_uses_covariance_only_in_treatment_and_in_both_interfaces():
    x = sample()
    r = Rows(x, x.owners, "cpu", width=4)
    a, b = models()
    ids = torch.arange(3)
    index = torch.tensor([[0, 1, 5]]).expand(3, -1)
    values = torch.tensor([[0.5, 0.5, 0.0]]).expand(3, -1)
    query = a.spectrum(index, values, *r.batch(ids))[0]
    control = b.spectrum(index, values, *r.batch(ids, arm="diagonal"))[0]
    assert not torch.allclose(query[0], query[1])
    torch.testing.assert_close(control[0], control[1])
    torch.testing.assert_close(query[2], control[2])
    bits = torch.eye(8)[:3]
    packed = (index, *r.batch(ids))
    torch.testing.assert_close(a(packed, values, bits), query @ a.candidate(bits).T)
    with pytest.raises(ValueError, match="scan projection"):
        a.spectrum(index, values)
    for m in [a, b]:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = isomer.objective(
                m,
                (index, *r.batch(ids, arm=m.scan_arm)),
                values,
                bits,
                torch.tensor([0, 0, 1]),
                torch.ones(3, dtype=torch.bool),
                torch.eye(8)[3:5],
                torch.tensor([0, 1]),
                torch.ones(2),
            )
        loss[0].backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        assert m.pair.weight.grad.abs().sum() > 0


def test_invalid_projections_fail_before_execution():
    x = sample()
    with pytest.raises(ValueError, match="reordered"):
        Rows(x, x.owners[::-1], "cpu", width=4)
    with pytest.raises(ValueError, match="capacity"):
        Rows(x, x.owners, "cpu", width=4).batch(torch.arange(3), 8)
    x.indices[0] = x.indices[1]
    with pytest.raises(ValueError, match="duplicate"):
        Rows(x, x.owners, "cpu", width=4)


@pytest.mark.parametrize("arm", scan_pair.ARMS)
def test_padding_treatment_has_no_effect_on_real_loss_or_gradients(arm):
    x = sample()
    r = Rows(x, x.owners, "cpu", width=4)
    m = scan_pair.ScanPair(arm, ion_width=4, rank=3, width=5, hidden=8, channels=(8,)).eval()
    ids = torch.tensor([0, 1, 0, 0])
    live = torch.tensor([True, True, False, False])
    index = torch.tensor([[0, 1, 5]]).expand(len(ids), -1)
    values = torch.tensor([[0.5, 0.5, 0.0]]).expand(len(ids), -1)

    def run(scan_ids):
        packed = (index, *r.batch(scan_ids, arm=arm))
        ls = isomer.objective(
            m,
            packed,
            values,
            torch.eye(8)[ids],
            torch.zeros_like(ids),
            live,
            torch.eye(8)[3:4],
            torch.tensor([0]),
            torch.ones(1),
        )
        return ls, torch.autograd.grad(ls[0], tuple(m.parameters()))

    torch.testing.assert_close(run(ids), run(ids.masked_fill(~live, 2)))
