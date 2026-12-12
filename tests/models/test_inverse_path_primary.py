import pytest
import torch
import torch.utils._triton  # Shared GPU conftest clears its cached availability.
from test_inverse_path_reader import fixture

from casmi.inverse import path_primary as primary
from casmi.inverse import path_reader


def _occupancy(device):
    # Even the padded slots with zero forward mass have a real derivative.
    k = torch.tensor([1, 0, 1, 2, 2, 0] + [0] * 913, dtype=torch.int32, device=device)
    x = torch.zeros(len(k), device=device)
    x[:6] = torch.tensor([2, 0, -1, 3, 1, -1], device=device)
    x.requires_grad_()
    y = primary.pool(k, x, 4)
    torch.testing.assert_close(y, torch.tensor([-1.0, 1.0, 4.0, 0.0], device=device))
    z = primary.read(y, k)
    z.backward((x.detach() != 0).float())
    torch.testing.assert_close(x.grad, torch.tensor([1.0, 2.0, 2.0], device=device)[k])
    empty = primary.pool(k[:0], x[:0], 4)
    assert not empty.any()
    with pytest.raises(ValueError, match="one address"):
        primary.pool(k, x[1:], 4)


@pytest.mark.gpu
def test_read_write_with_zero_slots_gpu():
    _occupancy("cuda")


def test_read_write_with_zero_slots():
    _occupancy("cpu")


@pytest.mark.parametrize("arm", path_reader.ARMS)
@pytest.mark.parametrize("remove", [None, "chain", "ring", "all"])
@pytest.mark.parametrize("flip", [False, True])
def test_model_with_vectorized_primary(arm, remove, flip):
    args = fixture()
    ref = path_reader.Reader(arm)
    alt = primary.Reader(arm)
    with torch.no_grad():
        for p in ref.parameters():
            p.uniform_(-0.13, 0.13)
    alt.load_state_dict(ref.state_dict())
    x = ref(*args, remove=remove, flip=flip)
    y = alt(*args, remove=remove, flip=flip)
    torch.testing.assert_close(y, x, rtol=0, atol=0)
    grad = torch.tensor([[0.5, -1.25]])
    x.backward(grad)
    y.backward(grad)
    for name, p in ref.named_parameters():
        torch.testing.assert_close(alt.get_parameter(name).grad, p.grad, rtol=0, atol=0, msg=name)
