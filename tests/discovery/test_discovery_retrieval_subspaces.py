import torch

from scripts.discovery.retrieval_subspaces import Coordinates


def test_shared_projection_preserves_shared_bits_and_resamples():
    layer = Coordinates(True)
    x = torch.ones(4, 1024)
    layer.sample(x, x.shape[1])
    first = layer(x)
    assert torch.equal(first[:2], layer(x[:2]))
    assert torch.equal(first[0], first[-1])
    assert 0 < first.count_nonzero() < x.numel()
    layer.sample(x, x.shape[1])
    assert not torch.equal(first, layer(x))
    assert torch.equal(layer.eval()(x), x)


def test_independent_views_preserve_targets():
    layer = Coordinates(False)
    x = torch.ones(3, 1024)
    layer.sample(x, x.shape[1])
    result = layer(x)
    assert not torch.equal(result[0], result[1])
    assert torch.all(x == 1)
    assert torch.equal(layer.eval()(x), x)
