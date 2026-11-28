import torch

from casmi.specworld.graph_autoencoder import GraphAutoencoder


def _cycle_fixture():
    elements = torch.tensor([[6, 6, 6, 6, 6, 6]])
    formulas = torch.tensor([[6, 12] + [0] * 14])
    charges = torch.full_like(elements, 2)
    hydrogens = torch.full_like(elements, 2)
    bonds = torch.zeros(1, 6, 6, dtype=torch.long)
    left = torch.arange(6)
    right = (left + 1) % 6
    bonds[:, left, right] = bonds[:, right, left] = 1
    return elements, formulas, charges, hydrogens, bonds


def test_graph_bottleneck_trains_all_the_way_through_the_joint_readout():
    model = GraphAutoencoder(width=32, encoder_layers=2, decoder_layers=2, latent_dim=8)
    elements, formulas, charges, hydrogens, bonds = _cycle_fixture()
    latent = model.encode(elements, formulas, charges, hydrogens, bonds)
    charge, hydrogen, edges = model.decode(latent, elements, formulas)
    assert latent.shape == (1, 6, 8)
    assert charge.shape == hydrogen.shape == (1, 6, 5)
    assert edges.shape == (1, 6, 6, 5)
    torch.testing.assert_close(edges, edges.transpose(1, 2))
    loss = model(elements, formulas, charges, hydrogens, bonds)
    assert loss.isfinite()
    loss.backward()
    for parameter in (model.encoder[0].bias.weight, model.compress[1].weight, model.bond_out.weight):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0


def test_padding_leaves_the_encoded_graph_and_loss_unchanged():
    model = GraphAutoencoder(width=32, encoder_layers=1, decoder_layers=1, latent_dim=8).eval()
    elements, formulas, charges, hydrogens, bonds = _cycle_fixture()
    pad = torch.nn.functional.pad
    padded = (pad(elements, (0, 2)), formulas, pad(charges, (0, 2)), pad(hydrogens, (0, 2)),
              pad(bonds, (0, 2, 0, 2)))
    actual = model.encode(*padded)
    torch.testing.assert_close(actual[:, :6], model.encode(elements, formulas, charges, hydrogens, bonds))
    assert torch.count_nonzero(actual[:, 6:]) == 0
    torch.testing.assert_close(model(*padded), model(elements, formulas, charges, hydrogens, bonds))
