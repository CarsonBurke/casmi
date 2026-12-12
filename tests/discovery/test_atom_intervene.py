import numpy as np
import torch

from scripts.discovery.atom_intervene import WIDTH, Mapped, bank, examples


def test_disappearing_truth_preserves_scan_reaches_generated_identity():
    n = 3
    labels = np.zeros((n, 32), bool)
    labels[:, 0] = True
    labels[0, 20] = True
    keys = np.tile(np.arange(1, 33), (n, 1))
    keys[0, 20] = keys[0, 0]
    keys[:, 18] = 0
    ids = np.arange(n)
    native = keys.astype(np.float32)
    x = bank.Bank(
        ids, keys, native, keys, keys[:, :16], labels, np.zeros(n, int), ids, ids, ids, ids, ids, ids
    )
    role, owner, target, position, price = examples(x)
    assert owner[role == 1].tolist() == [0]
    assert target[role == 1].tolist() == [15]
    assert position[role == 1, 15].tolist() == [132]
    assert position[0, 19] == -1 and position[0, 17] == -1
    assert position.shape[1] == WIDTH
    assert (price[position < 0] == 0).all()
    assert (price.max(1) == 0).all()
    mapped = Mapped(torch.tensor([33, 44, 55]), torch.from_numpy(owner))
    assert mapped[torch.from_numpy(role == 1)].tolist() == [33]
