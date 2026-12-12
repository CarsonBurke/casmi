import numpy as np

from scripts.discovery import prospective_observation_loss as audit


def test_reciprocal_is_not_a_same_token_collision():
    off = np.array([0, 2, 4, 6], np.int32)
    scans = np.array([0, 3], np.int32)
    mz = np.array([100.0, 180.0, 100.0001, 180.009, 100.0002, 202.0])
    p = np.array([330.0, 330.0, 352.0])
    ad = np.array([0, 0, 1])
    ions = np.array([[1, -1], [1, -23]], float)
    flags = np.zeros(6, np.uint8)
    flags[[0, 2]] = audit.tail.RETAINED
    pair = audit.relations(scans, off, p, mz, ad, ions, flags, np.zeros_like(flags))
    assert pair[0, 0, :3].tolist() == [1, 1, 1]
    assert pair[0, 1, 1] == 2
    assert pair[0, 2, 1] == 1 and pair[0, 2, 5] == 1


def test_witness_hidden_only_and_sorted():
    scan = np.array([0, 2], np.int32)
    off = np.array([0, 2, 4], np.int32)
    p = np.array([300.0, 300.0])
    mz = np.array([100.0, 200.0, 100.0, 200.0])
    flags = np.array([64, 64, 0, 64], np.uint8)
    partner = np.array([2, 3, 0, 1], np.int32)
    changed, chosen = audit.perturb(scan, off, p, mz, flags, partner)
    assert chosen.tolist() == [2]
    assert abs(changed[2] - 100) > 5e-4
    assert audit.fine(changed[2], 300.0) == audit.fine(100.0, 300.0)
    assert np.all((changed == mz) == [True, True, False, True])
