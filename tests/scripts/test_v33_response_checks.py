"""Adversarial checks on the development assignment audit."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.v33 import response_checks as rc
from scripts.v33 import response_checks_replay as replay
from scripts.v33.response_checks_run import aligned


def pairs():
    return pl.DataFrame(
        {
            "s": [9, 1],
            "t": [10, 2],
            "owner_x": [12, 3],
            "owner_y": [13, 4],
            "row_x": [7, 0],
            "row_y": [8, 1],
            "formula": ["A", "B"],
            "component": ["1", "2"],
            "fold": [1, 0],
            "lib": ["x", "x"],
            "domain": ["m", "m"],
        }
    )


def test_key_alignment_and_alias_collision():
    owners = rc.endpoints(pairs())
    assert owners["mol_id"].to_list() == [12, 13, 3, 4]
    assert owners["scan_id"].to_list() == [9, 10, 1, 2]
    swapped = owners.select("mol_id", "scan_id").with_columns(pl.col("scan_id").reverse())
    with pytest.raises(ValueError, match="scan_id"):
        aligned(owners, swapped, "mol_id")
    names = owners.with_columns(
        pl.Series("key", [c * 14 for c in "ABCD"]),
        pl.Series("train_ik14s", [["A" * 14], [], ["E" * 14], ["A" * 14]]),
    )
    assert rc.shared_aliases(names) == 2


@pytest.mark.parametrize("name", ["s", "t", "row_x", "owner_y", "formula", "component"])
def test_role_conflicts_fail(name):
    bad = pairs().with_columns(pl.col(name).first().alias(name))
    with pytest.raises(ValueError):
        rc.endpoints(bad)


def test_conditions_do_not_collapse_prescribed_collision_energy_vectors():
    rows = pl.DataFrame({"scan_id": [0, 1]})
    sp = SimpleNamespace(
        ce=np.array([[10.0, 20.0, 0.0], [10.0, 20.0, np.nan]]),
        kept=np.ones(2, bool),
        **{k: np.ones(2, int) for k in ("charge", "domain_id", "adduct_id", "lib_id")},
    )
    assert not rc.verify_acquisition(rows, sp).item()
    sp.ce[1] = [11.0, 19.0, 0.0]
    with pytest.raises(ValueError, match="energy"):
        rc.verify_acquisition(rows, sp)


def test_pair_transfer_requires_one_coherent_reference_and_checks_both_assignments():
    # Both test endpoints (1, 2) occur in training, but never opposite one another.
    fp = np.zeros((6, 32), np.uint64)
    fp[:, 0] = [1, 2, 1, 4, 8, 2]
    held = np.array([True, False, False])
    assert rc.transfer(fp, held, np.zeros(3)).tolist() == [[1, 1, 0]]
    fp[-2:, 0] = [2, 1]
    assert rc.transfer(fp, held, np.zeros(3)).tolist() == [[1, 1, 1]]
    with pytest.raises(ValueError, match="T changed"):
        rc.transfer(fp, held, np.ones(3))
    assert not rc.seen_in_fit(np.array([0, 3, 0, 0, 0, 4]), held).item()


def test_fingerprint_kernel_matches_full_set_reference():
    rng = np.random.default_rng(4872)
    fp = rng.integers(0, 2**64 - 1, (12, 32), dtype=np.uint64)
    sets = [set(np.flatnonzero(np.unpackbits(bits.view(np.uint8)))) for bits in fp]

    def sim(a, b):
        return len(sets[a] & sets[b]) / len(sets[a] | sets[b])

    within = np.array([sim(i, i + 1) for i in range(0, len(fp), 2)])
    held = np.array([0, 1, 0, 0, 1, 0], bool)
    actual = rc.transfer(fp, held, within)
    for i, values in zip(2 * np.flatnonzero(held), actual, strict=True):
        training = [q for j in 2 * np.flatnonzero(~held) for q in [j, j + 1]]
        expected = [max(sim(s, j) for j in training) for s in [i, i + 1]]
        expected.append(max(min(sim(i, j), sim(i + 1, j ^ 1)) for j in training))
        assert values.tolist() == expected


def test_raw_entropy_copy_distinguishes_other_polarity_and_partner():
    x = np.arange(50.0, 75.0, 5.0)
    mz = np.concatenate((x, x + 1, x, x + 2))
    pmz = np.full(4, 150.0)
    neg = np.zeros(4, bool)

    def read():
        return rc.copies(pmz, neg, mz, np.ones(len(mz)), np.arange(5) * len(x), np.array([True, False]))

    fit, partner = read()
    assert fit.item() and not partner.item()
    neg[2:] = True
    mz[len(x) : 2 * len(x)] = x
    fit, partner = read()
    assert partner.item() and not fit.item()


def test_one_sided_pack_cannot_see_companion_measurements():
    sp = SimpleNamespace(
        off=np.array([0, 2, 5, 6]),
        mz=np.arange(6.0),
        w=np.ones(6),
        ce=np.arange(6.0).reshape(3, 2),
        **{k: np.array([9, 99, 19]) for k in ("charge", "precursor_mz", "carrier_h", "carrier_mass")},
    )
    result = replay.packed(sp, np.array([2, 0]), np.array([1, 0]))
    assert result.mz.tolist() == [5.0, 0.0, 1.0]
    assert result.charge.tolist() == [0, 19, 9, 0]
    assert result.off.tolist() == [0, 0, 1, 3, 3]
    sp.mz[5] = 99.0
    assert result.mz[0] == 5.0


def test_reconstruction_detects_wrong_side_nonempty_companion_and_one_bit_drift():
    issue = {"x": np.arange(6.0).reshape(3, 2, 1), "q": np.arange(3.0), "off": np.array([0, 1, 3])}
    restored = issue["x"][1:, ::-1]
    params = (issue, [1], [1], [True])
    assert replay.match(*params, restored, issue["q"][1:], np.array([0, 0, 2])) == 2
    with pytest.raises(ValueError, match="companion"):
        replay.match(*params, restored, issue["q"][1:], np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="evidence"):
        replay.match(*params, issue["x"][1:], issue["q"][1:], np.array([0, 0, 2]))
    changed = np.nextafter(issue["q"][1:], np.inf)
    with pytest.raises(ValueError, match="context"):
        replay.match(*params, restored, changed, np.array([0, 0, 2]))


def test_external_training_target_alone_can_identify_nonempty_exclusive_rows():
    y = np.array([0, 2, 1, 2, 2, 1])
    positions = np.array([0, 2, 3, 5, 6])
    result = replay.target_access(y, positions, np.array([False, True]))
    assert result == {"revealed": 1, "both": 0, "scans": 2, "accuracy_with_ties": 0.75}
