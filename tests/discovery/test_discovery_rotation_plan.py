from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rotation_plan as plan


def bank_fixture():
    population = np.array([0, 1, 26, 32, 33, 63, 64, 65, 93, 768, 822])
    rng = np.random.default_rng(3)
    native = population + 3
    starts = 2000 * rng.permutation(len(native))
    offsets = np.r_[0, native.cumsum()]
    first = []
    holes = []
    eligible = []
    for n, size, lo, start in zip(population, native, offsets[:-1], starts, strict=True):
        bad = np.array([0, 1, size - 1])
        rest = np.delete(np.arange(size), bad) + start
        holes.append(bad + lo)
        eligible.append(set(rest.tolist()))
        first.append(np.sort(rng.choice(rest, min(n, 32), replace=False)))
    bank = SimpleNamespace(
        population=population,
        native=native,
        rep_start=starts,
        off=np.r_[0, np.minimum(32, population).cumsum()],
        formula=np.arange(len(native) * 16, dtype=np.int16).reshape(-1, 16),
        address=np.concatenate(first),
    )
    return bank, np.concatenate(holes), eligible


def test_rotation_exhausts_before_repetition_and_protects_keys():
    bank, holes, pools = bank_fixture()
    order, rows = plan.sample(bank, holes)
    again, again_rows = plan.sample(bank, holes)
    np.testing.assert_array_equal(order, again)
    np.testing.assert_array_equal(rows, again_rows)
    off, _, base = plan.check_order(bank, order)
    for j, eligible in enumerate(pools):
        first = bank.address[bank.off[j] : bank.off[j + 1]]
        k = len(first)
        local = order[off[j] : off[j + 1]]
        start = base[j] - len(bank.address)
        pool = np.r_[first, rows[start : start + len(local) - k]]
        assert len(pool) == min(768, len(eligible)) == len(set(pool))
        assert set(pool) <= eligible
        if not k:
            continue
        logical = pool[local[np.arange(24 * k) % len(local)]]
        np.testing.assert_array_equal(np.sort(logical[:k]), first)
        assert all(len(set(chunk)) == k for chunk in logical.reshape(24, k))
        for e in range(1, 25):
            assert len(set(logical[: e * k])) == min(e * k, len(eligible))


def test_disjoint_proof_rejects_corrupted_witness_and_selector():
    bank, holes, _ = bank_fixture()
    order, _ = plan.sample(bank, holes)
    order[-1] = order[-2]
    with pytest.raises(ValueError, match="permutation"):
        plan.check_order(bank, order)
    bank.address[-1] = bank.rep_start[-1]
    with pytest.raises(ValueError, match="exclusions"):
        plan.sample(bank, holes)
    with pytest.raises(ValueError, match="forbidden"):
        plan.sample(bank, holes[:-1])


def test_rotated_map_reuses_first_draw_and_stays_inside_the_formula():
    from scripts.discovery.rotation_support import address_maps

    bank, holes, pools = bank_fixture()
    order, rows = plan.sample(bank, holes)
    mapped, tail = address_maps(bank, order)
    physical = np.r_[bank.address, rows, -1]
    assert np.all(mapped[:, -1] == len(physical) - 1)
    np.testing.assert_array_equal(mapped[0, :-1], np.arange(len(bank.address)))
    groups = np.r_[np.repeat(np.arange(len(pools)), np.diff(bank.off)), tail, -1]
    assert (groups[mapped] == groups[mapped[:1]]).all()
    for g, eligible in enumerate(pools):
        active = physical[mapped[:, bank.off[g] : bank.off[g + 1]]]
        assert set(active.ravel()) <= eligible
        k = active.shape[1]
        assert all(len(set(window)) == k for window in active)
        assert all(len(set(active[:e].ravel())) == min(len(eligible), e * k) for e in range(1, 25))
        if len(eligible) <= 32:
            assert (active == active[:1]).all()


def test_changed_payload_rejected(tmp_path):
    import hashlib
    import os

    from scripts.discovery.rotation_support import _payload

    path = tmp_path / "extra.u8"
    path.write_bytes(bytes(range(128)) * 9)
    path.chmod(0o400)
    st = path.stat()
    proof = dict(
        dev=st.st_dev,
        ino=st.st_ino,
        bytes=st.st_size,
        ctime=st.st_ctime_ns,
        mtime=st.st_mtime_ns,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    assert _payload(path, proof, 1, verify=True).shape == (1, 1152)
    with pytest.raises(ValueError, match="SHA"):
        _payload(path, proof | {"sha256": "1" * 64}, 1, verify=True)
    replaced = tmp_path / "replacement"
    replaced.write_bytes(path.read_bytes())
    replaced.chmod(0o400)
    os.replace(replaced, path)
    with pytest.raises(ValueError, match="changed"):
        _payload(path, proof, 1, verify=False)


def test_device_schedule_mapping_and_uint64_stride(monkeypatch):
    import torch

    from scripts.discovery import rotation_inputs

    address = torch.tensor([[[3, 0, 4], [1, 4, 2]], [[0, 1, 4], [3, 4, 2]]], dtype=torch.int32)
    maps = torch.tensor(
        [[0, 1, 2, 3, 9808756], [7000001, 7000002, 7000003, 7000004, 9808756]], dtype=torch.int32
    )
    slots = rotation_inputs.remap(address, maps)
    assert slots.tolist() == [
        [[3, 0, 9808756], [1, 9808756, 2]],
        [[7000001, 7000002, 9808756], [7000004, 9808756, 7000003]],
    ]

    def project(bits, ad):
        assert ad.dtype == torch.int64
        return ad * 1152

    monkeypatch.setattr(rotation_inputs.isomer_fit, "project", project)
    instance = SimpleNamespace(
        bits=None, family=torch.zeros(1).expand(9808757), importance=torch.zeros(1).expand(9808757)
    )
    result = rotation_inputs.Training.gather(instance, slots[1, 0])[0]
    assert result.tolist() == [7000001 * 1152, 7000002 * 1152, 9808756 * 1152]
