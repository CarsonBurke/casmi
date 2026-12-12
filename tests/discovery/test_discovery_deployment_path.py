"""Deployment-only geometry, offset and incidence correspondence."""

from dataclasses import fields

import numpy as np
import pytest

from casmi import fragments
from scripts.discovery import deployment_drawings as geometry


def structure(extra=0):
    # Three ring bonds and two exterior bridges, with optional extra chain.
    n = 5 + extra
    atom = np.zeros((n, 9), np.int8)
    atom[:, 2] = 1
    bonds = np.array([(0, 1), (1, 2), (2, 0), *((i - 1, i) for i in range(3, n))], np.uint8)
    feat = np.zeros((len(bonds), 3), np.int8)
    feat[:, 0] = 1
    feat[:3, 2] = 1
    columns = dict(
        status=np.array([0], np.uint8),
        atom_off=np.array([0, n], np.int64),
        atom=atom,
        bond_off=np.array([0, len(bonds)], np.int64),
        bond=bonds,
        bond_feat=feat,
    )
    for v in columns.values():
        v.flags.writeable = False
    low, high, _, _, over = fragments.enumerate_fragments(n, bonds[:, 0], bonds[:, 1], 2, 32768)
    assert not over
    return columns, dict(frag_lo=low, frag_hi=high, frag_off=np.array([0, len(low)]))


def test_shared_native_versus_cached_masks_and_ragged_assembly():
    cols, cache = structure()
    direct = geometry.project(cols, np.array([-1], np.int32), None)
    assert geometry._limits(np.array([0]), cols["bond_off"], cols["bond_feat"])[0] == len(cache["frag_lo"])
    old = geometry.project(cols, np.array([0], np.int32), cache)
    np.testing.assert_array_equal(old.sites, direct.sites)
    for a, b in [(direct.first, old.first), (direct.second, old.second)]:
        for field in fields(a):
            np.testing.assert_array_equal(getattr(a, field.name), getattr(b, field.name))
    cols, _ = structure(2)
    cold = geometry.project(cols, np.array([-1], np.int32), None)
    both = geometry.merge(old, np.array([0, -1]), cold)
    np.testing.assert_array_equal(both.first.cut_off, [0, 2, 6])
    np.testing.assert_array_equal(both.second.ring_off, [0, 3, 6])
    np.testing.assert_array_equal(both.first.mask[2:], cold.first.mask)
    np.testing.assert_array_equal(both.second.ring[3:], cold.second.ring)
    np.testing.assert_array_equal(both.second.exposure[1], cold.second.exposure[0])
    new = geometry.merge(both, np.array([-1, 1, 0]), both, start=1)
    np.testing.assert_array_equal(new.first.cut_off, [0, 4, 8, 10])
    with pytest.raises(ValueError):
        geometry.merge(old, np.array([0, -1]))
    with pytest.raises(ValueError):
        geometry.merge(old, np.array([1]))


def path_inputs():
    from scripts.discovery import deployment_coordinates as physical
    from scripts.discovery import deployment_path as path

    # Impose a legal pad row and 2 native IDs with repeated offer incidence
    # and different owner-specific hit cardinalities.
    sid = np.array([-1, 3, 4], np.int32)
    owners = np.array([1401, 1427, 1982, 2266], np.uint32)
    index = np.array([[2, 1], [1, 0], [0, 0], [2, 0]], np.int32)
    native = np.array([[2, 1], [3, 0], [0, 0], [1, 0]], np.float32)
    menu = path.menus.Menu(owners, sid[index], native, "order")
    vals = np.zeros((4, 96, 16), np.float32)
    vals[:, 0, 0] = 50
    vals[:, 0, 2] = 100
    vals[:, 0, 6] = [0, 1, 2, 1]
    vals[:, 0, 7] = physical.observed_bridge.carriers()[vals[:, 0, 6].astype(int), 16]
    ions = path.rel_ions_encode.Ions(owners, vals, vals[:, :, 0] > 0, "ions")
    sites = np.zeros((3, 48, 8), np.uint8)
    sites[1:, :3, 0] = 1
    one = np.zeros((5, 8), np.uint8)
    one[:, 3] = [0, 1, 2, 8, 3]
    two = np.zeros((3, 8), np.uint8)
    two[:, 1] = [16, 17, 2]
    a = path.ion_bridge.Inputs(
        index,
        vals,
        sid,
        np.zeros((3, 24), np.uint8),
        np.array([0, 0, 1, 3], np.int32),
        np.zeros((3, 24), np.uint8),
        np.arange(6, dtype=np.uint64).reshape(-1, 2),
        np.array([0, 1, 3, 4, 4, 4, 4, 5, 5], np.int32),
        one,
        path.source.ROLE,
        menu.sha256,
        "a",
    )
    b = path.ion_two_cut.Inputs(
        np.array([0, 0, 0, 3], np.int32),
        np.zeros((3, 24), np.uint8),
        np.arange(3, dtype=np.uint8),
        np.zeros((3, 2), np.int32),
        np.array([0, 2, 2, 2, 2, 2, 2, 3, 3], np.int32),
        two,
        path.source.ROLE,
        menu.sha256,
        "a",
        "b",
    )
    z = np.where(menu.valid, native, -np.inf)
    e = path.cleavage_base.Energies(
        menu.sha256, "price", z, z * 2, np.zeros(4, np.float32), np.zeros(4, np.float32)
    )
    return path.Inputs(menu, ions, sites, a, b, e, "price")


def test_training_footprint_and_sharding_preserve_physical_events_and_outside_only_owners():
    from scripts.discovery import deployment_coordinates as physical

    inputs = path_inputs()
    assert inputs.footprint() == inputs.footprint([0, 1, 2, 3])
    shard = inputs.subset([2, 3])
    assert shard.footprint() == inputs.footprint([2, 3]) < inputs.footprint()
    np.testing.assert_array_equal(shard.owners, [1982, 2266])
    np.testing.assert_array_equal(shard.bridge.sid, [-1, 4])
    np.testing.assert_array_equal(shard.bridge.index, [[0, 0], [1, 0]])
    np.testing.assert_array_equal(shard.bridge.mask, inputs.bridge.mask[1:])
    np.testing.assert_array_equal(shard.bridge.hit_off, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(shard.two.ring_off, [0, 0, 3])
    np.testing.assert_array_equal(shard.two.hits, inputs.two.hits[2:])
    np.testing.assert_array_equal(shard.offsets.joint, [[-np.inf, -np.inf], [2, -np.inf]])
    assert inputs.subset([1, 2]).two.hits.shape == (0, 8)
    with pytest.raises(ValueError):
        inputs.subset([2, 2])
    with pytest.raises(ValueError):
        inputs.subset([2266])
    stats = physical.provenance(inputs.bridge.index, inputs.ions.values, inputs.bridge, inputs.two)
    assert stats["first"][0] == [3, 0] and stats["first"][1] == [1, 1]
    assert stats["second"][0] == [0, 2] and stats["second"][1] == [1, 0]
    inputs.two.hits[0, 0] = 4
    with pytest.raises(ValueError):
        physical.provenance(inputs.bridge.index, inputs.ions.values, inputs.bridge, inputs.two)


def test_masked_empty_offer_gradient_is_finite_and_exact_zero():
    import torch

    from scripts.discovery import cleavage_fit
    from scripts.discovery import deployment_path as path

    live = torch.from_numpy(path_inputs().offsets.transfer)
    changes = torch.zeros_like(live, requires_grad=True)
    target = torch.tensor([1, 0, 2, 2])
    values = path.training_prior(live) + changes
    loss = cleavage_fit.objective(values, target, torch.ones(4, dtype=torch.bool))
    assert loss[2].item() == 2
    loss[0].backward()
    assert torch.isfinite(changes.grad).all()
    assert changes.grad[2:].count_nonzero() == 0 and changes.grad[0].count_nonzero() == 2
    assert torch.isneginf(live[2]).all()


def test_transfer_energy_matches_deployed_correction_and_has_no_hidden_public_offset():
    from types import SimpleNamespace

    import torch

    from scripts.discovery import deployment_offsets as energy

    x = path_inputs()
    vocab = energy.residual_kernel.VOCAB
    graph = torch.arange(vocab, dtype=torch.float32)[:, None].expand(vocab, 5) * 0.0001
    bank = energy.model.Memory(graph, torch.zeros(2, 3 * vocab))
    params = {}
    for arm in energy.ARMS:
        d = len(energy.model.feature_names(arm, range(12)))
        params[arm] = dict(
            coeff=torch.arange(1, d + 1, dtype=torch.float32) / d,
            outside=torch.arange(11, dtype=torch.float32) / 30,
        )
    models = (bank, torch.tensor([1, 2]), params)
    attrs = np.arange(3 * 7, dtype=np.uint8).reshape(3, 7)
    table = SimpleNamespace(
        ions=torch.from_numpy(x.ions.values),
        index=torch.from_numpy(x.bridge.index),
        codes=energy.model.unique_codes(energy.relational.rooted(torch.from_numpy(x.sites))),
        scores=torch.from_numpy(x.menu.scores),
        public=torch.from_numpy(energy.transfer_prior_lookup.decode(attrs)),
    )
    owners = torch.tensor([0, 1, 3])
    z, miss = energy.decide(models, table, owners, batch=2)
    energy.validate(z, miss, x.menu.valid)
    assert np.isneginf(z[:, 2]).all() and not miss[:, 2].any()
    assert (
        energy.audit(models, x.menu, x.ions, dict(sites=x.sites, public=attrs), x.bridge.sid, z)["slots"] == 4
    )
    table.public.zero_()
    shifted, other = energy.decide(models, table, owners, batch=2)
    np.testing.assert_array_equal(z[0], shifted[0])
    np.testing.assert_array_equal(miss[0], other[0])
    assert not np.array_equal(z[1], shifted[1])
    shifted[:, 2, 0] = 4
    with pytest.raises(ValueError):
        energy.validate(shifted, other, x.menu.valid)


def test_sealed_coordinate_roundtrip_shared_and_novel_and_refuse_changed_incidence(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from scripts.discovery import deployment_coordinates as physical
    from scripts.discovery import deployment_menu as menus
    from scripts.discovery import rel_ions_encode

    stub = SimpleNamespace(root=tmp_path, generation=lambda: "example")
    monkeypatch.setattr(physical, "mol_cache", lambda: stub)
    monkeypatch.setattr(physical, "ROOT", tmp_path / "coordinates")
    monkeypatch.setattr(physical.source, "ROOT", tmp_path)
    monkeypatch.setattr(physical.ion_bridge_match, "carriers", physical.observed_bridge.carriers)
    monkeypatch.setattr(
        physical.observed_bundle, "read_public", lambda root, ids, pin: np.ones((len(ids), 7), np.uint8)
    )
    owners = np.array([100, 101, 103], np.uint32)
    choices = np.array([[3, 2], [2, -1], [-1, -1]], np.int32)
    menu = menus.Menu(owners, choices, np.array([[3, 1], [1, 0], [0, 0]], np.float32), "ordered")
    peaks = np.zeros((3, 96, 16), np.float32)
    h = physical.ion_bridge_match.H
    pmz = 5 * (12 + h) + h - physical.ion_bridge_match.ELECTRON
    product = 12 + 2 * h - physical.ion_bridge_match.ELECTRON
    peaks[:, 0, :3] = [product, pmz - product, pmz]
    peaks[:, 0, 6:8] = [physical.observed_bridge.ADDUCTS.index("[M+H]+"), 1]
    peaks[:, 0, 9] = 1
    ions = rel_ions_encode.Ions(owners, peaks, peaks[:, :, 0] > 0, "ions")
    monkeypatch.setattr(menus, "load", lambda pin: (menu, ions))
    cols, _ = structure()
    geom = geometry.project(cols, np.array([-1], np.int32), None)
    old = geometry.merge(geom, np.array([0, 0]))
    old.first.cut_off[:] = [0, 0, 2]
    old.second.ring_off[:] = [0, 0, 3]
    old.first.whole[0] = old.sites[0] = old.second.exposure[0] = 0
    monkeypatch.setattr(geometry, "fit_geometry", lambda: (np.array([-1, 2], np.int32), old))
    monkeypatch.setattr(
        geometry, "prefix", lambda stage, rows, stats: (np.full(len(rows), -1, np.int32), None)
    )

    def synthetic(root, sid, pin):
        assert sid.tolist() == [3]
        yield slice(0, 1), cols

    monkeypatch.setattr(geometry.observed_sites, "ordered", synthetic)
    physical.publish("ordered", SimpleNamespace(report=lambda: {}))
    receipt = physical.ROOT / "receipt.json"
    info = json.loads(receipt.read_text())
    assert info["stats"]["graph"]["fit"] == info["stats"]["graph"]["novel"] == 1
    assert info["carriers"]["covered"] == 3 and info["carriers"]["owner_covered"] == 2
    pin = physical.data.digest(receipt)
    output = physical.load(pin)
    np.testing.assert_array_equal(output.bridge.sid[output.bridge.index], menu.sid)
    assert not output.sites.flags.writeable
    payload = physical.ROOT / "hits"
    payload.chmod(0o644)
    payload.write_bytes(bytes(payload.stat().st_size))
    payload.chmod(0o444)
    with pytest.raises(ValueError, match="changed graph coordinate"):
        physical.load(pin)
