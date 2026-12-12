from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from scripts.discovery import fit_routes_bridge_graph as geometry
from scripts.discovery import fit_routes_bridge_match as projection
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as channel


def cycle(broken):
    atom = np.zeros((4, 9), np.int8)
    atom[:, 1:3] = 2
    bond = np.array([[0, 1], [1, 2], [2, 0], [2, 3]], np.uint8)
    features = np.array([[1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 0, 0]], np.int8)
    if broken:
        features[1, 2] = 0
    cols = dict(
        status=np.zeros(1, np.uint8),
        atom=atom,
        bond=bond,
        bond_feat=features,
        atom_off=np.array([0, 4]),
        bond_off=np.array([0, 4]),
    )
    for col in cols.values():
        col.flags.writeable = False
    return cols


def masks(n):
    return geometry.Masks(
        np.full(n, -1, np.int32),
        np.empty(0, np.int64),
        dict(frag_off=np.zeros(1, np.int64), frag_lo=np.empty(0, np.uint64), frag_hi=np.empty(0, np.uint64)),
    )


@pytest.mark.slow(reason="Physical K1 and K2 Numba kernels")
def test_bad_ring_flag_certificate_and_same_endpoint_repair():
    bad = cycle(True)
    _, first, sites, (off, ring, group, exposure), witness = geometry.native(bad, masks(1), slice(0, 1))
    assert bad["bond_feat"][1, 2] == 0
    np.testing.assert_array_equal(witness, [[0, 1, 1, 2, 1]])
    assert len(first.cuts) == 1
    assert exposure.tolist() == [[0, 6]]
    _, other, tokens, coord, valid = geometry.native(cycle(False), masks(1), slice(0, 1))
    assert not len(valid)
    for key in ("cuts", "cut_off", "mask", "whole"):
        np.testing.assert_array_equal(getattr(first, key), getattr(other, key))
    for got, want in zip((off, ring, group, exposure), coord, strict=True):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(tokens, sites)
    forged = dict(
        frag_off=np.array([0, 3]), frag_lo=np.array([15, 8, 7], np.uint64), frag_hi=np.zeros(3, np.uint64)
    )
    with pytest.raises(ValueError, match="unexplained"):
        geometry.inventory(cycle(False), np.zeros(1, np.int32), forged)


@pytest.mark.slow(reason="First-call incidence assembly and closure")
def test_prefix_and_graph_interleaving():
    cols = cycle(False)
    row, k, first, off, wide = geometry.bounds(
        np.array([-1, 0], np.int32), dict(**cols, frag_off=np.array([17, 87]))
    )
    assert row.tolist() == [-1, 0] and first[0] == 17 and off.tolist() == [0, 9] and k[0] == 3 and not wide[0]
    _, part, sites, _, _ = geometry.native(cols, masks(1), slice(0, 1))
    prior = np.array([0, -1, 0], np.int32)
    merged, new = geometry.interleave(part, sites, prior, part, sites)
    np.testing.assert_array_equal(merged.cut_off, [0, 1, 2, 3])
    np.testing.assert_array_equal(merged.cuts, np.repeat(part.cuts, 3, 0))
    np.testing.assert_array_equal(merged.mask, np.repeat(part.mask, 3, 0))
    np.testing.assert_array_equal(new, np.repeat(sites, 3, 0))


def physical():
    whole = np.zeros((3, 24), np.uint8)
    whole[1, 5:10] = (2, 128, 0, 2, 6)
    whole[2, 5:10] = (3, 128, 0, 3, 8)
    cuts = np.zeros((2, 24), np.uint8)
    cuts[:, :10] = 1, 0, 1, 0, 1, 1, 128, 0, 1, 3
    v = np.zeros((4, 96, 16), np.float32)
    p = chem.formula_mass({"C": 2, "H": 6}) + chem.PROTON
    m = chem.formula_mass({"C": 1, "H": 3}) + chem.PROTON
    for row, prec in enumerate((p, p, p + 1.003355, p + 21.981943)):
        v[row, 0, :8] = m, prec - m, prec, 0.12, 0.3, 0, 6, 1
    idx = np.array([[0, 0, 0], [1, 2, 0], [2, 1, 0], [1, 2, 0]], np.int32)
    return bridge.Inputs(
        np.array([-1, 14, 20], np.int32),
        None,
        v,
        whole,
        np.array([0, 0, 1, 2], np.int32),
        cuts,
        None,
        idx,
        None,
        None,
    )


@pytest.mark.slow(reason="First-call raw carrier solver and CSR transport")
def test_only_unchanged_owner_structure_and_assignment_are_reusable():
    raw = physical()
    old_index = raw.index.copy()
    old_index[:, 1] = 0
    hit_off, hits = bridge.incidence(old_index, raw.values, raw)
    old = replace(raw, index=old_index, hit_off=hit_off, hits=hits)
    new = projection.assign(raw, old, np.arange(3, dtype=np.int32), 1, 4)
    expected = channel.condition(replace(raw, index=raw.index[1:], values=raw.values[1:]))
    np.testing.assert_array_equal(new["owner"], expected.owner + 1)
    for key in ("index", "values", "channel", "heavy", "hit_off", "hits", "isotope"):
        np.testing.assert_array_equal(new[key], getattr(expected, key))
    pos = new["position"]
    assert new["reuse"][pos == 3][0] == 3
    assert new["reuse"][pos == 4][0] == -1
    assert new["reuse"][pos == 7][0] == -1
    assert new["reuse"][pos == 9][0] == -1
    bad = SimpleNamespace(values=raw.values.copy())
    bad.values[1, 0, 0] += 1
    with pytest.raises(ValueError, match="source peaks"):
        projection.assign(raw, bad, np.arange(3, dtype=np.int32), 1, 4)


@pytest.mark.slow(
    reason="Signed projection, issuance and model-stage preflight with immutable synthetic data"
)
def test_issued_k1_and_aux_roundtrip(tmp_path, monkeypatch):
    import hashlib
    import json

    import scripts.discovery as discovery
    from scripts.discovery import fit_routes_bridge as release
    from scripts.discovery import fit_routes_bridge_issue as issue
    from scripts.discovery import refit_model_data as data

    raw = physical()
    off, hits = bridge.incidence(raw.index, raw.values, raw)
    owners = np.arange(len(raw.index), dtype=np.uint32)
    base = replace(
        raw,
        sites=np.zeros((3, 48, 8), np.uint8),
        mask=np.array([[2, 0], [2, 0]], np.uint64),
        hit_off=off,
        hits=hits,
        owners=owners,
    )
    base.sites[1:, 0, 0] = 4
    code = "f" * 64
    sid = np.array([-1, 14, 21], np.int32)
    menu = SimpleNamespace(
        sid=sid[raw.index],
        sha256=code,
        valid=raw.index > 0,
        native=np.zeros_like(raw.index, dtype=np.float32),
        scores=np.zeros_like(raw.index, dtype=np.float64),
        groups=np.zeros_like(raw.index),
        role="fit",
        owners=owners,
    )
    monkeypatch.setattr(discovery, "fit_routes_menu", SimpleNamespace(load=lambda pin: menu), raising=False)
    monkeypatch.setattr(release, "N", len(raw.index))
    monkeypatch.setattr(release, "K", raw.index.shape[1])
    monkeypatch.setattr(release, "ISSUE", tmp_path)
    monkeypatch.setattr(issue, "binding", lambda pin: dict(menu=pin, ions=release.rel_ions.FIT))
    monkeypatch.setattr(
        release.rel_ions,
        "load_fit",
        lambda: SimpleNamespace(owners=owners, values=raw.values, sha256=release.rel_ions.FIT),
    )

    def pieces(ids, cache):
        np.testing.assert_array_equal(ids, [21])
        inv = issue._range(base, 2, 3)
        fake = (
            np.array([0, 1], np.int32),
            np.zeros((1, 24), np.uint8),
            np.zeros(1, np.uint8),
            np.zeros((1, 2), np.int32),
        )
        yield slice(0, 1), inv, base.sites[2:], fake, np.empty((0, 5), np.int32)

    monkeypatch.setattr(geometry, "portions", pieces)
    existing = geometry.addresses(base.sid, sid)
    stats = {}
    sid.tofile(tmp_path / "sid")
    raw.index.tofile(tmp_path / "physical")
    size = issue.draw(tmp_path, base, sid, existing, None, stats)
    table = issue.raw_table(tmp_path, size, base, sid, raw.index, menu)
    extra, values = issue.project(tmp_path, table, base, existing, stats)
    size.update(extra)
    files = issue.finalize(tmp_path, size, stats)
    path = tmp_path / "receipt.json"
    path.write_text(
        json.dumps(
            dict(
                binding=issue.binding(code),
                files=files,
                size=size,
                sid=files["sid"],
                index=files["index"],
                values=values,
            )
        )
    )
    path.chmod(0o444)
    pin = data.digest(path)
    stage = {}
    seen = {}

    class Buffer:
        def __init__(self):
            self.data = bytearray()

        def write(self, start, block):
            assert start == len(self.data)
            self.data.extend(block.tobytes())

    restored = release.load(
        pin,
        stage=lambda col: Buffer() if col.key == ("bridge", "cuts") else None,
        workers=1,
        staged=stage,
        menu_out=seen,
    )
    assert seen["menu"] is menu
    assert hashlib.sha256(stage["bridge", "cuts"].data).hexdigest() == files["cuts"]
    expected = channel.condition(raw)
    for key in ("index", "owner", "position", "hits", "values", "isotope", "hit_off"):
        np.testing.assert_array_equal(getattr(restored, key), getattr(expected, key))
    np.testing.assert_array_equal(release.novel(pin, restored).sid, [21])
    assert release.reused(pin, restored)[restored.position == 3][0] == 3
    with pytest.raises(ValueError, match="receipt"):
        release.load("c" * 64)
    changed = tmp_path / "cuts"
    changed.chmod(0o644)
    changed.write_bytes(bytes(changed.stat().st_size))
    changed.chmod(0o444)
    with pytest.raises(ValueError, match="changed physical payload"):
        release.load(pin)
