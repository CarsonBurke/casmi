from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from casmi.physics import precursor_iso_ppm as isotope
from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery import trajectory_ladder as op
from scripts.discovery import trajectory_ladder_raw as raw


def test_split_native_tiles_and_holes():
    routes = np.array([[0, 0, 6, 0, 4], [1, 1, 4, 4, 1]], np.int64)
    sid = np.array([1, 2, 3, 4, 8, 10], np.int32)
    exclude = np.array([1, 2], np.int32)
    assert raw.addresses(routes, sid, exclude, 4).tolist() == [
        [0, 0, 0, 1, 0],
        [1, 0, 3, 1, 1],
        [2, 0, 4, 2, 2],
        [1, 1, 3, 1, 4],
    ]


@pytest.mark.slow(reason="Cold Numba signature and ragged event projection kernels")
@pytest.mark.parametrize("retained", [0, 1, 2])
def test_local_isotope_order_and_exact_overlap(retained):
    parent = chem.formula_mass({"C": 2, "H": 6}) + chem.PROTON + retained * isotope.DM_C13
    peak = chem.formula_mass({"C": 1, "H": 3}) + chem.PROTON
    values = np.zeros((2, 96, 16), np.float32)
    for j in range(3):
        mz = peak + j * isotope.DM_C13
        values[0, j, :8] = mz, parent - mz, parent, 1, 1, 0, 6, 1
    whole = np.zeros((3, 24), np.uint8)
    whole[1:, 8:10] = 2, 6
    cuts = np.zeros((3, 24), np.uint8)
    cuts[:, :10] = 1, 0, 1, 0, 1, 1, 128, 0, 1, 3
    base = SimpleNamespace(
        values=values,
        index=np.array([[1, 2], [0, 0]], np.int32),
        whole=whole,
        cuts=cuts,
        cut_off=np.array([0, 0, 1, 3], np.int32),
    )
    prior = channel.condition(base)
    assignment, profile = raw.profiles(values, whole[:, 8:], np.array([0]), np.array([1]))
    assert np.array_equal(prior.values[:1], profile.values) and int(profile.heavy.max()) == retained
    sig = np.zeros((1, 56), np.uint8)
    sig[:, :24] = cuts[:1]
    sig[:, 24:48] = whole[1:2]
    inv = op.Inventory(np.array([0, 1, 3], np.int32), np.zeros(3, np.int32), sig)
    routes = np.array([[assignment[0], 0, 2, 23]], np.int32)
    old = raw.Evidence(np.array([23, 24]), np.array([0, 1]), prior.hit_off, prior.hits, prior.isotope)
    fields, stats = raw.project(inv, routes, profile, old)
    assert stats["verified"] == 2 and stats["direct"] == len(prior.hits) > 0
    assert fields["hit_count"].tolist() == np.diff(prior.hit_off[:3]).tolist()
    prior.hits[-1, 5] ^= 1
    with pytest.raises(ValueError, match="raw transition"):
        raw.project(inv, routes, profile, old)


@pytest.mark.slow(reason="Cold Numba assembly")
def test_merge_native_cached_in_first_appearance_order():
    sig = np.zeros((3, 56), np.uint8)
    sig[:, 4] = 1, 2, 3
    previous = op.Inventory(np.array([0, 1, 1, 3], np.int32), np.array([0, 1, 1], np.int32), sig[:2])
    fresh = op.Inventory(np.array([0, 1], np.int32), np.array([0], np.int32), sig[2:])
    got = raw.merge(np.array([-2, 0, -3], np.int32), fresh, previous)
    assert got.start.tolist() == [0, 0, 1, 3] and got.code.tolist() == [0, 1, 1]
    assert got.signature[:, 4].tolist() == [3, 2]


@pytest.mark.slow(reason="Native graph flood compilation")
def test_connected_endpoints_are_never_eligible_cuts():
    columns = dict(
        status=np.zeros(1, np.uint8),
        atom_off=np.array([0, 4], np.int64),
        atom=np.zeros((4, 9), np.int8),
        bond_off=np.array([0, 4], np.int64),
        bond=np.array([[0, 1], [1, 2], [2, 0], [2, 3]], np.uint8),
        bond_feat=np.array([[1, 0, 0], [1, 0, 1], [1, 0, 1], [1, 0, 0]], np.int8),
    )
    for col in columns.values():
        col.setflags(write=False)
    with pytest.raises(ValueError, match="membership"):
        op.inventory(columns)
    inv, _, example = raw.inventory(columns)
    np.testing.assert_array_equal(example, [[0, 0, 0, 1, 1]])
    assert inv.cut_off.tolist() == [0, 1]
    assert set(inv.cuts[0, 2:4]) == {2, 3}


def test_sharded_global_coverage_and_signed_mass_shift(tmp_path):
    from scripts.discovery import trajectory_ladder_raw_archive as archive

    records = np.array([[0, 2, 2, 1, -3], [1, 0, 1, 0, 0]], np.int32)
    archive.validate(records, 3)
    assert archive.local(dict(entry=records))["entry"][:, 3].tolist() == [0, 2]
    assert records[:, 3].tolist() == [1, 0]
    records[0, 3] = 0
    with pytest.raises(ValueError, match="duplicated"):
        archive.validate(records, 3)


def test_unchanged_products_and_new_prefix():
    from scripts.discovery import observed_issue
    from scripts.discovery import trajectory_ladder_raw_rank as rank

    class Cert:
        def __len__(self):
            return 9

        def __getitem__(self, x):
            return np.arange(9)[x]

        def resolve(self, x):
            return x.astype("S14")

    rt = SimpleNamespace(
        owner=np.array([0, 0]),
        group=np.array([1, 2]),
        visible=np.array([2, 2]),
        probability=np.array([0.4, 0.6]),
        active=np.ones(2, bool),
    )
    sid = np.array([1, 2, 3, 4], np.int32)
    ids = np.array([0, 1])
    b = SimpleNamespace(
        ids=ids,
        sid=sid,
        search=SimpleNamespace(ids=ids, routes=rt),
        selected=rt.active,
        group=rt.group,
        off=np.arange(0, 5, 2),
        bits=sid,
    )
    layout = observed_issue.Layout(b)
    z = np.array([[2, 1, 0, 0]], np.float32)
    graph = np.zeros(4, np.float32)
    public = np.zeros(9, np.float32)
    cert = Cert()
    adj = np.array([0.05, 0.17], np.float32)
    effects = np.array([[0, 0, 0, 0], [0, -2, 0, 4], [0, 1, 0, -4]], np.float32)
    got, _ = rank.prices(b, layout, z, graph, public, 1.0, cert, effects, adj, depth=2)
    base, _ = rank.early.order(
        b,
        layout,
        z,
        graph,
        public,
        1.0,
        cert,
        cert.resolve,
        arms=("products",),
        adjustment={"products": adj},
        depth=2,
    )
    for field in rank.early.FIELDS:
        np.testing.assert_array_equal(got[field][0], base[field][0])
    assert got["sid"][2].tolist() == [[4, 1], [-1, -1]]
    assert got["gate"][2, 0, 0] == got["scores"][2, 0, 0] + 4
    assert got["late"][1, 0, 0] == got["scores"][0, 0, 0]
    payload = np.zeros((3, 4), np.float32)
    rows = np.array([[0, 0, 2, 2, 0], [0, 2, 2, 0, 0]], np.int32)
    rank.issue.scatter(rows, effects, payload)
    np.testing.assert_array_equal(payload, effects[:, [2, 3, 0, 1]])


def test_full_or_products_reuses_exact_deltas():
    from scripts.discovery import trajectory_ladder_raw_path as path

    old = np.arange(24, dtype=np.float32).reshape(2, 2, 6)
    take = np.array([[4, -1, 1], [-1, -1, -1]], np.int16)
    active = np.array([[True, True, True], [True, True, False]])
    index = np.array([[1, 2, 0], [3, 4, 0]], np.int32)
    fresh = np.ones((2, 2, 3), np.float32) * 5
    fresh[:, :, 2] = 0
    z, audit = path.resolved(old, take, fresh, active, index)
    assert z[0].tolist() == [[4, 5, 1], [5, 5, 0]]
    assert z[1].tolist() == [[16, 5, 13], [5, 5, 0]]
    assert audit["audited"] == 1 and audit["reuse"] == 2 and audit["new"] == 3
    with pytest.raises(ValueError, match="control"):
        path.resolved(old, take, fresh, active, np.ones_like(index))


def test_owner_weighted_rescue_and_dilution():
    from scripts.discovery import trajectory_ladder_raw_grade as grade

    def row(rank):
        x = np.array(rank)
        return dict(rank=x, rr=1.0 / np.where(x, x, np.inf), match=x > 0)

    metric = grade.changed(row([1, 0, 1, 2, 0]), row([0, 1, 2, 1, 1]), np.array([True] * 4 + [False]))
    assert metric["delta"] == 0
    assert metric["added_rr"] == metric["removed_rr"] == 0.25
    assert metric["shared_gain"] == metric["shared_loss"] == 0.125
    assert metric["gained"] == 2 and metric["lost"] == 2
