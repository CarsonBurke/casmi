import numpy as np
import pytest

from scripts.discovery import ion_bridge_match as match
from scripts.discovery import observed_bridge
from scripts.discovery import trajectory_ladder as ladder


def _ethanol():
    # Two identical CH3-CH2-OH drawings in native order and a third ether.
    atom = np.zeros((9, 9), np.int8)
    atom[:, :3] = [(0, 1, 3), (0, 2, 2), (3, 1, 1)] * 2 + [(0, 1, 3), (3, 2, 0), (0, 1, 3)]
    columns = dict(
        status=np.zeros(3, np.uint8),
        atom_off=np.arange(4, dtype=np.int64) * 3,
        atom=atom,
        bond_off=np.arange(4, dtype=np.int64) * 2,
        bond=np.array([[0, 1], [1, 2]] * 3, np.uint8),
        bond_feat=np.array([[1, 0, 0]] * 6, np.int8),
    )
    for x in columns.values():
        x.setflags(write=False)
    graph, sites = ladder.inventory(columns)
    slots = np.array([2, 1, 1, 0], np.int32)
    return graph, sites, slots, ladder.compress(slots, graph, sites)


def _peaks():
    x = np.zeros((96, 16), np.float32)
    parent = 24 + 7 * match.H + match.MASSES[3] - match.ELECTRON
    high = parent - 1.5
    low = high - (match.MASSES[3] + 2 * match.H)
    x[:4, 0] = [high, low, parent, low + 0.01]
    x[:4, 1] = parent - x[:4, 0]
    x[:4, 2] = parent
    x[:4, 3] = 0.25
    x[:4, 5] = [0, 0, 1, 1]
    x[:4, 6:8] = (6, 1)
    x[4] = x[1]
    x[4, 0] += 1.5
    x[4, 1] -= 1.5
    x[4, 5] = 3
    return x


def test_signature_hits_recover_native_cut_indices_and_mass_errors():
    graph, sites, slots, group = _ethanol()
    np.testing.assert_array_equal(group.start, [0, 2, 4, 6, 8])
    assert len(group.signature) < len(group.code)
    x = _peaks()
    flat = ladder.direct(group.signature, x)
    raw, events = match._match(
        slots[None], x[None], graph.cut_off, graph.cuts, graph.whole, observed_bridge.carriers(), 4
    )
    assert len(events) > 0
    for p, draw in enumerate(slots):
        recovered = []
        for j, key in enumerate(group.code[group.start[p] : group.start[p + 1]]):
            cut = graph.cuts[graph.cut_off[draw] + j]
            row = group.signature[key]
            np.testing.assert_array_equal(row[4:24], cut[4:])
            np.testing.assert_array_equal(row[29:48], graph.whole[draw, 5:])
            np.testing.assert_array_equal(row[48:].reshape(2, 4), sites[draw, cut[:2], :4])
            hit = flat.data[flat.start[key] : flat.start[key + 1]].copy()
            hit[:, 1] = j
            recovered.append(hit)
        np.testing.assert_array_equal(np.concatenate(recovered), events[raw[p] : raw[p + 1]])


def test_same_scan_dehydration_and_direction():
    *_, group = _ethanol()
    x = _peaks()
    p = ladder.ladder(group.signature, x)
    # Last ethanol bridge has u = OH, v = CH3CH2. Losing water
    # requires h=-1 transfer to v. The retained atom set is side 1.
    key = group.code[-1]
    hits = p.data[p.start[key] : p.start[key + 1]]
    assert len(hits) == 1
    assert hits[0, :4].tolist() == [0, 1, 1, 3]
    assert not hits[0, 4:].any()
    x[1, 5] = 2
    assert not len(ladder.ladder(group.signature, x).data)


def test_no_events_and_bad_draw():
    graph, sites, slots, group = _ethanol()
    x = np.zeros((96, 16), np.float32)
    assert not ladder.counts(group, x)[3:].any()
    assert not ladder.counts(ladder.compress(slots[:0], graph, sites), x).any()
    with pytest.raises(ValueError, match="drawing index"):
        ladder.compress(np.array([-1], np.int32), graph, sites)


def test_chemistry_grouping_independent_of_roots_and_companding():
    from scripts.discovery import trajectory_ladder_marks as marks

    *_, table = _ethanol()
    signature = table.signature.copy()
    copy = signature.copy()
    copy[:, 48:] += 1
    alias, mass = marks.mass_groups(np.concatenate((signature, copy)))
    np.testing.assert_array_equal(alias[: len(copy)], alias[len(copy) :])
    assert len(mass) <= len(signature)
    x = _peaks()
    z, pairs = marks.moments(mass, x)
    key = alias[table.code[-1]]
    assert pairs > 0
    assert z.dtype == np.uint8 and z.shape == (len(mass), 2, 32)
    assert z[key, 1, 8:12].all()
    assert not z[key, 1, :8].any()
    assert not z[key, 1, 12:28].any()
    assert not z[key, 0].any()
    x[0, 1] = 0
    y, _ = marks.moments(mass, x)
    assert y[key, 1, 10] == z[key, 1, 10] and y[key, 1, 11] == 0


def test_direct_mass_incidence_checks_every_event():
    from types import SimpleNamespace

    from scripts.discovery import trajectory_ladder_marks as marks

    graph, _, slots, table = _ethanol()
    x = _peaks()
    off, events = match._match(
        slots[None], x[None], graph.cut_off, graph.cuts, graph.whole, observed_bridge.carriers(), 4
    )
    b = SimpleNamespace(
        index=slots[None], whole=graph.whole, cuts=graph.cuts, cut_off=graph.cut_off, hit_off=off, hits=events
    )
    key, mass = marks.fit_groups(b, 0)
    direct = ladder.direct(mass, x)
    assert marks.verify_fit(b, 0, key, direct) == (len(table.code), len(events))
    alias, _ = marks.mass_groups(table.signature)
    np.testing.assert_array_equal(key, alias[table.code])
    events[-1, 5] ^= 1
    with pytest.raises(ValueError, match="transition"):
        marks.verify_fit(b, 0, key, direct)


def test_receiver_identity_and_repeated_query_intervals(tmp_path):
    from types import SimpleNamespace

    from scripts.discovery import trajectory_ladder_inputs as inputs
    from scripts.discovery import trajectory_ladder_marks as marks
    from scripts.discovery import trajectory_ladder_receiver_build as archive

    graph, sites, _, _ = _ethanol()
    slots = np.arange(3, dtype=np.int32)
    table = ladder.compress(slots, graph, sites)
    x = _peaks()
    alias, mass = marks.mass_groups(table.signature)
    direct = ladder.direct(mass, x)
    raw, events = match._match(
        slots[None], x[None], graph.cut_off, graph.cuts, graph.whole, observed_bridge.carriers(), 4
    )
    b = SimpleNamespace(
        sid=slots,
        index=slots[None],
        hits=events,
        hit_off=raw,
        **{key: getattr(graph, key) for key in ("cut_off", "cuts", "whole", "mask")},
    )
    assert archive.compare(slots, graph, sites, b, SimpleNamespace(unique=sites)) == 3
    n = marks.verify_receiver(b, 0, 0, table, alias, direct)
    np.testing.assert_array_equal(n, [3, 6, len(events)])
    count = archive.hit_counts(table.start, table.code, alias, direct.start)
    np.testing.assert_array_equal(count, np.diff(raw))
    y, _ = marks.moments(mass, x)
    records = [archive.Query(0, 0, direct, y, count), archive.Query(1, 3, direct, y, count)]
    item = archive.Block(table, alias, records)
    with inputs.Sink(tmp_path, "receiver") as sink:
        sink.write("cut_off", np.zeros(1, np.int32))
        sink.write("hit_off", np.zeros(1, np.int32))
        archive.append(sink, item)
        archive.append(sink, item)
    entries = np.fromfile(tmp_path / "entry", "<i4").reshape(-1, 5)
    np.testing.assert_array_equal(entries[:, 1], [0, 0, 3, 3])
    np.testing.assert_array_equal(entries[:, 4], np.arange(4) * len(mass))
    np.testing.assert_array_equal(np.diff(np.fromfile(tmp_path / "cut_off", "<i4")), [2] * 6)
    np.testing.assert_array_equal(
        np.diff(np.fromfile(tmp_path / "hit_off", "<i4")), np.tile(np.diff(direct.start), 4)
    )
