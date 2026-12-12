"""Synthetic contract and differential tests for the live prior controls."""

import hashlib
import json

import numpy as np
import pytest

from scripts.v35 import prior_packet as pp
from scripts.v35 import prior_packet_export as export


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


@pytest.fixture
def packet():
    c = np.zeros((5, 8))
    r = np.zeros((5, 9))
    c[:, 0] = np.arange(5)
    c[:, 3] = 1
    r[:, 2] = 2
    r[:, 8] = np.arange(5)
    return pp.pack(c, r, np.arange(10).reshape(5, 2), np.arange(16).reshape(8, 2))


def slate():
    start = np.array([0, 5, 5, 6, 7])
    generated = np.array([False, False, True, True, True, False, True])
    channel = np.array([0, 1, 0, 1, 2, 0, 2], dtype=np.uint8)
    fields = {k: np.zeros(7) for k in (*pp.CATALOGUE, *pp.ROUTE)}
    fields["in_coconut"][:] = 1
    fields["pc_lit"] = np.arange(7)
    fields["c3_op_prior"][:] = 0.25
    fields["in_guided"][[3, 4]] = 1
    return start, generated, channel, fields


def test_projected_score_replays_both_external_axes(packet):
    start, g, h, fields = slate()
    fields["c3_n_support"][:] = [5, 1, 3, -1, 2, 1, 2]
    fields["c3_brics_core_retention"][:] = [0, 0, -1, 2, 0, 0, 0]
    c, r = pp.project(g, h, fields)
    assert not c[g].any() and not r[~g | (h == 2)].any()
    np.testing.assert_array_equal(r[:, 7], [0, 0, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(r[:, 1], [0, 0, np.log1p(3), 0, 0, 0, 0])
    model = pp.PriorIssuer(packet, digest(packet), panel=3, library=7)
    for a in start, g, h, c, r:
        a.setflags(write=False)
    result = model.score(start, g, h, c, r)
    assert tuple(result) == pp.CONTROLS
    assert all(a.dtype == np.float64 and not a.flags.writeable for a in result.values())
    np.testing.assert_array_equal(result["flat"], np.zeros(len(g)))
    np.testing.assert_array_equal(result["source"], [0, 6, 0, 6, 7, 0, 7])
    np.testing.assert_array_equal(result["source_library"], [0, 14, 0, 14, 15, 0, 15])
    np.testing.assert_allclose(result["catalogue"], [3, 3 + np.log(2), 0, 0, 0, 3 + np.log(6), 0])
    np.testing.assert_allclose(result["route"], [3, 3 + np.log(2), 0.5, 3.5, 0, 3 + np.log(6), 0])
    p = np.exp(result["balanced_route"])
    np.testing.assert_allclose([p[:2].sum(), p[2:5].sum(), p[5], p[6]], [0.5, 0.5, 1, 1])
    np.testing.assert_allclose(p[3] / p[4], np.exp(3.5))


def test_live_mean_precedes_normalization_and_is_permutation_equivariant(packet):
    model = pp.PriorIssuer(packet, digest(packet))
    start, g, h, fields = slate()
    c, r = pp.project(g, h, fields)
    scores = model.score(start, g, h, c, r)
    assert scores["catalogue"][0] == 2 and scores["route"][3] == 2.5
    assert scores["source"][1] == 4 and scores["source_library"][1] == 7
    p = np.exp(scores["balanced_route"])
    np.testing.assert_allclose(p[3] / p[4], np.exp(2.5))
    perm = np.array([3, 1, 4, 0, 2, 5, 6])
    changed = model.score(start, g[perm], h[perm], c[perm], r[perm])
    first = model.score(np.array([0]), g[:5], h[:5], c[:5], r[:5])
    for name, x in scores.items():
        assert x[perm].tobytes() == changed[name].tobytes()
        assert x[:5].tobytes() == first[name].tobytes()
    for empty in ([], [0, 0]):
        out = model.score(np.array(empty, dtype=int), g[:0], h[:0], c[:0], r[:0])
        assert all(x.shape == (0,) for x in out.values())


def test_rejects_unknown_metadata_and_invalid_arrays(packet):
    model = pp.PriorIssuer(packet, digest(packet))
    start, g, h, fields = slate()
    for extra in ("c3_seed_sim", "target", "owner", "spectral"):
        with pytest.raises(ValueError, match="metadata"):
            pp.project(g, h, {**fields, extra: np.zeros(len(g))})
    with pytest.raises(ValueError, match="metadata"):
        pp.project(g, h, {**fields, "pc_lit": np.full(len(g), np.nan)})
    c, r = pp.project(g, h, fields)
    for bad in ([1], [0, 8], [0, 2, 1], [0.0], []):
        with pytest.raises(ValueError, match="starts"):
            model.score(np.array(bad), g, h, c, r)
    for args in ((g, h + 1), (~g, h), (g.astype(int), h), (g, h.astype(bool))):
        with pytest.raises(ValueError, match="source"):
            model.score(start, *args, c, r)
    for bad in (c[:, :-1], c.astype(np.float32), np.full_like(c, np.inf), np.ones_like(c)):
        with pytest.raises(ValueError, match="features"):
            model.score(start, g, h, bad, r)
    r[h == 2, 0] = 1
    with pytest.raises(ValueError, match="inapplicable"):
        model.score(start, g, h, c, r)
    del fields["in_guided"]
    with pytest.raises(ValueError, match="metadata"):
        pp.project(g, h, fields)


def test_requires_pinned_canonical_numeric_packet_and_complete_selectors(packet):
    with pytest.raises(ValueError, match="digest"):
        pp.PriorIssuer(packet + b" ", digest(packet))
    for k, v in (("schema", "other"), ("source", [[0]]), ("tag", 0), ("route_fields", [])):
        bad = json.dumps({**json.loads(packet), k: v}, sort_keys=True, separators=(",", ":")).encode()
        with pytest.raises(ValueError):
            pp.PriorIssuer(bad, digest(bad))
    for p, lib in ((0, None), (None, 0), (5, 0), (0, 8), (-1, 0), (True, 1)):
        with pytest.raises(ValueError, match="selector"):
            pp.PriorIssuer(packet, digest(packet), panel=p, library=lib)
    with pytest.raises(ValueError, match="nonfinite"):
        pp.pack(np.full((5, 8), np.nan), np.zeros((5, 9)), np.zeros((5, 2)), np.zeros((8, 2)))


def test_recovers_rounded_route_without_seed_and_refines_curation():
    for generated, width in ((True, 10), (False, 8)):
        x = np.vstack([np.eye(width), np.ones(width), np.arange(width)])
        weights = np.arange(width) * 0.104375000000039
        logits = x @ weights
        got = export.recover(x, logits, generated=generated)
        if generated:
            np.testing.assert_array_equal(got, np.round(weights[:-1], 12))
        else:
            np.testing.assert_allclose(x @ got, logits, rtol=0, atol=1e-14)
        logits[-1] += 0.1
        with pytest.raises(ValueError, match="identity"):
            export.recover(x, logits, generated=generated)


def test_literal_order_exception_requires_identical_catalogue_inputs_and_one_step():
    data = dict(start=np.array([0]), owner=np.zeros(2, dtype=int), generated=np.zeros(2, dtype=bool))
    keys = np.array(["a", "b"])
    c, r = np.zeros((2, 8)), np.zeros((2, 9))
    got = {name: np.ones(2) for name in pp.CONTROLS}
    old = {**got, "catalogue": np.array([1, np.nextafter(1, 2)])}
    rep = export.compare(data, keys, old, got, c, r)["catalogue"]
    assert rep["ordered_slots_changed"] == 2 and rep["placements_changed"] == 0
    for bad in (dict(source=old["catalogue"]), dict(catalogue=np.array([1, 1 + 1e-13]))):
        with pytest.raises(ValueError, match="source precision|literal order"):
            export.compare(data, keys, {**got, **bad}, got, c, r)
    c[0, 0] = 1
    with pytest.raises(ValueError, match="literal order"):
        export.compare(data, keys, old, got, c, r)
