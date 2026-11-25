import numpy as np
import pytest

from casmi.absent import live_beam
from casmi.absent.evolve import Parent, Proposal, _build_wire
from casmi.absent.live_beam import BeamPolicy, BeamRequest, nominate, nominate_batch
from casmi.chem import metric_key
from casmi.generate.delta import counts, graph_counts
from casmi.generate.edit_beam import Neighbour
from casmi.generate.switch import from_smiles


class Untouched:
    def __iter__(self):
        pytest.fail("closed gate consumed a chemistry input")


@pytest.mark.parametrize("probability", [None, float("nan"), float("inf"), -.05, .39, 1.01])
def test_closed_gate_leaves_chemistry_and_rows_untouched(probability):
    result = nominate(probability, "???", Untouched(), Untouched(), ["A" * 14], policy=BeamPolicy(.4))
    assert not result.triggered
    assert result.keep == 1
    assert not result.raw and not result.nominees


def test_crossovers_and_dedup_preserve_incumbent_prefix(monkeypatch):
    d = "CCCO", "CC(C)O", "CCOC", "OCCC"
    made = [Neighbour(from_smiles(s), "switch", 1.) for s in d[:3]]
    a, b = Parent("C", "A" * 14, 1, _build_wire("C")), Parent("CCC", "B" * 14, .5, _build_wire("CCC"))
    seen_maps = []
    monkeypatch.setattr(live_beam, "fingerprint", lambda *args: np.zeros(live_beam.FP_WORDS, np.uint64))
    monkeypatch.setattr(live_beam, "neighbours", lambda g, *a: iter(made) if len(g) == 1 else iter(()))

    def propose(*args, seen, **kwargs):
        seen_maps.append(set(seen))
        # First bridge repeats an incumbent identity under another spelling.
        return [Proposal(d[3], .9, (), "cross2"), Proposal("other", .7, (), "cross2")]

    monkeypatch.setattr(live_beam, "propose", propose)
    keys = {s: k * 14 for s, k in zip(d, "CDEC", strict=True)} | {"other": "F" * 14}
    monkeypatch.setattr(live_beam, "metric_keys", lambda values, workers: np.array([keys[s] for s in values], "S14"))
    obs = [("[M+H]+", np.array([[43.05, 1.]]))]
    result = nominate(.8, "C3H8O", obs, [a, a, b], ["C" * 14, "G" * 14, "H" * 14, "I" * 14],
                      policy=BeamPolicy(.7, width=4, preserve=2, limit=4, complete_open=False))
    assert result.triggered
    assert seen_maps == [{"C", "CCC", *d[:3]}]
    assert [p.key for p in result.raw] == [k * 14 for k in "CDEF"]
    assert [p.key for p in result.nominees] == [k * 14 for k in "DE"]
    assert result.keep == 2


def test_completes_open_exact_formula_graph_without_reparsing(monkeypatch):
    ethane = Parent("CC", "A" * 14, 1., _build_wire("CC"))
    open_graph, closed_graph = map(from_smiles, ("CCC", "CCCC"))
    calls = []
    monkeypatch.setattr(live_beam, "fingerprint", lambda *args: np.zeros(live_beam.FP_WORDS, np.uint64))

    def neighbours(graph, target, remaining, *args):
        calls.append((len(graph), remaining))
        if remaining == 2:
            yield Neighbour(open_graph, "attach:methyl", .4)
        else:
            assert graph is open_graph
            yield Neighbour(closed_graph, "attach:methyl", .5)

    monkeypatch.setattr(live_beam, "neighbours", neighbours)
    obs = [("[M+H]+", np.array([[29.04, 1.]]))]
    result = nominate(.8, "C4H10", obs, [ethane], [], policy=BeamPolicy(.7, complete_open=True))
    assert calls == [(2, 2), (3, 1)]
    assert [(part.smiles, part.key) for part in result.nominees] == [("CCCC", metric_key("CCCC"))]
    assert result.keep == 0


def test_completes_neutral_second_hop_after_reaching_target_formula(monkeypatch):
    founder = "CCCCCCO"
    product = metric_key("CCCOC(C)C")
    parent = Parent(founder, metric_key(founder), 1., _build_wire(founder))
    obs = [("[M+H]+", np.array([[43.05, 1.]]))]
    formula = "C6H14O"

    def issue(*, complete_open):
        return nominate(.8, formula, obs, [parent], [], policy=BeamPolicy(.7, complete_open=complete_open)).raw

    first = issue(complete_open=False)
    actual = issue(complete_open=True)
    # In this exact fixture three off-formula intermediates precede the neutral leg.
    monkeypatch.setattr(live_beam, "_OPEN", 3)
    off_formula = issue(complete_open=True)
    assert actual[:len(off_formula)] == off_formula
    assert actual[:len(first)] == first
    assert product in {item.key for item in actual[len(off_formula):]}
    assert parent.key not in {item.key for item in actual}
    assert len({item.key for item in actual}) == len(actual) <= 25
    assert all(graph_counts(from_smiles(item.smiles)) == counts(formula) for item in actual)


def test_founder_and_acquisition_caps_bound_search(monkeypatch):
    scans = [("[M+H]+", np.array([[29.04, 1.]]))] * 12
    wire = _build_wire("CC")
    founders = [Parent("CC", "A" * 13 + chr(ord("A") + i), 1., wire) for i in range(22)]
    calls = []
    monkeypatch.setattr(live_beam, "fingerprint", lambda *args: np.zeros(live_beam.FP_WORDS, np.uint64))
    monkeypatch.setattr(live_beam, "neighbours", lambda g, *args: calls.append(len(g)) or iter(()))

    def propose(parents, formula, observations, **kwargs):
        assert len(parents) == 20 and len(observations) == 9
        return []

    monkeypatch.setattr(live_beam, "propose", propose)
    result = nominate(.8, "C2H6", scans, founders, ["Z" * 14], policy=BeamPolicy(.7))
    assert len(calls) == 20
    assert result.triggered and result.keep == 1 and not result.nominees


def test_batched_exact_keys_share_archive_lookup_with_independent_vetoes(monkeypatch):
    seen = []

    def keys(smiles, workers):
        seen.append(smiles)
        return np.asarray([s.upper() * 14 for s in smiles], dtype="S14")

    monkeypatch.setattr(live_beam, "metric_keys", keys)
    order = [live_beam._Drawing(s, "direct", 0.) for s in "abc"]
    left, right = live_beam._key([(order, {"A" * 14}, 2), (order, set(), 2)])
    assert [x.smiles for x in left] == ["b", "c"]
    assert [x.smiles for x in right] == ["a", "b"]
    assert seen == [["a", "b"], ["c"]]


def test_atom_scores_follow_founder_keys_in_packed_graph_order(monkeypatch):
    ethane = Parent("CC", "A" * 14, 1., _build_wire("CC"))
    propane = Parent("CCC", "B" * 14, .5, _build_wire("CCC"))
    calls = []
    monkeypatch.setattr(live_beam, "fingerprint", lambda *args: np.zeros(live_beam.FP_WORDS, np.uint64))
    monkeypatch.setattr(live_beam, "propose", lambda *args, **kwargs: [])

    def neighbours(graph, target, remaining, references, sites, limit):
        calls.append((len(graph), remaining, sites.tolist()))
        return iter(())

    monkeypatch.setattr(live_beam, "neighbours", neighbours)
    obs = [("[M+H]+", np.array([[29.04, 1.]]))]
    request = BeamRequest(.8, "C4H10", obs, [propane, ethane, ethane], [],
                          site_evidence={ethane.key: np.array([.5, -.25])})
    nominate_batch([request], policy=BeamPolicy(.7))
    assert calls == [(3, 2, []), (2, 2, [.5, -.25])]


@pytest.mark.parametrize(("key", "scores"), [
    ("A" * 14, np.array([1.])),
    ("A" * 14, np.array([1., float("nan")])),
    ("A" * 14, np.array([1, 2])),
    ("B" * 14, np.array([1., 2.])),
])
def test_invalid_atom_evidence_fails_closed(key, scores, monkeypatch):
    parent = Parent("CC", "A" * 14, 1., _build_wire("CC"))
    obs = [("[M+H]+", np.array([[29.04, 1.]]))]
    monkeypatch.setattr(live_beam, "fingerprint", lambda *args: np.zeros(live_beam.FP_WORDS, np.uint64))
    request = BeamRequest(.8, "C4H10", obs, [parent], [], site_evidence={key: scores})
    with pytest.raises(ValueError, match="site evidence"):
        nominate_batch([request], policy=BeamPolicy(.7))


def test_second_hop_reserve_replaces_only_the_filled_tail(monkeypatch):
    propane = Parent("CCC", "A" * 14, 1., _build_wire("CCC"))
    first, second, completion, intermediate = map(from_smiles, ("CCCCC", "CC(C)CC", "CC(C)(C)C", "CCCC"))
    calls = []
    monkeypatch.setattr(live_beam, "fingerprint", lambda *args: np.zeros(live_beam.FP_WORDS, np.uint64))
    monkeypatch.setattr(live_beam, "propose", lambda *args, **kwargs: [])
    monkeypatch.setattr(live_beam, "_OPEN", 1)

    def neighbours(graph, target, remaining, refs, sites, limit):
        calls.append((len(graph), remaining))
        if remaining == 2:
            yield Neighbour(first, "direct", .8)
            yield Neighbour(second, "direct", .7)
            yield Neighbour(intermediate, "first-leg", .6)
        else:
            assert graph is intermediate and not len(sites)
            yield Neighbour(first, "second-leg", .9)
            yield Neighbour(completion, "second-leg", .5)

    monkeypatch.setattr(live_beam, "neighbours", neighbours)
    obs = [("[M+H]+", np.array([[29.04, 1.]]))]
    target = "C5H12"
    ordinary = nominate(.8, target, obs, [propane], [], policy=BeamPolicy(.7, limit=2, complete_open=True))
    assert calls == [(3, 2)]
    assert [x.key for x in ordinary.raw] == [metric_key(x) for x in ("CCCCC", "CC(C)CC")]
    reserved = nominate(.8, target, obs, [propane], [],
                        policy=BeamPolicy(.7, limit=2, complete_open=True, open_reserve=1))
    assert calls == [(3, 2), (3, 2), (4, 1)]
    assert reserved.raw[0] == ordinary.raw[0]
    assert reserved.raw[1].key == metric_key("CC(C)(C)C")
    assert reserved.raw[1].move == "complete:second-leg"
    held = nominate(.8, target, obs, [propane], [reserved.raw[1].key],
                    policy=BeamPolicy(.7, limit=2, complete_open=True, open_reserve=1))
    assert held.raw == ordinary.raw
