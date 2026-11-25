import numpy as np
import polars as pl

from casmi.absent import live_beam
from casmi.absent.evolve import Parent, _build_wire
from scripts.editsearch.c3_macro_benchmark import SCHEMA, _mix


def _draws(keys):
    return pl.DataFrame([("w1", 1, i, k * 14, k, "test") for i, k in enumerate(keys, 1)],
                        schema=SCHEMA, orient="row")


def test_reserved_macro_slots_keep_the_prefix_and_refill_after_aliases():
    mixed = _mix(_draws("ABCD"), _draws("BXY"), keep=2, limit=4)
    assert mixed["smiles"].to_list() == list("ABXY")
    assert mixed["rank"].to_list() == [1, 2, 3, 4]
    assert _mix(_draws("ABCD"), _draws("BX"), keep=2, limit=4)["smiles"].to_list() == list("ABXC")
    assert _mix(_draws("ABCD"), _draws("BXY"), keep=4, limit=7)["smiles"].to_list() == list("ABCDXY")
    assert _mix(_draws("A"), _draws("AWXYZ"), keep=2, limit=4)["smiles"].to_list() == list("AWX")


def test_terminal_menu_does_not_allocate_a_continuation_budget(monkeypatch):
    calls = []

    def neighbours(graph, target, remaining, *args):
        calls.append(remaining)
        return iter(())

    monkeypatch.setattr(live_beam, "neighbours", neighbours)
    monkeypatch.setattr(live_beam, "propose", lambda *args, **kwargs: [])
    parent = Parent("CC", "A" * 14, 1., _build_wire("CC"))
    scan = [("[M+H]+", np.array([[29., 1.]]))]
    for policy in (live_beam.BeamPolicy(0.), live_beam.BeamPolicy(0., terminal_only=True)):
        live_beam.nominate(1., "C3H8", scan, [parent], [], policy=policy)
    assert calls == [2, 1]
