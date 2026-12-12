"""Small independent checks on released aggregate arithmetic."""

import hashlib
import itertools
from fractions import Fraction

import pytest

from scripts.discovery import system_shift as shift


def test_read_authenticates_both_summaries_before_decoding(tmp_path, monkeypatch):
    for prefix, content in (("SYSTEM", b'{"new":1}'), ("RANK", b'{"old":2}')):
        path = tmp_path / prefix
        path.write_bytes(content)
        monkeypatch.setattr(shift, prefix, path)
        monkeypatch.setattr(shift, prefix + "_SHA", hashlib.sha256(content).hexdigest())
    assert shift.load() == ({"new": 1}, {"old": 2})
    shift.RANK.write_bytes(b"")
    with pytest.raises(ValueError, match="changed aggregate"):
        shift.load()


def test_bounds_contain_all_toy_rankings():
    for rank in itertools.product([0, 1, 2, 13, 25], repeat=3):
        first = rank.count(1)
        later = sum(x > 1 for x in rank)
        parts = (rank[:1], rank[1:])
        options = {}
        for i, part in enumerate(parts):
            credit = sum(1 / x for x in part if x)
            charged = sum(1 / min(25, x + 1) for x in part if x)
            options[i] = shift._states(len(part), credit, charged, first, later)
        bounds = shift._compatible(options, first, later)
        for i, part in enumerate(parts):
            assert bounds[i][0] <= sum(bool(x) for x in part) <= bounds[i][1]


def test_parent_partition_constraints():
    member = shift.MEMBERS
    label = "library/toy"
    child = label + "/" + member
    full = dict(assembly=0.25, assembly_charged=0.25)
    aggregate = dict(
        changes={shift.CONTRAST: {member: dict(n=2, head=0, hits=2)}},
        paired=dict(counts={label: dict(n=2), child: dict(n=2)}, scores={member: full, child: full}),
    )
    assert shift.hit_bounds(aggregate, "library") == {label: (2, 2)}
    aggregate["changes"][shift.CONTRAST][child] = dict(head=0, hits=1)
    with pytest.raises(ValueError, match="infeasible"):
        shift.hit_bounds(aggregate, "library")
    aggregate["paired"]["counts"].pop(child)
    with pytest.raises(ValueError, match="partition"):
        shift.hit_bounds(aggregate, "library")


def test_greedy_transport_equals_exhaustive_integer_allocation():
    parts = [(Fraction(2, 3), 3), (Fraction(1, 4), 4), (Fraction(3, 2), 2)]
    brute = [
        (sum(x), sum(n * segment[0] for n, segment in zip(x, parts, strict=True)))
        for x in itertools.product(*(range(cap + 1) for _, cap in parts))
    ]
    for hits, budget in brute:
        values = [v for n, v in brute if n == hits]
        assert shift._extreme(parts, hits) == min(values)
        assert shift._extreme(parts, hits, maximize=True) == max(values)
        assert shift._most_shared(parts, budget) == max(n for n, v in brute if v <= budget)


def test_transport_only_splits_combined_other_count_in_expectation():
    recurring = {27: 2, 18: 2, 29: 2, 31: 2}
    old = {0: 4, 9: 3, 4: 4, **recurring}
    new = {0: 2, 9: 2, "new_1": 10, "new_7": 1, **recurring}
    axes = {
        f"library/{k}": dict(n=2, hit_bounds=(0, 0)) for k in ("pluskal_ms2", "mona", "riken", "spectraverse")
    }
    axes.update(
        {
            "library/gnps": dict(n=2, hit_bounds=(1, 1)),
            "library/other": dict(n=3, hit_bounds=(1, 1)),
            "library/enveda-180": dict(n=6),
            "library/enveda-np-examples": dict(n=4),
        }
    )
    out = shift.transport(old, new, 7, 5, 2, axes, associated_gnps=6)
    assert out["unseen_hit_bounds"] == [3, 4]
    assert out["min_omitted_hits"] == 3
    assert out["min_omitted_hits_library_constraints"] == 4
    witness = out["library_witness"]
    assert witness["target_msdial"] == pytest.approx(1 / 3)
    assert sum(x for k, x in witness.items() if k.startswith("target_")) == pytest.approx(5)
    new[9] += 1
    with pytest.raises(ValueError, match="mapping"):
        shift.transport(old, new, 7, 5, 2, axes, associated_gnps=6)
