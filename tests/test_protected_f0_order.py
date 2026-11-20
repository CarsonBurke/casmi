import pytest

from scripts.toys.challenge_safe_placement import protected_f0_order


def test_protected_f0_uses_first_physical_new_keys_and_keeps_full_old_order():
    old = [f"old-{i}" for i in range(26)]
    scores = dict.fromkeys(old[:25], -20.0)
    edits = [(old[-1], 0.0), ("first", -10.0), ("first", 0.0), ("second", -10.0)]
    edits.extend((f"later-{i}", -12.0) for i in range(14))
    edits.extend([("outside budget", 0.0), ("outside budget missing", None)])

    issued = protected_f0_order(old, scores, iter(edits))
    assert issued == [old[0], "first", *old[1:]]
    assert issued[:25][-1] == old[23]
    assert len(old) == 26


@pytest.mark.parametrize("missing", [None, float("nan"), float("inf"), float("-inf")])
def test_protected_f0_abstains_on_incomplete_physical_scores(missing):
    old = ["one", "two"]
    assert protected_f0_order(old, {"one": -3.0}, [("edit", -1.0)]) == old
    assert protected_f0_order(old, {"one": -3.0, "two": missing}, [("edit", -1.0)]) == old
    edits = [("winner", -1.0), ("unread", missing), ("unread", 0.0)]
    assert protected_f0_order(old, dict.fromkeys(old, -3.0), edits) == old


def test_protected_f0_requires_a_strict_win_and_an_existing_head():
    old = ["one", "two"]
    assert protected_f0_order(old, {"one": -8.0, "two": -2.0}, [("edit", -2.0)]) == old
    assert protected_f0_order(old, dict.fromkeys(old, -3.0), [(old[1], 10.0)]) == old
    assert protected_f0_order([], {}, [("edit", 10.0)]) == []
    assert protected_f0_order(["one"], {"one": 1.0}, [("edit", 2.0)]) == ["one", "edit"]
    with pytest.raises(ValueError, match="Duplicate incumbent"):
        protected_f0_order(["one", "one"], {"one": 0.0}, [])


def test_protected_f0_accepts_sixteenth_key_and_ignores_a_better_duplicate_alias():
    edits = [("early", 0.0), ("early", 2.0)]
    edits.extend((f"edit-{i}", 0.0) for i in range(14))
    edits.extend([("sixteenth", 1.0), ("seventeenth", 3.0)])
    assert protected_f0_order(["head"], {"head": 0.0}, edits) == ["head", "sixteenth"]
