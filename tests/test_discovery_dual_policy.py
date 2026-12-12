from scripts.discovery.dual_policy import policies


def test_shared_slots_and_endorsement():
    old = ["a", "b", "c", "d"]
    p = policies(old, ["e", "d", "b"])
    assert p["shared"] == ["a", "d", "c", "b"]
    assert p["endorsed"] == old
    assert p["mix"] == ["a", "e", "b", "d", "c"]
    assert policies(old, ["d", "b"])["endorsed"] == p["shared"]


def test_empty_and_disjoint():
    assert policies([], ["a"])["mix"] == ["a"]
    assert policies(["a"], [])["shared"] == ["a"]
    p = policies(list(range(25)), list(range(25, 50)))
    assert len(p["mix"]) == 25
    assert p["mix"][:4] == [0, 25, 1, 26]


def test_rational_tie_preserves_incumbent():
    # 1/3 + 1/15 equals 1/5 + 1/5, but is smaller in binary64.
    old = list(range(1, 6))
    new = list(range(11, 26))
    new[4], new[14] = 5, 3
    result = policies(old, new)["mix"]
    assert result.index(3) < result.index(5)
