from scripts.discovery.dual_channel import preserve


def test_writer_excluded_from_both_orders():
    assert preserve(["x", "a", "b"], ["b", "x", "a"], {"x"}, 2, True) == ["x", "b", "a"]
    assert preserve(["a", "x", "b"], ["b", "x", "a"], {"x"}, 1, True) == ["a", "x", "b"]


def test_expansion_only_in_available_slots():
    assert preserve(["a", "x", "b"], ["c", "x", "b"], {"x"}, 2, True) == ["c", "x", "b"]
    assert preserve(["a", "x", "b"], ["c", "x", "b"], {"x"}, 2, False) == ["b", "x", "a"]
    assert preserve([], ["c"], set(), 1, True) == []
