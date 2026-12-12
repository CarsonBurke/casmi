import numpy as np

from scripts.discovery.valence_inserts import insert


def test_insert_protects_head_and_preserves_ties():
    old = np.array([list("abcde"), list("fghij")], "S14")
    offers = np.array([list("xyyza"), list("gkhli")], "S14")
    assert insert(old, offers, "protect").tolist() == [
        [b"a", b"x", b"y", b"z", b"b"],
        [b"f", b"k", b"g", b"l", b"h"],
    ]
    assert insert(old, offers, "double").tolist() == [
        [b"a", b"x", b"b", b"y", b"c"],
        [b"f", b"g", b"h", b"k", b"i"],
    ]


def test_exclude_displaced_and_compact_padding():
    old = np.array([list("abcde"), ["f", "", "", "", ""]], "S14")
    offers = np.array([["x", "e", "d", "", ""], ["", "y", "", "", ""]], "S14")
    assert insert(old, offers, "ordinal").tolist() == [
        [b"x", b"a", b"b", b"c", b"d"],
        [b"f", b"y", b"", b"", b""],
    ]
    assert insert(old, offers, "leader").tolist() == [
        [b"a", b"x", b"b", b"c", b"d"],
        [b"f", b"", b"", b"", b""],
    ]
