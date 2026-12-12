"""The whole-bucket list of `casmi.aligned.score`: which queries are drawn and which rows each one holds."""

import numpy as np
import polars as pl

from casmi.aligned import score
from casmi.e2s.isomers import COCONUT, PUBCHEM, _vector


class Store:
    """Two formula groups as `casmi.e2s.isomers.IsomerStore` lays them out: a group's representatives first, its
    tautomeric duplicates after. C2H6O: rows 0-2 (two identities, row 2 a duplicate); C3H8O: rows 3-4."""

    group_off = np.array([0, 3, 5])
    group_rep = np.array([2, 2])
    ik14 = np.array([b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB", b"CCCCCCCCCCCCCC", b"DDDDDDDDDDDDDD", b"EEEEEEEEEEEEEE"], "S14")
    flags = np.array([PUBCHEM, PUBCHEM | COCONUT, PUBCHEM, PUBCHEM, COCONUT], np.uint8)
    drawn = ["CCO", "COC", "OCC", "CCCO", "CC(C)O"]
    vectors = np.stack([_vector("C2H6O"), _vector("C3H8O")])

    def groups_of(self, vectors):
        hit = (self.vectors[None] == np.asarray(vectors).reshape(-1, 1, self.vectors.shape[1])).all(2)
        return np.where(hit.any(1), hit.argmax(1), -1)

    def smiles(self, rows):
        return [self.drawn[r] for r in rows.tolist()]

    def rows_of(self, smiles, workers=1):
        return np.array([self.drawn.index(s) if s in self.drawn else -1 for s in smiles])


def test_bucket_table_holds_every_identity_the_truth_and_the_shortlist_rows_beside_them():
    queries = pl.DataFrame({"qid": [7, 3, 9], "key": ["BBBBBBBBBBBBBBXX", "ZZZZZZZZZZZZZZXX", "QQQQQQQQQQQQQQXX"],
                            "smiles": ["COC", "COCC", "CS"], "formula": ["C2H6O", "C3H8O", "CH4S"]})
    shortlist = pl.DataFrame({"qid": [7, 7, 7, 3, 5], "ik14": ["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "GGGGGGGGGGGGGG", "ZZZZZZZZZZZZZZ", "AAAAAAAAAAAAAA"],
                              "is_true": [True, False, False, True, False], "smiles": ["COC", "OCC", "C=CO", "COCC", "CCO"]})
    t = score.bucket_table(queries, Store(), shortlist)
    assert t["qid"].to_list() == [3, 3, 3, 7, 7, 7, 7, 9]  # grouped by query
    by = {q: part for (q,), part in t.group_by("qid")}
    # A database truth: the bucket's representatives, then the shortlist's rows that are none of them (a duplicate, a made one).
    assert by[7]["ik14"].to_list() == ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "GGGGGGGGGGGGGG"]
    assert by[7]["is_true"].to_list() == [False, True, False, False]
    assert by[7]["bucket"].to_list() == [True, True, False, False]
    assert by[7]["row"].to_list() == [0, 1, -1, -1]
    assert by[7]["member"].to_list() == [False, True, False, False]
    assert by[7]["w1"].to_list() == [False, True, True, True]
    assert by[7]["smiles"].to_list() == ["CCO", "COC", "OCC", "C=CO"]
    # A truth the database lacks follows its bucket once, though the shortlist holds it too.
    assert by[3]["ik14"].to_list() == ["DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE", "ZZZZZZZZZZZZZZ"]
    assert by[3]["is_true"].to_list() == [False, False, True]
    assert by[3]["bucket"].to_list() == [True, True, False]
    assert by[3]["w1"].to_list() == [False, False, True]
    assert by[3]["member"].to_list() == [False, True, False]
    # A formula the database lacks: the truth alone.
    assert by[9].select("ik14", "is_true", "row", "bucket", "w1").row(0) == ("QQQQQQQQQQQQQQ", True, -1, False, False)
    assert t.schema["qid"] == pl.UInt32


def test_bucket_queries_draws_each_cell_once_and_the_same_way():
    cells = [("np", "C1", 4), ("np", "C3", 3), ("pub", "C2", 500), ("pub", "C3", 5), ("e180", "C2", 400), ("e180", "C3", 6)]
    queries = pl.DataFrame({"pool": [p for p, _, n in cells for _ in range(n)], "cls": [c for _, c, n in cells for _ in range(n)]}).with_row_index("qid")
    drawn = score.bucket_queries(queries)
    counts = {(p, c): n for p, c, n in drawn.group_by("pool", "cls").len().iter_rows()}
    assert counts == {("np", "C1"): 4, ("np", "C3"): 3, ("pub", "C2"): 300, ("e180", "C2"): 150}
    assert drawn["qid"].is_sorted() and drawn["qid"].n_unique() == len(drawn)
    assert drawn.equals(score.bucket_queries(queries))
