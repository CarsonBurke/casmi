import polars as pl

from casmi.chem import metric_key
from casmi.eval.candidates import label_truth

TRUTH = "CC=C1C(OC2OC(CO)C(O)C(O)C2O)OC=C(C(=O)OC)C1"
STEREO = "C/C=C\\1/C(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)OC=C(C(=O)OC)C1"


def test_label_truth_stereo_tautomer_and_isomer():
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 1],
        "smiles": [STEREO, "CC(=O)C", "CCC(=O)C", "C=C(O)C"],  # stereo form; wrong-query isomer; isomer; enol
        "formula": ["C17H24O10", "C3H6O", "C4H8O", "C3H6O"],
    })
    truth = pl.DataFrame({
        "qid": [0, 1], "true_key": [metric_key(TRUTH), metric_key("CC(=O)C")],
        "true_formula": ["C17H24O10", "C3H6O"], "true_smiles": [TRUTH, "CC(=O)C"],
    })
    assert label_truth(rows, truth, workers=1).to_list() == [True, False, False, True]


def test_window_buckets_cover_boundaries():
    from casmi.eval.candidates import BUCKET, window_buckets

    w = pl.DataFrame({"qid": [0, 1], "lo": [100.0049, 200.0], "hi": [100.0151, 200.001]})
    b = window_buckets(w)
    assert b.filter(pl.col("qid") == 0)["bucket"].to_list() == [int(100.0049 * BUCKET), int(100.0049 * BUCKET) + 1, int(100.0151 * BUCKET)]
    assert b.filter(pl.col("qid") == 1)["bucket"].to_list() == [int(200.0 * BUCKET)]
