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
    assert b.filter(pl.col("qid") == 0)["bucket"].to_list() == [int(100.0049 * BUCKET), int(100.0151 * BUCKET)]
    assert b.filter(pl.col("qid") == 1)["bucket"].to_list() == [int(200.0 * BUCKET)]


def test_eval_masses_give_exact_precursor_pools_measured_errors():
    import numpy as np

    from casmi.eval.candidates import eval_masses

    # np queries measured at +2 ppm; pub queries recorded at the exact mass.
    mass = [300.0, 400.0, 500.0, 600.0]
    meta = pl.DataFrame({"adduct": "[M+H]+", "precursor_mz": [300.0 * (1 + 2e-6) + 1.007276, 400.0 * (1 + 2e-6) + 1.007276,
                                                               500.0 + 1.007276, 600.0 + 1.007276]})
    queries = pl.DataFrame({"qid": [0, 1, 2, 3], "pool": ["np", "np", "pub", "pub"], "mass": mass,
                            "spectra": [[0], [1], [2], [3]]})
    m = eval_masses(queries, meta).sort("qid")
    ppm = (m["query_mass"].to_numpy() - np.array(mass)) / np.array(mass) * 1e6
    assert np.allclose(ppm, 2.0, atol=0.01)  # np kept as measured, pub drawn from np's errors
