import json
from argparse import Namespace

import numpy as np
import polars as pl
import pytest

from casmi.studies import chimera_readout_parity as p


def metrics(shift=None):
    old = np.arange(96, dtype=float)
    new = old.copy() if shift is None else old + shift
    return p.ll_metrics(pl.DataFrame({"fwd_ll": old, "current_ll": new,
        "sd_q": np.ones(96), "fwd_explained": old / 100,
        "current_explained": old / 100}))


def test_raw_offsets_and_tail_guards():
    assert p.decision(metrics(), True, 0) == "pass"
    shifted = metrics(np.full(96, .01))
    assert shifted["pearson"] > .99999
    assert p.decision(shifted, True, 0) == "fail-LL-envelope"
    shift = np.zeros(96)
    shift[0] = .1
    assert p.decision(metrics(shift), True, 0) == "fail-LL-envelope"
    shift[:6] = .02
    assert p.decision(metrics(shift), True, 0) == "fail-LL-envelope"
    assert p.decision(metrics(), False, 0) == "fail-physical-support"
    assert p.decision(metrics(), True, 1) == "density-warning-needs-review"


def test_half_ulp_order_handles_signs_and_zero():
    a = np.array([-2, -1, 0, 1, 2], dtype=np.float16)
    b = np.nextafter(a, np.float16(np.inf))
    np.testing.assert_array_equal(p.ulp_distance(a, b), np.ones(5))
    assert p.ulp_distance(np.float16(-0.), np.float16(0.)) == 0
    assert (p.half_step(a) > 0).all()


def test_selection_uses_full_query_sd_and_ignores_truth():
    rows, queries, layout = [], [], []
    for pool_index, pool in enumerate(("np", "pub", "e180")):
        for j in range(3):
            qid = pool_index * 3 + j
            queries.append({"qid": qid, "pool": pool, "cls": "C3", "truth": "unused"})
            for k in range(5):
                rows.append({"qid": qid, "ik14": f"{qid}-{k}", "formula": "A" if k < 4 else "B",
                             "fwd_ll": 0. if j == 2 else float(k if k < 4 else 100), "fwd_explained": .5})
                layout.append({"qid": qid, "ik14": f"{qid}-{k}", "peak_off": 0, "n_peaks": 2})
    short, q, lay = pl.DataFrame(rows), pl.DataFrame(queries), pl.DataFrame(layout)
    selected, stats = p.select_reference(short, q, lay, per_pool=1, per_query=4)
    assert selected.height == 12 and selected["qid"].n_unique() == 3
    assert stats["excluded_zero_SD_queries"] == 3
    assert selected["formula"].to_list() == ["A"] * 12
    np.testing.assert_allclose(selected["sd_q"], np.std([0, 1, 2, 3, 100], ddof=1))
    shifted, _ = p.select_reference(short.with_columns(pl.col("fwd_ll") + 20), q, lay, 1, 4)
    assert selected.select(p.KEYS).equals(shifted.select(p.KEYS))


@pytest.mark.parametrize("mutation,status", [("none", "pass"), ("support", "fail-physical-support"),
                                              ("offset", "fail-LL-envelope")])
def test_compare_artifact_gate(tmp_path, mutation, status):
    out, dump, peaks = (tmp_path / name for name in ("calibration", "dump", "old"))
    out.mkdir()
    (dump / "peaks").mkdir(parents=True)
    peaks.mkdir()
    keys = {"qid": [0] * 4, "ik14": [str(i) for i in range(4)]}
    reference = pl.DataFrame({**keys, "formula": ["A"] * 4, "pool": ["np"] * 4,
        "fwd_ll": [0., 1., 2., 3.], "fwd_explained": [.1, .2, .3, .4],
        "sd_q": [1.] * 4, "peak_off": [0, 2, 4, 6], "n_peaks": [2] * 4})
    reference.write_parquet(out / "reference.parquet")
    pl.DataFrame({**keys, "smiles": ["C"] * 4}).write_parquet(out / "augmented_candidates.parquet")
    pl.DataFrame({**keys, "fwd_ll": np.arange(4.) + (.01 if mutation == "offset" else 0),
                  "fwd_explained": [.1, .2, .3, .4]}).write_parquet(dump / "peaks/scores.parquet")
    reference.select(*p.KEYS, "peak_off", "n_peaks").write_parquet(dump / "peaks/cands.parquet")
    density = np.array([1., -np.inf] * 4, np.float16)
    np.save(peaks / "dens.npy", density)
    reference.select(*p.KEYS, "peak_off", "n_peaks").write_parquet(peaks / "cands.parquet")
    prepared = {"complete": True, "limits": p.LIMITS,
                "bindings": p.bind([peaks / "dens.npy", peaks / "cands.parquet"]),
                "outputs": p.bind([out / "reference.parquet", out / "augmented_candidates.parquet"])}
    (out / "prepare.json").write_text(json.dumps(prepared))
    if mutation == "support":
        density[1] = 0
    np.save(dump / "peaks/dens.npy", density)
    dumped = {"complete": True, "bindings": p.bind([out / "augmented_candidates.parquet"]),
              "outputs": p.bind(dump / "peaks" / n for n in ("scores.parquet", "cands.parquet", "dens.npy"))}
    (dump / "dump.json").write_text(json.dumps(dumped))
    args = Namespace(out=out, dump=dump, peaks=peaks)
    if status == "pass":
        p.compare(args)
    else:
        with pytest.raises(SystemExit):
            p.compare(args)
    assert json.loads((out / "comparison.json").read_text())["status"] == status
