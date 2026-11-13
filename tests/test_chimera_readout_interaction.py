import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.studies import chimera_readout_interaction as report


def queries():
    return pl.DataFrame({"qid": list(range(8)), "pool": ["np", "np", "pub", "pub", "pub", "pub", "e180", "e180"],
                         "cls": ["C1", "C1", "C2", "C2", "C3", "C3", "C3", "C3"],
                         "wh": [.1, .1, .15, .15, .25, .25, 0., 0.], "nbin": ["novel"] * 8})


def test_joint_query_pairing_cancels_correlated_noisy_operands_exactly():
    q = queries()
    x = np.array([1., .1, .5, .2, .05, .9, .2, .7])
    z = np.zeros(8)
    # Each separate pool increment is uncertain. Their paired difference is zero.
    separate = report.joint_readout(q, x)
    assert separate["headline"]["delta_ci90"][1] > separate["headline"]["delta_ci90"][0]
    d = report.interaction(x, z, x.copy(), z)
    paired = report.joint_readout(q, d)
    assert paired["headline"]["delta_ci90"] == [0., 0.]
    assert paired["lb_mix"]["delta_ci90"] == [0., 0.]
    assert all(c["delta_ci90"] == [0., 0.] for c in paired["cells"].values())


def test_nontrivial_joint_interval_matches_explicit_shared_indices_and_sign():
    q = queries()
    rt = np.array([.8, .2, .7, .4, .9, .1, .8, .2])
    rc = np.array([.3, .1, .2, .3, .2, .1, .2, .1])
    nt = np.array([.5, .1, .4, .2, .6, .2, .4, .1])
    nc = np.array([.2, .1, .1, .1, .3, .1, .1, .1])
    delta = report.interaction(rt, rc, nt, nc)
    result = report.joint_readout(q, delta)
    rng, boots = np.random.default_rng(0), np.zeros(2000)
    wh = q["wh"].to_numpy()
    cells = (q["pool"] + "/" + q["cls"]).to_numpy()
    for cell in sorted(set(cells)):
        ix = np.flatnonzero((cells == cell) & (wh > 0))
        if not len(ix):
            continue
        draw = ix[rng.integers(0, len(ix), (2000, len(ix)))]
        paired_operands = (rt[draw] - rc[draw]) - (nt[draw] - nc[draw])
        boots += (wh[draw] * paired_operands).sum(1) / wh[draw].sum(1) * wh[ix].sum()
    assert result["headline"]["delta"] == pytest.approx(wh @ delta)
    assert result["headline"]["delta_ci90"] == pytest.approx(np.quantile(boots, [.05, .95]))
    assert "ref_headline" not in result and "ref" not in result["headline"]
    assert result["cells"]["e180/C3"]["headline_contribution"] == 0
    assert result["cells"]["e180/C3"]["delta"] == pytest.approx(delta[-2:].mean())
    assert "unweighted" in result["cells"]["e180/C3"]["statistic"]


def test_signed_contrast_can_exceed_rr_range_but_operands_cannot():
    delta = report.interaction([1., 0.], [0., 1.], [0., 1.], [1., 0.])
    np.testing.assert_array_equal(delta, [2., -2.])
    for bad in ([np.nan, 0.], [1.1, 0.], [-.1, 0.], [[.1], [.2]]):
        with pytest.raises(ValueError, match="aligned finite"):
            report.interaction(bad, [0., 0.], [0., 0.], [0., 0.])
    with pytest.raises(ValueError, match="query order"):
        report.joint_readout(queries(), delta)


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    q = queries()
    monkeypatch.setattr(report, "query_table", lambda: q)
    for field in ("QUERIES", "FOLDS"):
        path = tmp_path / f"{field}.parquet"
        path.write_bytes(field.encode())
        monkeypatch.setattr(report, field, path)
    out = []
    for restored in (True, False):
        protocols, fit_paths = {}, []
        for protocol in ("full", "route_free"):
            ranks = {}
            for arm in ("control", "treatment"):
                tag = report.core.fit_tag(arm, protocol, restored)
                oof, receipt = tmp_path / f"{tag}_oof_0.03.npy", tmp_path / f"{tag}_paired.json"
                ranks[arm] = np.linspace(.1, .5, 8) + (0.1 if arm == "treatment" else 0.) * (2 if restored else 1)
                np.save(oof, ranks[arm])
                receipt.write_text(json.dumps({"arm": arm, "protocol": protocol, "restored_readout": restored,
                    "bindings": report.sidecar.bind([report.QUERIES, report.FOLDS]),
                    "outputs": report.sidecar.bind([oof])}))
                fit_paths.append(receipt)
            delta = float(q["wh"].to_numpy() @ (ranks["treatment"] - ranks["control"]))
            item = {"nboot": 2000, "delta": delta, "delta_ci90": [delta, delta],
                    "lb_mix": {"delta": delta, "delta_ci90": [delta, delta]},
                    "cells": {c: {"delta_ci90": [delta, delta]} for c in report.sidecar.CELLS}}
            protocols[protocol] = {key: item for key in report.sidecar.COMPARISONS}
        path = tmp_path / f"report_{restored}.json"
        path.write_text(json.dumps({"restored_readout": restored, "protocols": protocols,
                                    "bindings": report.sidecar.bind(fit_paths)}))
        out.append(path)
    return out


def test_complete_saved_eight_fit_report_is_additive_and_source_bound(artifacts):
    before = report.sidecar.bind(artifacts)
    result = report.build(*artifacts)
    for protocol in result["protocols"].values():
        assert protocol["headline"]["delta"] == pytest.approx(.1)
        assert protocol["nboot"] == 2000
        assert "MRR" not in protocol["statistic"]
    report.sidecar.verify(before)
    report.sidecar.verify(result["bindings"])


@pytest.mark.parametrize("corruption", ["array", "protocol", "weights", "report_increment"])
def test_stale_or_misaligned_saved_operands_are_rejected(artifacts, corruption):
    path = artifacts[0]
    record = json.loads(path.read_text())
    receipt_path = next(iter(record["bindings"]))
    receipt = json.loads(Path(receipt_path).read_text())
    if corruption == "array":
        np.save(next(iter(receipt["outputs"])), np.zeros(8))
    elif corruption == "weights":
        report.QUERIES.write_bytes(b"changed weights")
    elif corruption == "report_increment":
        record["protocols"]["full"]["generator_increment"]["delta"] += .1
        path.write_text(json.dumps(record))
    else:
        receipt["protocol"] = "route_free"
        with open(receipt_path, "w") as stream:
            json.dump(receipt, stream)
        record["bindings"].update(report.sidecar.bind([report.Path(receipt_path)]))
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        report.build(*artifacts)
