"""Synthetic acquisition contract of the frozen 37178 reader. No archive or model access."""

import numpy as np
import polars as pl

from casmi.chem import PROTON
from scripts.discovery import assembly_rank as worker
from scripts.discovery.assembly_union import pad


def scans(*rows):
    return pl.DataFrame(
        rows,
        schema=["molecule_id", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"],
        orient="row",
    ).with_row_index("spectrum_id")


def path(mass):
    return np.array([(mass * 1_000_000) << 8], dtype=np.int64)


def test_adduct_is_only_a_sign_and_unrecognized_names_default_positive():
    # Even the unrecognized adduct contributes its own precursor's loss.
    sample = scans(
        ("a", 137.0, "[M+Na]+", [40.0], [1.0]),
        ("a", 145.0, "[M+2H]2+", [41.0], [1.0]),
        ("a", 153.0, "[M-2H]2-", [42.0], [1.0]),
        ("a", 180.0, "unrecognized-", [50.0], [1.0]),
    )
    mz, w, kind, off = worker.measurements(sample)
    np.testing.assert_allclose(mz, [40 - PROTON, 41 - PROTON, 42 + PROTON, 50 - PROTON, 97, 104, 111, 130])
    np.testing.assert_array_equal(w, np.ones(8))
    np.testing.assert_array_equal(kind, np.repeat([0, 1], 4))
    assert off[-1] == 8
    for a, b in zip((mz, w, kind, off), worker.measurements(sample.reverse()), strict=True):
        np.testing.assert_array_equal(a, b)


def test_witness_multiplicity_survives_per_scan_normalization():
    # One repeated direct fragment, three different losses. The middle scan's
    # cofragment lowers its normalized witness weight. Absolute scale cancels.
    x = 45 + PROTON
    sample = scans(
        ("a", 200.0, "[M+H]+", [x], [0.01]),
        ("a", 220.0, "[M+H]+", [x, 90.0], [0.25, 1.0]),
        ("a", 240.0, "[M+H]+", [x], [1.0]),
    )
    observed = worker.measurements(sample)
    features = np.sinh(worker.features(path(45), observed))
    np.testing.assert_allclose(features[:4], [3, 2.5, 2.25, 1])
    assert not features[10:40].any()
    # Additional identical measurements contribute again. Duplicate candidate
    # cuts explaining the same observation still count just once.
    extra = worker.measurements(pl.concat([sample, sample.head(1)]))
    assert np.isclose(np.sinh(worker.features(path(45), extra)[0]), 4)
    np.testing.assert_array_equal(
        worker.features(np.repeat(path(45), 2), observed)[:40], worker.features(path(45), observed)[:40]
    )


def test_worker_keeps_interleaved_scans_local_and_empty_owners_on_axis(tmp_path):
    sample = scans(
        ("a", 140.0, "[M+H]+", [65 + PROTON], [1.0]),
        ("b", 145.0, "[M-H]-", [65 - PROTON], [1.0]),
        ("c", 140.0, "[M+H]+", [12.0, 85.0, 138.5], [1.0, 0.0, 1.0]),
        ("a", 180.0, "unknown", [45 + PROTON], [1.0]),
        ("a", 160.0, "[M-H]-", [45 - PROTON], [1.0]),
    )
    ballot = [["x"], ["y"], [], []]
    offers = dict(molecule_id=["a", "b", "c"])
    for role, names in zip(worker.ROLES, ballot, strict=True):
        offers[role] = [pad(names)] * 3
    pl.DataFrame(offers).write_ipc(tmp_path / "offers.arrow")
    sample.write_ipc(tmp_path / "test.arrow")
    pl.DataFrame(
        dict(smiles=["x", "y"], code=[b"x", b"y"], paths=[path(45).tobytes(), path(65).tobytes()])
    ).write_ipc(tmp_path / "graphs.arrow")
    weights = np.zeros(worker.N_FEATURES)
    weights[0] = 1
    np.save(tmp_path / "weights.npy", weights)
    worker.issue(tmp_path)
    reply = pl.read_ipc(tmp_path / "reply.arrow")
    assert reply["molecule_id"].to_list() == ["a", "b", "c"]
    for row, counts in zip(reply.iter_rows(named=True), [[2, 1], [0, 1], [0, 0]], strict=True):
        actual = dict(zip(row["proposals"], row["physical_score"], strict=True))
        odds = np.arcsinh(counts)
        np.testing.assert_allclose([actual["x"], actual["y"]], odds - odds.mean())
    assert reply["joint"][0][0] == "x" and reply["joint"][1][0] == "y"
    assert reply["joint"][2].equals(reply["graph"][2])


def test_equal_mass_stable_sort_can_break_a_numerical_tie_in_input_order():
    # Both fragments have the same intensity multiset. Exact mass ties retain
    # acquisition order, so summation is equivalent only to roundoff. This
    # witness documents why the signed order matters to the frozen worker.
    small = float(np.float32(0.004))
    sample = scans(
        *[
            ("a", 230.0, "[M+H]+", [45 + PROTON, 65 + PROTON, 105.0], [a, b, 1.0])
            for a, b in [(1.0, small), (small, small), (small, small), (small, 1.0)]
        ]
    )
    weights = np.zeros(worker.N_FEATURES)
    weights[1] = 1
    graphs = {"x": (b"x", path(45).tobytes()), "y": (b"y", path(65).tobytes())}
    a, b = [
        worker.predict([["x"], ["y"], [], []], worker.measurements(frame), weights, graphs)
        for frame in (sample, sample.reverse())
    ]
    assert a["graph"] == b["graph"]
    np.testing.assert_allclose(a["physical_score"], b["physical_score"], atol=1e-14, rtol=0)
    assert a["joint"][0] != b["joint"][0]
