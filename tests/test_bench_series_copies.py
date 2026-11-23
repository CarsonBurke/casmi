import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.bench.series_copies import _contained_cosine, audit, build
from scripts.mirror.eval_copies import _overlap


def _store(masses, intensities, precursors, modes):
    return SimpleNamespace(
        mz=np.concatenate(masses),
        intensity=np.concatenate(intensities).astype(np.float32),
        peak_off=np.concatenate(([0], np.cumsum([len(mass) for mass in masses]))),
        precursor_mz=np.array(precursors),
        meta=pl.DataFrame({"mode": modes}),
    )


def test_containment_preserves_c1_cosine_and_checks_smaller_either_way():
    common = np.arange(10.0, 18.0)
    store = _store(
        [
            common,
            np.r_[9.0, common + 0.0002, 18.0],
            np.r_[9.0, common + 0.0002, 18.0],
            np.r_[9.0, common[1:]],
            common[:-1],
        ],
        [np.ones(8), np.r_[0.1, np.ones(8), 0.1], np.r_[4.0, np.ones(8), 0.1], np.ones(8), np.ones(7)],
        [20.0] * 5,
        ["positive"] * 5,
    )
    args = store.mz, store.intensity, store.peak_off
    a, b = np.array([0, 1, 0, 0, 4]), np.array([1, 0, 2, 3, 0])
    fraction, _, cosine = _overlap(a, b, *args, 0.001)
    actual = np.array([_contained_cosine(i, j, *args) for i, j in zip(a, b, strict=True)])
    np.testing.assert_allclose(actual, np.where((fraction == 1) & (a != 4), cosine, 0))
    assert actual[0] >= 0.99 and actual[2] < 0.99


def test_audit_respects_precursor_mode_and_existing_guard(monkeypatch):
    monkeypatch.setattr("scripts.bench.series_copies.WINDOW_CHECKS", 1)
    same = np.arange(10.0, 18.0)
    distinct = same + 100
    store = _store(
        [same, distinct, same, same, same, same, distinct],
        [np.ones(8)] * 7,
        [20.0, 120.0, 21.5, 21.501, 20.0, 20.0, 120.0],
        ["positive", "positive", "positive", "positive", "negative", "positive", "positive"],
    )
    result, counts = audit(store, np.array([0, 1]), np.array([False, False, True, True, True, False, True]))
    assert result.select("query_row", "reference_row").rows() == [(0, 2), (1, 6)]
    assert counts == {"audited_query_scans": 2, "eligible_reference_scans": 4, "window_pairs": 2}


@pytest.mark.parametrize("joint", [False, True])
def test_build_binds_copy_witnesses_and_adds_sparse_neighbours(tmp_path, monkeypatch, joint):
    ref = tmp_path / "library/spectra_store"
    split, bound, out = (tmp_path / name for name in ("split", "bound", "out"))
    for path in (ref, split, bound, out):
        path.mkdir(parents=True)
    common = np.arange(10.0, 18.0)
    store = _store([common, common, common], [np.ones(8)] * 3, [20.0, 21.0, 22.0], ["positive"] * 3)
    for name in ("mz", "intensity", "peak_off"):
        np.save(ref / f"{name}.npy", getattr(store, name))
    store.meta.with_columns(
        spec_id=pl.Series([101, 202, 303]),
        mol_id=pl.Series([9, 8, 7]),
        precursor_mz=pl.Series(store.precursor_mz),
    ).write_parquet(ref / "meta.parquet")
    pl.DataFrame({"qid": [12], "mol_id": [9]}).write_parquet(split / "queries.parquet")
    first = pl.DataFrame({"spectrum_row": [0], "spec_id": [101], "mol_id": [9]})
    first.write_parquet(split / "scans.parquet")
    sparse = bound / ("held-reference-scans.parquet" if joint else "held-reference-scans-n1.parquet")
    first.write_parquet(sparse)
    split_sig = split / "manifest.json"
    split_sig.write_text(
        json.dumps({"outputs": {p.name: receipt.file_digest(p) for p in split.glob("*.parquet")}})
    )
    split_digest = receipt.file_digest(split_sig)
    guard = {"outputs": {sparse.name: receipt.file_digest(sparse)}}
    if joint:
        guard |= {
            "panels": {str(split): split_digest},
            "reference": receipt.file_digest(ref / "meta.parquet"),
        }
    else:
        guard["split"] = split_digest
    binding = bound / "manifest.json"
    binding.write_text(json.dumps(guard))
    pairs = {
        "a": np.array([1]),
        "b": np.array([2]),
        "dmz": np.array([0.0]),
        "icos": np.array([1.0]),
        "n": np.array([8]),
        "dprec": np.array([1.0]),
        "same_mode": np.array([True]),
    }
    monkeypatch.setattr(
        "scripts.bench.series_copies.Mirrors.open", lambda *_: SimpleNamespace(pairs=lambda: pairs)
    )

    counts = build(tmp_path, split, bound, None, joint=joint)
    assert counts["window_pairs"] == 1
    assert not list(out.iterdir())

    report = build(tmp_path, split, bound, out, joint=joint)
    assert all(report[key] == item for key, item in counts.items())
    witnesses = pl.read_parquet(out / "witnesses.parquet")
    assert witnesses.select("qid", "query_spec_id", "reference_spec_id").rows() == [(12, 101, 202)]
    assert pl.read_parquet(out / "extra-reference-scans.parquet").select("spectrum_row", "direct").rows() == [
        (1, True),
        (2, False),
    ]
    assert (report["direct_rows"], report["additional_n1_rows"]) == (1, 1)

    if joint:
        binding.write_text(json.dumps(guard | {"panels": {}}))
        with pytest.raises(ValueError, match="shared guard does not bind this panel"):
            build(tmp_path, split, bound, None, joint=joint)
        binding.write_text(json.dumps(guard | {"reference": {}}))
        with pytest.raises(ValueError, match="shared guard binds different served reference metadata"):
            build(tmp_path, split, bound, None, joint=joint)
