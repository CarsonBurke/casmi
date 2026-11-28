import json

import numpy as np
import polars as pl
import pytest

from casmi.aligned.pack import key_ids
from scripts.specworld.compare_locked_c3 import K, _eligible_target_audit, _paired, _read_draws, _tally


def test_frozen_attempt_count_and_exact_ordinal_are_verified(tmp_path):
    panel = pl.DataFrame({"owner": [17, 42]})
    data = pl.DataFrame({
        "qid": [17] * K + [42] * K, "split": ["full"] * (2 * K),
        "draw": list(range(K)) * 2,
        "key": ["AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA", *[""] * (K - 2), *[""] * K],
    })
    path = tmp_path / "draws.parquet"
    data.reverse().write_parquet(path)
    keys = _read_draws(path, "qid", "split", ["key"], panel)["full"]["key"]
    hits, valid, unique = _tally(keys, np.array(["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"]))
    assert hits.tolist() == [True, False]
    assert valid.tolist() == [2, 0]
    assert unique.tolist() == [1, 0]

    data.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(1).otherwise("draw").alias("draw")).write_parquet(path)
    with pytest.raises(ValueError, match="exact locked"):
        _read_draws(path, "qid", "split", ["key"], panel)


def test_paired_read_reports_direction_and_resamples_within_strata():
    baseline = np.array([False, False, True, True])
    control = np.array([True, True, True, False])
    rng = np.random.default_rng(6)
    paired = _paired(baseline, control, np.array(["a", "a", "b", "c"]), rng)
    assert paired["ar_only"] == 2 and paired["gen_v3_only"] == 1 and paired["both"] == 1
    assert paired["ar_minus_gen_v3"] == .25
    assert paired["paired_95_ci"] == [.25, .25]


def test_index_exposure_counts_union_over_measured_and_synthetic_targets(tmp_path):
    a, b, c = ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]
    keys = key_ids(pl.Series([a, b, c]))
    pack = tmp_path / "wpack2_p128_guarded"
    pack.mkdir()
    (pack / "fit_guard.json").write_text(json.dumps({"cohort_sha256": "guard"}))
    np.save(pack / "prior_key.npy", keys)
    np.save(pack / "m_key.npy", keys[1:])
    for version, mask in (("v4", [True, False, True]), ("v5", [True, False, False])):
        build = tmp_path / f"synth_{version}_clean"
        build.mkdir()
        np.save(build / "eligible.npy", np.array(mask))
        (build / "build.json").write_text(json.dumps({"ok": sum(mask), "pack_cohort_sha256": "guard"}))
    core = tmp_path / "core_edit_v2_clean"
    core.mkdir()
    np.save(core / "train_src_kind.npy", [0, 1, 1, 1])
    np.save(core / "train_src_row.npy", [0, 0, 1, 1])
    (core / "build.json").write_text(json.dumps({"cohort_sha256": "guard", "n_train_pairs": 4}))
    observed = _eligible_target_audit(tmp_path, pl.DataFrame({"key": [a, b]}), {})
    assert observed["v4"] == {"eligible_target_rows": 2, "locked_index_key_overlap": 1}
    assert observed["v5"] == {"eligible_target_rows": 1, "locked_index_key_overlap": 1}
    assert observed["core_decorator_v2"]["measured"]["locked_index_key_overlap"] == 1
    assert observed["core_decorator_v2"]["synthetic"]["locked_index_key_overlap"] == 2
    assert observed["core_decorator_v2"]["locked_index_key_overlap"] == 2
