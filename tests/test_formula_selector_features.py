import json
from threading import get_ident

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.chem import formula_vector, parse_formula
from casmi.specworld import formula_selector
from scripts.specworld import formula_selector_features as features


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    pl.DataFrame({"precursor_mz": [100., 97., None], "adduct": ["[M+H]+", None, "[M-H]-"],
                  "mode": ["positive", "negative", "negative"], "high_res": [True, False, None],
                  "mol_id": [31, 31, 40]}).write_parquet(raw / "meta.parquet")
    np.save(raw / "peak_off.npy", np.array([0, 2, 3, 5], dtype=np.int64))
    np.save(raw / "mz.npy", np.array([10., 20., 31., 40., 50.]))
    np.save(raw / "intensity.npy", np.array([1., 4., 9., 16., 25.]))
    lane = "w1-legacy-mass"
    queries = tmp_path / lane / "queries.parquet"
    queries.parent.mkdir()
    pl.DataFrame({"qid": [40, 31], "bag_id": [400, 310], "spectra": [[2], [1, 0]],
                  "query_mass": [None, 99.], "truth_formula": ["H2", "CH4"]}).write_parquet(queries)
    role = tmp_path / "manifest.json"
    receipt.write(role, {"format": features.SCORE_FORMAT, "panels": {lane: {
        "raw_store": str(raw), "physical": {name: receipt.raw_file_identity(raw / name)
                                            for name in features.PHYSICAL_FILES},
        "outputs": {"queries.parquet": receipt.file_digest(queries)}, "counts": {"queries": 2},
    }}})

    index = tmp_path / "index"
    index.mkdir()
    receipt.write(index / "meta.json", {})
    np.save(index / "group_mass.npy", np.array([10., 20.]))
    np.save(index / "group_formula.npy", np.asarray([formula_vector(parse_formula(x)) for x in ("C", "CH")]))
    archive = tmp_path / "stock.json"
    receipt.write(archive, {"inputs": {key: receipt.file_digest(index / name)
                                      for key, name in features.INDEX_FILES.items()}})
    monkeypatch.setattr(features, "STOCK_FEATURE_SHA", receipt.file_digest(archive)["sha256"])
    return {"queries": queries, "queries_sha256": receipt.file_digest(queries)["sha256"],
            "role_receipt": role, "role_sha256": receipt.file_digest(role)["sha256"],
            "lane": lane, "index": index, "stock_archive": archive, "out": tmp_path / "out"}


def test_sealed_features_preserve_scan_order_and_null_mass(inputs, monkeypatch):
    feature_names = formula_selector.FEATURE_NAMES

    class Scorer:
        def __init__(self, masses, formulas, *, ppm):
            assert masses.tolist() == [10., 20.]
            assert formulas.shape == (2, 16)
            assert ppm == 20.

        def score(self, scans, *, neutral_mass):
            assert neutral_mass == 99.
            assert [(s.precursor_mz, s.adduct, s.polarity, s.high_res) for s in scans] == [
                (97., "", -1, False), (100., "[M+H]+", 1, True),
            ]
            assert scans[0].mz.tolist() == [31.]
            assert scans[1].intensity.tolist() == [1., 4.]
            values = np.zeros((2, len(feature_names)), np.float32)
            values[0, 0] = 10.
            values[1, 0] = 20.
            values[:, 3] = np.nan
            return np.array([1, 0], np.int64), values

    monkeypatch.setattr(formula_selector, "QueryScorer", Scorer)
    report = features.build(**inputs)
    assert report["format"] == features.FORMAT
    assert report["lane"] == "w1-legacy-mass"
    assert report["feature_scope"] == "label-free-deterministic"
    assert report["feature_names"] == list(feature_names)
    assert report["queries"] == 2 and report["scored_queries"] == 1 and report["rows"] == 2
    out = inputs["out"]
    roster = pl.read_parquet(out / "queries.parquet")
    assert roster.columns == ["qid", "spectra", "bag_id", "query_mass"]
    assert roster["qid"].to_list() == [31, 40] and roster["query_mass"].to_list() == [99., None]
    scored = pl.read_parquet(out / "features.parquet")
    assert scored.select("qid", "formula", "abs_ppm").rows() == [(31, "C", 20.), (31, "CH", 10.)]
    assert scored[feature_names[3]].is_nan().all()
    assert report["outputs"]["features.parquet"] == receipt.file_digest(out / "features.parquet")


def test_changed_physical_sources_are_rejected(inputs, tmp_path):
    np.save(tmp_path / "raw/mz.npy", np.array([1.]))
    with pytest.raises(ValueError, match="physical source changed"):
        features.build(**inputs)
    assert not inputs["out"].exists()


def test_roster_must_match_both_explicit_digest_and_role(inputs):
    path = inputs["queries"]
    pl.read_parquet(path).with_columns(query_mass=pl.lit(1.)).write_parquet(path)
    inputs["queries_sha256"] = receipt.file_digest(path)["sha256"]
    with pytest.raises(ValueError, match="signed input changed"):
        features.build(**inputs)
    assert not inputs["out"].exists()


def test_raw_lanes_use_all_recorded_bags_despite_descriptive_center(inputs, tmp_path, monkeypatch):
    old_lane, raw_lane = inputs["lane"], "w1-raw"
    report = json.loads(inputs["role_receipt"].read_text())
    report["panels"][raw_lane] = report["panels"].pop(old_lane)
    receipt.write(inputs["role_receipt"], report)
    queries = tmp_path / raw_lane / "queries.parquet"
    queries.parent.mkdir()
    inputs["queries"].rename(queries)
    inputs.update(queries=queries, lane=raw_lane, role_sha256=receipt.file_digest(inputs["role_receipt"])["sha256"])

    class Scorer:
        def __init__(self, *_args, **_kwargs):
            self.seen = []

        def score(self, scans, *, neutral_mass):
            assert neutral_mass is None
            self.seen.append(len(scans))
            return np.array([0]), np.zeros((1, len(formula_selector.FEATURE_NAMES)), np.float32)

    monkeypatch.setattr(formula_selector, "QueryScorer", Scorer)
    report = features.build(**inputs)
    assert report["neutral_window"] == "measured_acquisitions"
    assert report["scored_queries"] == 2
    raw = features.RawScans(tmp_path / "raw", features.open_queries(queries, 2))
    sample, strata = features.profile_sample(features.open_queries(queries, 2), raw, 1)
    assert sample["qid"].to_list() == [31]
    assert sum(row["owners"] for row in strata) == 2
    assert sum(row["sampled"] for row in strata) == 1


def test_parallel_blocks_match_serial_order_and_use_worker_local_scorers():
    class Raw:
        def bag(self, ordinals, _scan_type):
            return ordinals

    class Scorer:
        def __init__(self):
            self.thread = get_ident()

        def score(self, scans, *, neutral_mass):
            assert neutral_mass is None
            assert get_ident() == self.thread
            return np.array([1, 0]), np.array([[scans[0]], [scans[0] + 1]], np.float32)

    qids = np.arange(178, dtype=np.int64)
    queries = pl.DataFrame({"qid": qids, "spectra": [[q] for q in qids.tolist()]})
    formulas = np.asarray([formula_vector(parse_formula(x)) for x in ("C", "CH")])
    args = queries, Raw(), None, Scorer, formulas, ("abs_ppm",)
    serial = pl.concat(features.feature_blocks(*args, override=False, workers=1))
    parallel = pl.concat(features.feature_blocks(*args, override=False, workers=4))
    assert parallel.equals(serial)
    assert parallel["qid"].to_list() == np.repeat(qids, 2).tolist()
