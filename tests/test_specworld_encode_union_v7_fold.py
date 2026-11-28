import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from scripts.frag_physics.roster import Inputs
from scripts.specworld import encode_union_v7_fold as encoder
from scripts.specworld.encode_union_v7_fold import (
    BITS,
    CANDIDATE_L2_SCALE,
    MODEL_FORMAT,
    SCANS,
    WRONG_WEIGHTS,
    _check_wrong_weights,
    _checkpoint,
    _compact_bank,
    _observed_inputs,
    _read_part,
    _write_part,
    issue_lanes,
    part_plan,
    partner_positions,
    recipient_views,
)
from scripts.specworld.pack_substructure_v2 import PEAKS


def _ranks(qid, formula, rank, posterior):
    return pl.DataFrame({"qid": qid, "formula": formula, "rank": rank, "posterior": posterior},
                        schema={"qid": pl.Int64, "formula": pl.String, "rank": pl.UInt32, "posterior": pl.Float64})


def test_prefix_and_parts_keep_complete_queries_and_missing_roles():
    queries = pl.DataFrame({"qid": [4, 8, 13, 22]})
    ranks = _ranks([22, 8, 8], ["CH4", "H2O", "H3N"], [1, 2, 1], [.9, .2, .5])
    lanes = issue_lanes(queries, ranks)
    assert lanes.select("qid", "formula", "formula_rank").rows() == [(8, "H3N", 1), (8, "H2O", 2), (22, "CH4", 1)]
    positions, parts = part_plan(queries, lanes, 1)
    assert positions.tolist() == [1, 1, 3]
    assert parts == [(0, 1, 0, 0), (1, 2, 0, 2), (2, 3, 2, 2), (3, 4, 2, 3)]


@pytest.mark.parametrize("rank,posterior", [([1, 3], [.6, .3]), ([1, 2], [.2, .3]), ([1, 2], [.7, .6])])
def test_prefix_rejects_invalid_ranks_or_probability_mass(rank, posterior):
    with pytest.raises(ValueError, match="invalid frozen formula prefix"):
        issue_lanes(pl.DataFrame({"qid": [4]}), _ranks([4, 4], ["CH4", "H3N"], rank, posterior))


def test_top_three_validates_the_signed_tail_and_preserves_full_window_probabilities():
    queries = pl.DataFrame({"qid": [4, 8, 13]})
    ranks = _ranks([8, 4, 4, 4, 4, 4], ["CH4", "H5N", "H2O", "N2", "CH4", "H3N"],
                   [1, 5, 2, 4, 1, 3], [.6, .02, .19, .07, .3, .11])
    full = issue_lanes(queries, ranks)
    limited = issue_lanes(queries, ranks, formula_limit=3)
    assert limited.equals(full.filter(pl.col("formula_rank") <= 3))
    assert limited["formula_posterior"].to_list() == [.3, .19, .11, .6]
    invalid = ranks.with_columns(pl.when(pl.col("rank") == 5).then(.12).otherwise(pl.col("posterior"))
                                .alias("posterior"))
    with pytest.raises(ValueError, match="invalid frozen formula prefix"):
        issue_lanes(queries, invalid, formula_limit=3)


def test_training_lanes_bind_truth_formula_to_exact_family_fold(tmp_path, monkeypatch):
    from scripts.specworld.union_family_routes import FORMAT

    routes = tmp_path / "routes"
    corpus = tmp_path / "corpus"
    routes.mkdir()
    corpus.mkdir()
    monkeypatch.setattr(encoder, "V4_CORPUS", corpus)
    route_keys = routes / "keys.parquet"
    pl.DataFrame({"qid": [8, 2, 4], "fold": [0, 0, 1]}).write_parquet(route_keys)
    route = routes / "manifest.json"
    receipt.write(route, {"format": FORMAT, "overlap": {"family": 0}, "inherited_v4_overlap": {"copies": 0},
                          "outputs": {"keys.parquet": receipt.file_digest(route_keys)}})
    members = corpus / "members.parquet"
    pl.DataFrame({"mol_id": [2, 4, 8], "formula": ["CH4", "H2O", "H3N"]}).write_parquet(members)
    stamp = corpus / "manifest.json"
    receipt.write(stamp, {"outputs": {"members.parquet": receipt.file_digest(members)}})
    role = {"inputs": {str(route): receipt.file_digest(route)}, "binding": receipt.file_digest(stamp)}
    qids = pl.DataFrame({"qid": [2, 8]})
    assert encoder.training_lanes(qids, routes, 0, role, Inputs()).rows() == [
        (2, "CH4", 1, 1.0), (8, "H3N", 1, 1.0),
    ]
    with pytest.raises(ValueError, match="exactly the signed V4 fold"):
        encoder.training_lanes(qids, routes, 1, role, Inputs())


def test_recipient_views_match_exact_physical_order_and_guard_donor_owners():
    q = pl.DataFrame({"qid": [10, 20], "spectra": [[100, 101], [200]]})
    scan = np.array([-1, 71, 100, 101, 200, 354])
    owner = np.array([-1, 0, 1, 1, 2, 3])
    view = np.zeros((4, SCANS), dtype=np.int32)
    view[:, 0] = [1, 2, 4, 5]
    view[1, 1] = 3
    donor = np.zeros((4, 8), dtype=np.int32)
    donor[1, 0] = 1
    donor[2, 1] = 5
    actual, context = recipient_views(q, scan, view, donor, np.array([0, 3]), owner)
    np.testing.assert_array_equal(actual, view[[1, 2]])
    np.testing.assert_array_equal(context, donor[[1, 2]])
    changed = q.with_columns(spectra=pl.Series([[101, 100], [200]]))
    with pytest.raises(ValueError, match="exact checked V7 first view"):
        recipient_views(changed, scan, view, donor, np.array([0, 3]), owner)
    donor[2, 1] = 3
    with pytest.raises(ValueError, match="cross"):
        recipient_views(q, scan, view, donor, np.array([0, 3]), owner)


def test_part_resume_checks_only_the_exact_lane_order_and_weights(tmp_path):
    lanes = issue_lanes(pl.DataFrame({"qid": [1, 2]}), _ranks([1, 2], ["CH4", "H2O"], [1, 1], [.9, .8]))
    weights = np.ones((len(lanes), BITS), dtype=np.float32)
    part = tmp_path / "000000"
    plan = {"number": 0, "query_start": 0, "query_stop": 2, "lane_start": 0, "lane_stop": 2}
    record = _write_part(part, plan, lanes, weights)
    assert record == _read_part(part, plan, lanes)
    with pytest.raises(ValueError, match="lane ordering"):
        _read_part(part, plan, lanes.reverse())
    np.save(part / "query-weights.npy", weights + 1)
    with pytest.raises(ValueError, match="corrupt"):
        _read_part(part, plan, lanes)


def test_paired_roster_checks_an_involutive_same_fold_permutation():
    queries = pl.DataFrame({"qid": [10, 20, 40]})
    swaps = queries.with_columns(swap_qid=pl.Series([40, None, 10]))
    assert partner_positions(queries, swaps).tolist() == [2, -1, 0]
    with pytest.raises(ValueError, match="reciprocal"):
        partner_positions(queries, swaps.with_columns(swap_qid=pl.Series([40, None, 20])))
    with pytest.raises(ValueError, match="reciprocal"):
        partner_positions(queries, swaps.with_columns(swap_qid=pl.Series([400, None, 10])))


def test_wrong_bank_keeps_recipient_metadata_and_uses_partner_peaks_and_donors(tmp_path):
    views = np.zeros((2, SCANS), np.int32)
    views[:, 0] = [1, 2]
    donors = np.zeros((2, 8), np.int32)
    donors[:, 0] = [3, 4]
    arrays = {
        "mz": np.broadcast_to(np.array([0., 101., 102., 103., 104.], np.float32)[:, None], (5, PEAKS)),
        "weight": np.broadcast_to(np.array([0, 1, 1, 1, 1], np.float16)[:, None], (5, PEAKS)),
        "adduct": np.array([-1, 1, 2, 3, 4], np.int16),
        "pmz": np.array([0., 200., 210., 220., 230.], np.float32),
        "ce": np.broadcast_to(np.array([np.nan, 30, 35, 40, 45], np.float32)[:, None], (5, 3)),
        "polarity": np.array([0, 1, -1, 1, -1], np.int8),
        "target": np.zeros((4, BITS // 8 - 1), np.uint8),
        "extra": np.array([[0], [0], [0], [128]], np.uint8),
    }
    files = {name: tmp_path / f"{name}.npy" for name in arrays}
    for name, path in files.items():
        np.save(path, arrays[name])
    bank, view, donor = _compact_bank(np.array([-1, 0, 1, 2, 3]), views, donors, files, torch.device("cpu"))
    spec, bits = _observed_inputs(bank, view, view.flip(0), donor.flip(0))
    assert spec.peak_mz[:, 0].tolist() == [102, 101]
    assert spec.analog_peak_mz[:, 0, 0].tolist() == [104, 103]
    assert spec.scan_pmz[:, 0].tolist() == [200, 210]
    assert spec.scan_adduct[:, 0].tolist() == [1, 2]
    assert spec.scan_polarity[:, 0].tolist() == [1, -1]
    assert spec.scan_ce[:, 0, 0].tolist() == [30, 35]
    assert bits[:, 0, -8].tolist() == [1, 0]


def test_paired_resume_seals_separate_wrong_residual_bytes(tmp_path):
    lanes = issue_lanes(pl.DataFrame({"qid": [1, 2]}), _ranks([1, 2], ["CH4", "H2O"], [1, 1], [.9, .8]))
    weights = np.ones((len(lanes), BITS), dtype=np.float32)
    wrong = weights.copy()
    wrong[1] = np.nan
    _check_wrong_weights(wrong, np.array([True, False]))
    with pytest.raises(ValueError, match="partner support"):
        _check_wrong_weights(wrong, np.array([True, True]))
    path = tmp_path / "000000"
    plan = {"number": 0}
    result = _write_part(path, plan, lanes, weights, wrong)
    assert WRONG_WEIGHTS in result["outputs"]
    assert result == _read_part(path, plan, lanes, paired=True)
    with pytest.raises(ValueError, match="output schema"):
        _read_part(path, plan, lanes)


def test_profile_scores_only_named_parts_with_the_full_bank_and_no_fold_seal(tmp_path, monkeypatch):
    monkeypatch.setenv("MLQ_JOB_ID", "fixture")
    monkeypatch.setattr("casmi.cuda_graph.use_blocking_sync", lambda: None)
    monkeypatch.setattr(encoder, "part_plan", lambda queries, lanes: part_plan(queries, lanes, 1))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    queries = pl.DataFrame({"qid": [1, 2, 3, 4, 5]})
    ranks = _ranks([1, 1, 1, 1, 2, 3, 4], ["CH4", "H2O", "H3N", "N2", "CH4", "CH4", "CH4"],
                   [1, 2, 3, 4, 1, 1, 1], [.4, .3, .1, .01, .9, .8, .7])
    partners = np.array([1, 0, -1, -1, -1])
    encoded = []

    def admit(*args, swap, formula_limit, training_routes):
        assert swap and formula_limit == 3 and training_routes is None
        lanes = issue_lanes(queries, ranks, formula_limit=formula_limit)
        visits = np.zeros((5, SCANS), dtype=np.int32)
        donors = np.zeros((5, 8), dtype=np.int32)
        return queries, lanes, (None, visits, donors, {}), None, partners, {"formula_limit": formula_limit}

    def compute(_owner, _views, _donors, _files, _lanes, positions, query_ids, _model, partner):
        assert query_ids.tolist() == [0, 1, 2, 3]

        def part(first, end, wrong=False):
            encoded.append((first, end, wrong))
            weights = np.ones((end - first, BITS), np.float32)
            if wrong:
                weights[partner[positions[first:end]] < 0] = np.nan
            return weights

        return part

    monkeypatch.setattr(encoder, "admit", admit)
    monkeypatch.setattr(encoder, "_encode_parts", compute)
    out = tmp_path / "encoder"
    got = encoder.encode(*(tmp_path for _ in range(8)), 0, out, swap=True, formula_limit=3, profile_parts=[3, 0])
    assert got["profile_parts"] == [0, 3]
    assert encoded == [(0, 3, False), (0, 3, True), (5, 6, False), (5, 6, True)]
    assert (out / "profile.json").exists() and not (out / "manifest.json").exists()
    assert len(got["parts"]) == 2
    assert all(part["profile"]["wrong_s"] is not None for part in got["parts"])
    with pytest.raises(ValueError, match="needs a part with formula lanes"):
        encoder.encode(*(tmp_path for _ in range(8)), 0, tmp_path / "empty", swap=True, formula_limit=3,
                       profile_parts=[4])


def test_checkpoint_binds_every_fresh_complement_ancestor(tmp_path):
    scope = {"manifest": {"sha256": "role"}, "excluded_fold": 1, "fit_owners": 193}
    pack = {"binding": {"corpus": {"sha256": "corpus"}}, "vocab": {"[M+H]+": 0}}
    previous = None
    for stage, epochs in (("v3", 4), ("v5", 4), ("v6", 4), ("v7", 6)):
        folder = tmp_path / "1" / stage
        folder.mkdir(parents=True)
        checkpoint = folder / "ema.pt"
        checkpoint.write_bytes(stage.encode())
        fit = {"format": MODEL_FORMAT, "fold_scope": scope, "fit_binding": pack["binding"], "extra_families": {},
               "bits": BITS, "epochs_completed": epochs, "steps": 2 * epochs, "owner_visits": 193 * epochs,
               "adduct_vocab": pack["vocab"]}
        if stage != "v3":
            fit.update(arm=f"listwise-{stage}", warmstart=previous)
        if stage == "v7":
            fit.update(candidate_l2=True, role_receipt=scope["manifest"], treatment={"l2_score_scale": CANDIDATE_L2_SCALE})
        receipt.write(folder / "fit.json", fit)
        stamp = receipt.file_digest(checkpoint)
        receipt.write(folder / "checked.json", {
            "scope": scope, "parent": previous, "checkpoint": stamp, "fit": receipt.file_digest(folder / "fit.json"),
        })
        previous = stamp
    path, fit, stamp = _checkpoint(tmp_path, 1, scope, pack, {}, Inputs())
    assert path == tmp_path / "1/v7/ema.pt"
    assert fit["arm"] == "listwise-v7"
    assert stamp == previous
    (tmp_path / "1/v3/ema.pt").write_bytes(b"older")
    with pytest.raises(ValueError, match="signed input changed"):
        _checkpoint(tmp_path, 1, scope, pack, {}, Inputs())
