"""Pass-1 slot, order and failure contracts on synthetic inputs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.v33 import inference, pass1, serve_pipeline


def test_drawings_stay_aligned_during_filtering_and_precursor_checks():
    assemblies = [
        {"cands": [{"smiles": " C "}, {}, {"smiles": "C"}, {"smiles": "O", "precursor_hyp_type": "alt"}]},
        None,
        {"cands": []},
    ]
    drawings = pass1.Pass1Drawings.collect(assemblies, audit=True, disable_alt_hyps=False)
    assert drawings.nonempty() == ["C", "C", "O"]
    assert drawings.n_alternative == 1
    assert [r.tolist() for r in drawings.rows({"C": 7})] == [[7, -1, 7, -1], [], []]
    with pytest.raises(ValueError, match="declared-only"):
        pass1.Pass1Drawings.collect(assemblies, audit=False, disable_alt_hyps=True)


def test_seed_scores_align_to_original_slots_and_require_neutral_mass(monkeypatch):
    queries = [SimpleNamespace(neutral_mass=x) for x in (12.0, None, 12.0)]
    first = {"cands": [{}, {}], "iso_obs": object()}
    assemblies = [first, first, None]
    ll = [np.array([3.0, -2.0]), np.array([-100.0, -1.0]), np.empty(0)]

    def physical(bag, cands, obs, *, ppm_offset, sigma_ppm, precursor_hyp_cfg):
        assert precursor_hyp_cfg is None
        assert bag is queries[0] and cands is first["cands"] and obs is first["iso_obs"]
        return np.array([ppm_offset, 0]), np.array([0, sigma_ppm])

    monkeypatch.setattr(pass1, "compute_bag_iso_ppm_scores", physical)
    results = pass1.pass1_seed_scores(queries, assemblies, ll, ppm_offset=0.25, sigma_ppm=1.5)
    assert all(result.forward_ll is x for result, x in zip(results, ll, strict=True))
    np.testing.assert_array_equal(results[0].seed_scores, [3.25, -0.5])
    assert results[1].seed_scores is results[2].seed_scores is None
    first["cands"].append({})
    with pytest.raises(ValueError, match="candidate slots"):
        pass1.pass1_seed_scores(queries, assemblies, ll, ppm_offset=0, sigma_ppm=2)


def test_score_mapping_with_empty_bags_and_missing_rows():
    rows = [np.empty(0), np.array([1, 2]), np.array([-2])]
    scans = [np.array([2]), np.empty(0), np.array([3, 4])]
    score = serve_pipeline.score_pass1_forward_v10
    assert score is pass1.score_pass1_forward_v10
    model = torch.nn.Identity()
    ll, stats = score(model, None, None, rows, scans, device=torch.device("cpu"))
    assert [r.tolist() for r in ll] == [[], [-100, -100], [-100]]
    assert not model.training and sum(stats.values()) == 0
    assert score(model, None, None, [], [], device=torch.device("cpu"))[0] == []
    with pytest.raises(ValueError):
        score(model, None, None, rows, scans[:-1], device=torch.device("cpu"))


def _mock_scorer(monkeypatch, predict):
    def pack(_ms, _spectra, rows, sids, _device, **kwargs):
        return rows, sids, {"edges_cap": 42}

    def score(_model, rows, sids, **kwargs):
        assert kwargs["likelihood_only"] and kwargs["edges"] == 42
        return {"ll_fwd": torch.tensor(predict(rows, sids))}

    def visit(_ms, rows, consume, *, max_instances, **kwargs):
        for lo in range(0, len(rows), max_instances):
            consume(lo, min(len(rows), lo + max_instances))

    monkeypatch.setattr(pass1, "visit_pass1_chunks", visit)
    monkeypatch.setattr(pass1, "pack_mol_scan_instances", pack)
    monkeypatch.setattr(pass1, "score_bag_candidates_differentiable", score)
    monkeypatch.setattr(inference, "_clear_cuda_cache_safe", lambda: None)


@pytest.mark.parametrize("step", [1, 3, 7, 128])
def test_candidate_major_sum_preserves_repeated_scans_and_order(monkeypatch, step):
    calls = []
    rows = [np.array([11, -1, 11, 3]), np.array([7, 9])]
    scans = [np.array([0, 1, 2, 1, 1]), np.array([2, 0])]
    values = np.array([2**55, 1, -(2**55)], dtype=np.float32)

    def predict(mc, sid):
        calls.extend(zip(mc, sid, strict=True))
        return np.append(values[sid], np.float32(np.nan))  # ignored dummy slot

    _mock_scorer(monkeypatch, predict)
    scores, stats = pass1.score_pass1_forward_v10(
        torch.nn.Identity(), None, None, rows, scans, device=torch.device("cpu"), max_inst_per_batch=step
    )
    expected = [(r, s) for mr, ids in zip(rows, scans, strict=True) for r in mr if r >= 0 for s in ids]
    assert calls == expected and stats["n_instances"] == len(expected)
    assert [r.tolist() for r in scores] == [[2, -100, 2, 2], [0, 0]]
    assert all(r.dtype == np.float64 for r in scores)


def test_retry_stops_at_singleton_and_never_masks_bad_outputs(monkeypatch):
    args = torch.nn.Identity(), None, None, [np.array([4, 5])], [np.array([0, 1])]

    def predict(rows, sids):
        if ((rows == 4) & (sids == 1)).any():
            raise torch.cuda.OutOfMemoryError("synthetic")
        return [1.0] * len(rows)

    _mock_scorer(monkeypatch, predict)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        pass1.score_pass1_forward_v10(*args, device=torch.device("cpu"), strict_no_failsafe=True)
    result, stats = pass1.score_pass1_forward_v10(*args, device=torch.device("cpu"))
    assert stats == {"n_instances": 4, "n_fp32_fallbacks": 0, "n_oom_bisections": 2, "n_failed": 1}
    assert result[0].tolist() == [-100.0, 2.0]
    for invalid, error in [([1], ValueError), ([1, 2, 3, np.nan], FloatingPointError)]:
        _mock_scorer(monkeypatch, lambda *_, vals=invalid: vals)
        with pytest.raises(error):
            pass1.score_pass1_forward_v10(*args, device=torch.device("cpu"))
