"""Layout/features/precision only: no neural network executes on CPU."""

import importlib.util
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.forward.readout import (
    PeakCache,
    inference_precision,
    load_readouts,
    peak_features,
    readout_scores,
    tile_shape,
)


def cache(tmp_path):
    # Query IDs are arbitrary and input order differs from the cache layout.
    fwd = pl.DataFrame({"qid": [9001, -30, 9001, 77, 9001], "ik14": ["b", "x", "a", "z", "unsupported"],
                        "fwd_ll": [2., 5., 1., 0., None]})
    pl.DataFrame({"qid": [9001, 9001, -30, 9001, 9001],
                  "ik14": ["a", "b", "x", "unused", "unsupported"],
                  "peak_off": [0, 3, 6, 8, None], "n_peaks": [3, 3, 2, 3, None]}).write_parquet(
                      tmp_path / "cands.parquet")
    pl.DataFrame({"qid": [-30, 77, 9001], "peak_off": [3, 5, 0], "n_peaks": [2, 0, 3]}).write_parquet(
        tmp_path / "queries.parquet")
    np.save(tmp_path / "dens.npy", np.array([2, -np.inf, -3, 1, -np.inf, 5, 0, 1, 100, 100, 100], np.float16))
    np.save(tmp_path / "desc.npy", np.arange(20, dtype=np.float32).reshape(5, 4))
    np.save(tmp_path / "w.npy", np.array([.2, .3, .5, .7, .3], np.float64))
    return fwd


def test_full_list_context_excludes_extra_and_unsupported_rows_and_preserves_input_order(tmp_path):
    fwd = cache(tmp_path)
    table = PeakCache(tmp_path, fwd)
    assert table.input.rows() == fwd.select("qid", "ik14").rows()
    groups = list(table.query_rows())
    assert [group[0]["qid"][0] for group in groups] == [9001, -30]
    rows, descriptors, weights = groups[0]
    assert rows["ik14"].to_list() == ["b", "a"]
    assert rows["_row"].to_list() == [0, 2]
    np.testing.assert_array_equal(descriptors, np.arange(12, dtype=np.float32).reshape(3, 4))
    np.testing.assert_allclose(weights, [.2, .3, .5])
    for shape in ((1, 1), (2, 3), (8, 20)):
        best, reach = table.context(rows["peak_off"].to_numpy(), 3, shape)
        np.testing.assert_array_equal(best, [2, -np.inf, 5])
        np.testing.assert_array_equal(reach, [1, 0, 1])


def test_feature_math_matches_static_source_and_all_unreached_peaks_are_finite():
    density = torch.tensor([[2., -torch.inf, -3.], [1., -torch.inf, 5.]])
    best = density.amax(0)
    reach = torch.isfinite(density).float().mean(0)
    descriptors = torch.arange(12).reshape(3, 4).float()
    features = peak_features(density, best, reach, descriptors)
    assert features.shape == (2, 3, 8)
    assert torch.isfinite(features).all()
    torch.testing.assert_close(features[:, 1, :4], torch.tensor([[-1., 0., -1., 0.]]).expand(2, -1))
    torch.testing.assert_close(features[:, :, 4:], descriptors.expand(2, -1, -1))
    torch.testing.assert_close(features[:, 2, 2], torch.tanh(torch.tensor([-8., 0.]) / 8))


@pytest.mark.parametrize("column,values", [("peak_off", [0, None, 6, 8, None]),
                                           ("n_peaks", [3, 2, 2, 3, None]),
                                           ("peak_off", [0, 100, 6, 8, None])])
def test_missing_misaligned_or_out_of_bounds_supported_layout_fails(tmp_path, column, values):
    fwd = cache(tmp_path)
    path = tmp_path / "cands.parquet"
    pl.read_parquet(path).with_columns(pl.Series(column, values)).write_parquet(path)
    with pytest.raises(ValueError, match="matching candidate density"):
        list(PeakCache(tmp_path, fwd).query_rows())


def test_duplicates_nonfinite_scores_and_invalid_weights_fail(tmp_path):
    fwd = cache(tmp_path)
    with pytest.raises(ValueError, match="duplicate keys"):
        PeakCache(tmp_path, pl.concat([fwd, fwd.head(1)]))
    with pytest.raises(ValueError, match="nonfinite forward"):
        PeakCache(tmp_path, fwd.with_columns(pl.col("fwd_ll").fill_null(float("nan"))))
    np.save(tmp_path / "w.npy", np.ones(5, np.float64) * .12)
    with pytest.raises(ValueError, match="normalized spectrum weights"):
        list(PeakCache(tmp_path, fwd).query_rows())


def test_nan_density_is_error_but_negative_infinity_is_unreached(tmp_path):
    fwd = cache(tmp_path)
    table = PeakCache(tmp_path, fwd)
    assert np.isneginf(table.density_tile(np.array([0]), 0, 3)[0, 1])
    np.save(tmp_path / "dens.npy", np.full(11, np.nan, np.float16))
    with pytest.raises(ValueError, match="NaN"):
        PeakCache(tmp_path, fwd).density_tile(np.array([0]), 0, 3)


def test_cache_scalar_binding_rejects_different_forward_model_or_null_mask(tmp_path):
    fwd = cache(tmp_path)
    fwd.write_parquet(tmp_path / "scores.parquet")
    PeakCache(tmp_path, fwd.with_columns(pl.col("fwd_ll").cast(pl.Float32)))
    for wrong in (fwd.with_columns(pl.col("fwd_ll") + 1),
                  fwd.with_columns(pl.col("fwd_ll").fill_null(0.))):
        with pytest.raises(ValueError, match="cached likelihoods/null masks"):
            PeakCache(tmp_path, wrong)


def test_precision_requires_cuda_and_native_dtype(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="requires CUDA"):
        inference_precision("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: True)
    assert inference_precision("cuda") == torch.bfloat16
    with pytest.raises(ValueError, match="requires CUDA"):
        inference_precision("cpu")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    assert inference_precision("cuda") == torch.float16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (5, 2))
    with pytest.raises(ValueError, match="native BF16 or FP16"):
        inference_precision("cuda")


def test_tile_capacity_bounds_memory_without_truncating():
    for capacity in [1, 3, 129, 1000, 1_048_576]:
        candidates, peaks = tile_shape(capacity)
        assert candidates * peaks <= capacity
        assert min(candidates, peaks) > 0
    with pytest.raises(ValueError, match="positive"):
        tile_shape(0)


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("CASMI_GPU_QUALIFY") != "1", reason="requires explicit queued GPU lease")
@torch.inference_mode()
def test_queued_current_head_parity_and_streaming_ensemble(tmp_path):
    """Actual asset, native CUDA precision and fullgraph; no eager reference."""
    root = Path(__file__).resolve().parents[2]
    asset = root / "data/tmp/w2_p1_20261022/models/readout_fwd_v2_mined8x_g.pt"
    spec = importlib.util.spec_from_file_location("readout_reference", root / "scripts/fcp/transfer_readout.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    dtype = inference_precision("cuda")
    checkpoint = torch.load(asset, map_location="cpu", weights_only=False)
    ref_head = reference.StaticReadout(checkpoint["config"]["hidden"]).cuda().eval().requires_grad_(False)

    def reference_score(density, descriptors, weights, ll, valid, peak_valid):
        with torch.autocast("cuda", dtype=dtype):
            return ref_head(density, descriptors, weights, ll, valid, peak_valid)

    compiled_reference = torch.compile(reference_score, fullgraph=True, dynamic=False)
    network = load_readouts(asset)
    compiled_new = torch.compile(network, fullgraph=True, dynamic=False)
    fwd = cache(tmp_path)
    table = PeakCache(tmp_path, fwd)
    expected = np.full(fwd.height, np.nan, np.float32)
    # Held-out scoring: odd queries by one head (their fold's), even ones by the ensemble.
    held = np.where(fwd["qid"].to_numpy() % 2 == 1, fwd["qid"].to_numpy() % 5, -1)
    expected_held = expected.copy()
    head_error = 0.
    for rows, descriptors, weights in table.query_rows():
        d = torch.as_tensor(table.density_tile(rows["peak_off"].to_numpy(), 0, len(weights)), device="cuda")
        desc = torch.as_tensor(descriptors.copy(), device="cuda")
        w = torch.as_tensor(weights.copy(), device="cuda")
        ll = torch.as_tensor(rows["fwd_ll"].to_numpy(), device="cuda", dtype=torch.float32)
        valid = torch.ones((1, rows.height), device="cuda", dtype=torch.bool)
        pv = torch.ones((1, len(weights)), device="cuda", dtype=torch.bool)
        per_head = []
        for state in checkpoint["folds"]:
            ref_head.load_state_dict(state)
            per_head.append(compiled_reference(d[None], desc[None], w[None], ll[None], valid, pv)[0].clone())
        reference_raw = torch.stack(per_head)
        new_raw = compiled_new(d, d.float().amax(0), torch.isfinite(d).float().mean(0), desc, w.float())
        new_raw = new_raw + torch.stack([h.a.float() for h in network.heads])[:, None] * ll
        # Frozen before qualification: FP32 scalar reductions vs the reference's
        # FP64 stored-weight products, with native low-precision MLPs common.
        torch.testing.assert_close(new_raw.double(), reference_raw.double(), atol=1e-4, rtol=1e-5)
        head_error = max(head_error, (new_raw.double() - reference_raw.double()).abs().max().item())
        mean = reference_raw.mean(0)
        expected[rows["_row"].to_numpy()] = (mean - mean.max()).float().cpu().numpy()
        fold = held[rows["_row"].to_numpy()[0]]
        own = mean if fold < 0 else reference_raw[fold]
        expected_held[rows["_row"].to_numpy()] = (own - own.max()).float().cpu().numpy()
    stream_error = {}
    for capacity in (6, 32768):
        actual = readout_scores(asset, tmp_path, fwd, max_peak_cells=capacity)
        assert actual.select("qid", "ik14").rows() == fwd.select("qid", "ik14").rows()
        values = actual["fwd_readout"].to_numpy()
        np.testing.assert_allclose(values, expected, atol=1e-4, rtol=1e-5, equal_nan=True)
        stream_error[str(capacity)] = float(np.nanmax(abs(values - expected)))
        held_values = readout_scores(asset, tmp_path, fwd, max_peak_cells=capacity, held_out=held)["fwd_readout"]
        np.testing.assert_allclose(held_values.to_numpy(), expected_held, atol=1e-4, rtol=1e-5, equal_nan=True)
    print(json.dumps({"dtype": str(dtype), "device": torch.cuda.get_device_name(),
                      "per_head_max_abs": head_error, "ensemble_max_abs": stream_error,
                      "atol": 1e-4, "rtol": 1e-5}))


def test_held_out_heads_need_one_fold_per_row(tmp_path):
    fwd = cache(tmp_path)
    for held in (np.zeros(fwd.height - 1, np.int64), np.full(fwd.height, 5), np.full(fwd.height, -2)):
        with pytest.raises(ValueError, match="held-out folds"):
            readout_scores(tmp_path / "unused.pt", tmp_path, fwd, held_out=held)
