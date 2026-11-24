"""Portable peak layout/math tests. Neural qualification is opt-in queued CUDA only."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.forward.predict import (
    PUBLIC,
    _file_hash,
    _query_arrays,
    _reuse,
    _source_hashes,
    _sum_acquisitions,
    _table_hash,
    acquisition_plan,
    validate_inputs,
)
from casmi.forward.transfer import gate_free_density, peak_positions


def candidates():
    return pl.DataFrame(
        {"qid": [91, -7, 91, 22], "ik14": ["z", "b", "a", "bad"], "smiles": ["CO", "CC", "CN", "bad"]}
    )


def test_arbitrary_qids_and_input_order_and_complete_unit_chunks():
    cands = candidates()
    queries = {91: [2, 0, 1], -7: [1], 22: [0]}
    assert validate_inputs(cands, queries, range(3)) == [91, -7, 22]
    supported = np.array([True, True, True, False])
    counts, offsets, ns, aoff, units, bases, positions = acquisition_plan(
        cands, np.array([9, 3, 5, 8]), supported, queries, np.array([5, 0, 2]), 3, 2
    )
    assert counts.tolist() == [5, 0, 5, 0] and offsets.tolist() == [0, 5, 5, 10, 10]
    assert ns.tolist() == [3, 1, 3, 0] and aoff.tolist() == [0, 3, 4, 7, 7]
    assert units == [(0, 9, [2, 0]), (0, 9, [1]), (1, 3, [1]), (2, 5, [2, 0]), (2, 5, [1])]
    assert [x.tolist() for x in bases] == [[0, 2], [5], [5], [5, 7], [10]]
    assert [x.tolist() for x in positions] == [[0, 1], [2], [3], [4, 5], [6]]
    # Unsupported and genuine zero-peak rows keep integer (never Null) layout columns.
    table = cands.select("qid", "ik14").with_columns(
        pl.Series("peak_off", offsets[:-1]), pl.Series("n_peaks", counts)
    )
    table = table.with_columns(
        pl.when(pl.col("n_peaks") > 0).then(pl.col(c)).alias(c) for c in ("peak_off", "n_peaks")
    )
    assert table["qid"].to_list() == [91, -7, 91, 22]
    assert table.schema["peak_off"] == table.schema["n_peaks"] == pl.Int64
    assert table["peak_off"].to_list() == [0, None, 5, None]


@pytest.mark.parametrize(
    "queries,error",
    [
        ({91: [], -7: [1], 22: [0]}, "empty"),
        ({91: [0, 0], -7: [1], 22: [0]}, "repeats"),
        ({91: [4], -7: [1], 22: [0]}, "invalid spectrum"),
        ({91: [True], -7: [1], 22: [0]}, "invalid spectrum"),
        ({91: [0], -7: [1]}, "no spectrum"),
    ],
)
def test_invalid_query_lists_fail_before_any_neural_execution(queries, error):
    with pytest.raises(ValueError, match=error):
        validate_inputs(candidates(), queries, range(3))


def test_duplicate_candidate_keys_and_null_inputs_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        validate_inputs(pl.concat([candidates(), candidates().head(1)]), {}, range(3))
    with pytest.raises(ValueError, match="null"):
        validate_inputs(candidates().with_columns(pl.lit(None).cast(pl.String).alias("smiles")), {}, range(3))


def test_peak_positions_omit_padding_and_preserve_candidate_local_spectrum_order():
    real, positions = peak_positions(np.array([0, 0, 1, 2, 2, 3, 3]), np.array([8, 20, 1]))
    assert real.tolist() == [True, True, True, True, True, False, False]
    assert positions.tolist() == [8, 9, 20, 1, 2]
    with pytest.raises(ValueError, match="contiguous"):
        peak_positions(np.array([0, 2, 1]), np.array([0, 1]))


def test_acquisition_reduction_does_not_leak_across_empty_unsupported_rows():
    values = np.array([1.0, 2.0, 8.0, 9.0])
    np.testing.assert_array_equal(_sum_acquisitions(values, np.array([0, 2, 2, 4, 4])), [3, 0, 17, 0])
    np.testing.assert_array_equal(_sum_acquisitions(np.array([]), np.array([0, 0, 0])), [0, 0])


def test_query_cache_exact_descriptors_and_float64_per_acquisition_weights(tmp_path):
    peaks = {
        0: (np.array([20.0, 21.0033548]), np.array([4.0, 1.0], np.float32)),
        1: (np.array([30.0]), np.array([9.0], np.float32)),
        2: (np.array([]), np.array([], np.float32)),
    }
    collator = SimpleNamespace(peaks=lambda s: peaks[s], power=0.5, tol_ppm=5.0, tol_abs=0.01)
    spectra = SimpleNamespace(precursor_mz=np.array([100.0, 150.0, 200.0]))
    queries = {91: [1, 0], -7: [2], 22: [0]}
    counts = _query_arrays(tmp_path, candidates(), [91, -7, 22], queries, spectra, collator)
    assert counts.tolist() == [3, 0, 2]
    desc, w = np.load(tmp_path / "desc.npy"), np.load(tmp_path / "w.npy")
    assert desc.dtype == np.float32 and w.dtype == np.float64
    np.testing.assert_array_equal(w, [1.0, 2 / 3, 1 / 3, 2 / 3, 1 / 3])
    np.testing.assert_allclose(desc[0], [0.2, 1.2, 1.0, 0.0])
    np.testing.assert_array_equal(
        desc[2], [np.float32(21.0033548 / 100), np.float32((100 - 21.0033548) / 100), 0.25, 1.0]
    )
    assert pl.read_parquet(tmp_path / "queries.parquet")["qid"].to_list() == [91, -7, 22]


def test_gate_free_density_and_gate_reconstruction_match_probability_math_without_neural_model():
    dtype = torch.float64
    batch = {
        "peak_spec": torch.tensor([0, 0, 1]),
        "e_peak": torch.tensor([0, 1, 2]),
        "domain_id": torch.tensor([0, 0]),
        "mode": torch.tensor([0, 0]),
        "e_mz": torch.tensor([20.0, 30.0, 0.0], dtype=dtype),
        "e_dmz": torch.tensor([0.001, -0.002, 0.0], dtype=dtype),
        "e_item": torch.tensor([0, 1, 2]),
        "row_spec": torch.tensor([0, 1]),
        "log_range": torch.tensor([500.0, 2.0], dtype=dtype).log(),
    }
    model = SimpleNamespace(
        offset_ppm=torch.zeros(1, 2, dtype=dtype),
        log_sigma_ppm=torch.zeros(1, dtype=dtype),
        log_sigma_abs=torch.tensor(0.02, dtype=dtype).log(),
    )
    eps = torch.tensor([0.2, 0.5], dtype=dtype)
    probabilities = torch.tensor([[0.7, 0.3], [1.0, 0.0]], dtype=dtype)
    out = {"log_noise": eps.log(), "log_item": probabilities.log() + torch.log1p(-eps)[:, None]}
    density = gate_free_density(out, batch, model)
    var = (batch["e_mz"] * 1e-6).square() + 0.02**2
    gaussian = (-0.5 * batch["e_dmz"].square() / var - 0.5 * (2 * torch.pi * var).log()).exp()
    expected = (
        torch.log(probabilities.flatten()[batch["e_item"]] * gaussian)
        + batch["log_range"][batch["peak_spec"]]
    )
    torch.testing.assert_close(density, expected, atol=2e-14, rtol=2e-14)
    ll = (
        torch.logaddexp(eps[batch["peak_spec"]].log(), torch.log1p(-eps[batch["peak_spec"]]) + density)
        - batch["log_range"][batch["peak_spec"]]
    )
    brute = torch.log(
        eps[batch["peak_spec"]] / batch["log_range"][batch["peak_spec"]].exp()
        + (1 - eps[batch["peak_spec"]]) * probabilities.flatten()[batch["e_item"]] * gaussian
    )
    torch.testing.assert_close(ll, brute)


def test_cache_reuse_is_bound_and_payload_checked_without_any_model(tmp_path):
    path = tmp_path / "cache"
    assert _reuse(path, {"input": "a"}) is None
    path.mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        _reuse(path, {"input": "a"})
    for name in PUBLIC:
        (path / name).write_bytes(b"payload")
    frame = pl.DataFrame({"qid": [91], "ik14": ["z"], "fwd_ll": [1.0], "fwd_explained": [0.5]})
    frame.write_parquet(path / "scores.parquet")
    meta = {
        "complete": True,
        "bindings": {"input": "a"},
        "outputs": {n: _file_hash(path / n) for n in PUBLIC},
    }
    (path / "complete.json").write_text(json.dumps(meta))
    assert _reuse(path, {"input": "a"}).equals(frame)
    with pytest.raises(ValueError, match="different inputs"):
        _reuse(path, {"input": "b"})
    (path / "dens.npy").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="payload changed"):
        _reuse(path, {"input": "a"})


def test_candidate_binding_detects_order_and_smiles_changes():
    table = candidates()
    chunked = pl.concat([table.head(2), table.tail(2)], rechunk=False)
    assert _table_hash(table) == _table_hash(chunked)
    assert _table_hash(table) != _table_hash(table.reverse())
    assert _table_hash(table) != _table_hash(table.with_columns(pl.lit("CCC").alias("smiles")))


def test_source_binding_covers_pooling_fragment_chemistry_and_condition_indices():
    sources = _source_hashes()
    assert {"forward/pooling.py", "fragments.py", "data/domains.py", "chem.py", "cache.py"} <= sources.keys()
    assert all(len(digest) == 64 for digest in sources.values())


def toy_store(tmp_path):
    from casmi.spectra import MAX_CE_VALUES, SpectrumStore

    store_path = tmp_path / "spectra"
    store_path.mkdir()
    np.save(
        store_path / "mz.npy", np.array([15.023475, 29.039125, 31.01839, 45.033, 77.039, 18.010565, 31.01839])
    )
    np.save(store_path / "intensity.npy", np.array([1, 9, 4, 3, 2, 4, 1], np.float32))
    np.save(store_path / "peak_off.npy", np.array([0, 5, 7, 7]))
    ce = np.full((3, MAX_CE_VALUES), np.nan, np.float32)
    ce[:, 0] = [20.0, 30.0, 25.0]
    np.save(store_path / "ce.npy", ce)
    (store_path / "adducts.txt").write_text("[M+H]+")
    pl.DataFrame(
        {
            "mol_id": [0, 1, 2],
            "precursor_mz": [110.0, 120.0, 130.0],
            "adduct_id": [0, 0, 0],
            "lib_id": [0, 0, 0],
            "domain_id": [0, 0, 0],
            "high_res": [True, True, True],
        }
    ).write_parquet(store_path / "meta.parquet")
    return SpectrumStore(store_path)


def toy_config(architecture="graph", pair_budget=1024):
    from casmi.forward.local import LocalConfig
    from casmi.forward.model import ForwardConfig
    from casmi.forward.train import TrainConfig

    return TrainConfig(
        architecture=architecture,
        model=ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=32, n_adducts=1),
        local=LocalConfig(d_atom=16, d_frag=16, d_cond=16, n_adducts=1),
        max_peaks=3,
        spectra_per_mol=1,
        pair_budget=pair_budget,
        row_len=32,
        chunk_len=16,
    )


def roster(n=24):
    """Many small candidates over the toy store's three spectra: enough collation units for several parts."""
    smiles = ["CCO", "CC", "CCC", "CCN", "CCCO", "OCCO", "CC(C)O", "CCOC"]
    return pl.DataFrame({"qid": [97] * n, "ik14": [f"k{i:03d}" for i in range(n)],
                         "smiles": [smiles[i % len(smiles)] + "C" * (i // len(smiles)) for i in range(n)]})


def test_lease_slices_partition_the_parts_in_order():
    from casmi.forward.predict import lease_parts

    for parts in (0, 1, 2, 7, 768, 1178):
        for n in (1, 2, 3, 5):
            slices = [lease_parts(parts, (k, n)) for k in range(n)]
            assert [i for r in slices for i in r] == list(range(parts))
            assert max(map(len, slices)) - min(map(len, slices)) <= 1
    for lease in ((2, 2), (-1, 2), (0, 0)):
        with pytest.raises(ValueError, match="lease"):
            lease_parts(10, lease)


@pytest.mark.parametrize("shuffle_seed", [None, 0])
def test_leased_live_collation_covers_every_acquisition_once(tmp_path, shuffle_seed):
    from casmi.forward.predict import host_inputs
    from casmi.forward.score import candidate_store

    spectra, cfg = toy_store(tmp_path), toy_config(pair_budget=256)
    cands = roster()
    queries = {97: [1, 0]}
    records = candidate_store(cands["smiles"].to_list(), workers=1)
    qids = validate_inputs(cands, queries, spectra)

    def collect(lease, seed=shuffle_seed):
        out = tmp_path / f"plan-{seed}-{lease}-{len(list(tmp_path.glob('plan-*')))}"
        out.mkdir()
        plan, loader = host_inputs(out, cands, qids, queries, spectra, cfg, records, 0, shuffle_seed=seed, lease=lease)
        batches = list(loader)
        positions = np.concatenate([b["spectrum_position"].numpy() for b in batches])
        # where each acquisition's peaks land in the candidate-local export
        bases = dict(zip(positions.tolist(), np.concatenate([b["base"].numpy() for b in batches]).tolist(),
                         strict=True))
        return plan, positions, bases

    reference, _, placed = collect(None, seed=None)
    whole, positions, bases = collect(None)
    assert whole.parts >= 3 and whole.shape == reference.shape
    assert np.array_equal(np.sort(positions), np.arange(int(whole.acquisitions.sum())))
    assert bases == placed
    leased = [collect((k, 3)) for k in range(3)]
    assert {plan.parts for plan, _, _ in leased} == {whole.parts}
    assert np.array_equal(np.sort(np.concatenate([p for _, p, _ in leased])), np.sort(positions))
    assert {k: v for _, _, b in leased for k, v in b.items()} == placed
    if shuffle_seed is not None:
        assert not np.array_equal(positions, np.sort(positions)), "the seeded order did not move any unit"


@pytest.mark.gpu
@pytest.mark.skipif(
    os.environ.get("CASMI_PEAK_EXPORT_CUDA_TESTS") != "1",
    reason="root must admit a queued CUDA lease explicitly",
)
@pytest.mark.parametrize("architecture", ["graph", "local"])
def test_queued_current_main_scalar_and_direct_density_parity(tmp_path, architecture):
    from dataclasses import asdict

    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
    from casmi.device import amp_dtype
    from casmi.forward.data import BatchShape, item_costs
    from casmi.forward.predict import _ScoreAndPeaks, forward_scores_with_peaks
    from casmi.forward.score import candidate_store, forward_scores, load_model
    from casmi.forward.train import build_model, make_collator
    from casmi.forward.transfer import PackedPeaks

    assert torch.cuda.is_available()
    spectra, cfg = toy_store(tmp_path), toy_config(architecture)
    checkpoint = tmp_path / "model.pt"
    with torch.device("cuda"):
        model = build_model(cfg)
    torch.save({"config": asdict(cfg), "model": model.state_dict()}, checkpoint)
    del model
    cands = pl.DataFrame(
        {
            "qid": [97, -4, 97, 97],
            "ik14": ["b", "empty", "a", "bad"],
            "smiles": ["CCO", "CO", "CC", "not_a_smiles"],
        }
    )
    queries = {97: [1, 0], -4: [2]}
    current = forward_scores(checkpoint, cands, queries, spectra, workers=1)
    target = tmp_path / "peaks"
    actual = forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target)
    assert actual.select("qid", "ik14").equals(cands.select("qid", "ik14"))
    for name, atol in (("fwd_ll", 2e-4), ("fwd_explained", 2e-5)):
        assert actual[name].is_null().equals(current[name].is_null())
        np.testing.assert_allclose(
            actual[name].to_numpy(), current[name].to_numpy(), atol=atol, rtol=2e-5, equal_nan=True
        )
    assert forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target).equals(
        actual
    )
    manifest = json.loads((target / "complete.json").read_text())
    assert manifest["compiled_fullgraph"] and manifest["precision"] in ("torch.bfloat16", "torch.float16")
    assert manifest["loader_workers"] == 1
    assert manifest["query_acquisitions"]["97"] == {"spectra": 2, "nonempty_spectra": 2}
    assert manifest["query_acquisitions"]["-4"] == {"spectra": 1, "nonempty_spectra": 0}
    layout = pl.read_parquet(target / "cands.parquet")
    assert layout["n_peaks"].to_list() == [5, None, 5, None]
    assert np.load(target / "w.npy").dtype == np.float64
    density = np.load(target / "dens.npy")
    assert density.dtype == np.float16
    # Re-run the identical packing through a compiled same-current-model diagnostic. The density
    # is checked at its F16 storage resolution, and its learned-gate reconstruction against the
    # scalar outputs of this very forward pass (not against an archived checkpoint/source).
    cache, mol_rows = candidate_store(cands["smiles"].to_list(), workers=1)
    supported = cache.status[mol_rows] != 2
    plan = acquisition_plan(
        cands, mol_rows, supported, queries, np.diff(spectra.peak_off), cfg.max_peaks, cfg.spectra_per_mol
    )
    _, _, _, _, units, bases, positions = plan
    costs = item_costs(cache, np.diff(spectra.peak_off), [(m, s) for _, m, s in units], cfg.max_peaks)
    shape = BatchShape.fit(
        costs, cfg.pair_budget, cfg.shape_quantile, cfg.row_len, cfg.chunk_len, cfg.edges_per_peak
    )
    collator = make_collator(spectra, shape, cfg)
    model, _ = load_model(checkpoint, torch.device("cuda"))

    class Diagnostic(_ScoreAndPeaks):
        def _tensor(self, batch):
            out = self.tensor_body(batch)
            dens = gate_free_density(out, batch, self.model)
            p = batch["peak_spec"].long()
            log_eps = out["log_noise"][p]
            log_signal = torch.log(-torch.expm1(log_eps)) + dens
            peak_ll = torch.logaddexp(log_eps, log_signal) - batch["log_range"][p]
            ll = torch.zeros_like(out["spec_ll"]).index_add_(0, p, batch["peak_w"] * peak_ll)
            return {"peak_dens": dens, "raw_ll": out["spec_ll"], "reconstructed_ll": ll}

    wrapper = Diagnostic(model).eval()
    forward = GraphedForward(
        wrapper,
        compile_static(wrapper, cfg.compile_mode, fullgraph=True),
        StaticBatch(shape, torch.device("cuda")),
        amp_dtype(),
    )
    for batch in PackedPeaks(cache, collator, units, costs, bases, positions):
        out = forward(batch["buf"])
        real, pos = peak_positions(shape.views(batch["buf"].numpy())["peak_spec"], batch["base"].numpy())
        expected = out["peak_dens"].cpu().numpy()[real].astype(np.float16)
        observed = density[pos]
        assert np.array_equal(np.isneginf(expected), np.isneginf(observed))
        finite = np.isfinite(expected)
        ulp = np.maximum(np.abs(np.spacing(expected[finite])), np.abs(np.spacing(observed[finite]))).astype(
            np.float32
        )
        assert np.all(
            np.abs(expected[finite].astype(np.float32) - observed[finite].astype(np.float32)) <= ulp
        )
        torch.testing.assert_close(out["raw_ll"], out["reconstructed_ll"], atol=2e-4, rtol=2e-5)
    # All unsupported is a valid cache, with no model execution and typed-null candidate layout.
    rejected = forward_scores_with_peaks(
        checkpoint, cands.tail(1), queries, spectra, workers=1, peaks=tmp_path / "unsupported"
    )
    assert rejected["fwd_ll"].null_count() == 1
    null_layout = pl.read_parquet(tmp_path / "unsupported/cands.parquet")
    assert null_layout.schema["peak_off"] == pl.Int64 and null_layout["n_peaks"].null_count() == 1


@pytest.mark.gpu
@pytest.mark.skipif(
    os.environ.get("CASMI_PEAK_EXPORT_CUDA_TESTS") != "1",
    reason="root must admit a queued CUDA lease explicitly",
)
def test_queued_shuffled_leased_export_equals_the_plain_one(tmp_path, monkeypatch):
    """The streamed protocol (seeded order, three leases resuming one `.partial`) publishes the same payload."""
    from dataclasses import asdict

    from casmi.forward import predict
    from casmi.forward.predict import forward_scores_with_peaks
    from casmi.forward.train import build_model

    spectra, cfg = toy_store(tmp_path), toy_config(pair_budget=256)
    checkpoint = tmp_path / "model.pt"
    with torch.device("cuda"):
        model = build_model(cfg)
    torch.save({"config": asdict(cfg), "model": model.state_dict()}, checkpoint)
    del model
    cands, queries = roster(), {97: [1, 0]}
    plain = forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=tmp_path / "plain")
    target = tmp_path / "leased"
    with pytest.raises(ValueError, match="lease 1 of 3 has no matching export"):
        forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target,
                                  shuffle_seed=0, lease=(1, 3))
    for k in range(2):
        assert forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target,
                                         shuffle_seed=0, loader_workers=2, lease=(k, 3)) is None
    with pytest.raises(ValueError, match="lease 1 of 3 has no matching export"):
        forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target,
                                  shuffle_seed=0, lease=(1, 3))
    with pytest.raises(ValueError, match="lease 2 of 3 has no matching export"):
        forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target,
                                  shuffle_seed=1, lease=(2, 3))
    partial = target.with_name("leased.partial")
    started = partial / "started.json"
    record = json.loads(started.read_text())
    assert record["done"] == [0, 1] and record["running"] is None
    # a record marking another lease running (it died part way) is refused by the next, up front
    started.write_text(json.dumps(record | {"running": 1}))
    with pytest.raises(ValueError, match="lease 2 of 3 has no matching export"):
        forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target,
                                  shuffle_seed=0, lease=(2, 3))
    # lease 2 died part way: its record marks it running and some positions carry its mark and garbage. Its retry
    # clears them and scores its slice again, keeping leases 0 and 1's
    started.write_text(json.dumps(record | {"running": 2}))
    written = np.load(partial / "written.npy", mmap_mode="r+")
    density = np.load(partial / "dens.npy", mmap_mode="r+")
    left = np.flatnonzero(written == 0)
    assert len(left), "lease 2's slice is empty"
    stale = left[: max(1, len(left) // 2)]
    written[stale], density[stale] = 3, np.float16(7.0)
    written.flush(), density.flush()
    del written, density
    # the retry scores its slice, then dies validating: it stays running with its slice marked scored
    summed = predict._sum_acquisitions
    monkeypatch.setattr(predict, "_sum_acquisitions", lambda *_: (_ for _ in ()).throw(RuntimeError("time limit")))
    with pytest.raises(RuntimeError, match="time limit"):
        forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target,
                                  shuffle_seed=0, lease=(2, 3))
    record = json.loads(started.read_text())
    assert record["done"] == [0, 1] and record["running"] == 2 and record["scored"] == 2
    # its next retry goes straight to the validation, scoring nothing again
    monkeypatch.setattr(predict, "_sum_acquisitions", summed)
    monkeypatch.setattr(predict, "GraphedForward", lambda *_: pytest.fail("a scored slice was scored again"))
    leased = forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target,
                                       shuffle_seed=0, lease=(2, 3))
    # Blocks of other compositions round alike only up to the device's reduction order (about 1e-7 relative: the
    # plain-vs-shuffled comparison failed 3 of 6 runs before this protocol changed too), so the model's outputs are
    # compared to that, the host's exactly
    from polars.testing import assert_frame_equal

    assert_frame_equal(leased, plain, check_exact=False, rel_tol=1e-6, abs_tol=0)
    dens = [np.load(root / "dens.npy").astype(np.float32) for root in (target, tmp_path / "plain")]
    assert np.allclose(*dens, rtol=1e-2, atol=1e-3)  # F16: a rounding step apart at most
    for name in ("desc.npy", "w.npy", "cands.parquet", "queries.parquet"):
        assert _file_hash(target / name) == _file_hash(tmp_path / "plain" / name), name
    manifest = json.loads((target / "complete.json").read_text())
    assert manifest["shuffle_seed"] == 0 and len(manifest["timing"]) == 3
    # a lease 0 that dies before it scores leaves a record naming it running, never one that looks finished
    first = tmp_path / "first"
    monkeypatch.setattr(predict, "load_model", lambda *_: (_ for _ in ()).throw(RuntimeError("killed")))
    with pytest.raises(RuntimeError, match="killed"):
        forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=first,
                                  shuffle_seed=0, lease=(0, 3))
    left = json.loads((first.with_name("first.partial") / "started.json").read_text())
    assert left["done"] == [] and left["running"] == 0
    assert sum(t["blocks"] for t in manifest["timing"]) >= 3
    assert not (target.with_name("leased.partial")).exists()
    # an export that died between its receipt and its rename is published by the next call, its hashes checked
    target.rename(partial)
    again = forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=target,
                                      shuffle_seed=0, lease=(2, 3))
    assert again.equals(leased) and not partial.exists()


@pytest.mark.gpu
@pytest.mark.skipif(
    os.environ.get("CASMI_PEAK_EXPORT_CUDA_TESTS") != "1",
    reason="root must admit a queued CUDA lease explicitly",
)
def test_queued_packed_slices_export_equals_the_plain_one(tmp_path):
    """Each lease reads the slice a CPU job packed ahead (`stage_native` with the lease), not the live collation, and
    the export equals the plain one; a slice packed for another lease is refused."""
    from dataclasses import asdict

    from polars.testing import assert_frame_equal

    from casmi.forward.predict import candidate_store, forward_scores_with_peaks
    from casmi.forward.train import build_model
    from scripts.bench.refit_forward_scores import stage_native

    spectra, cfg = toy_store(tmp_path), toy_config(pair_budget=256)
    checkpoint = tmp_path / "model.pt"
    with torch.device("cuda"):
        model = build_model(cfg)
    torch.save({"config": asdict(cfg), "model": model.state_dict()}, checkpoint)
    del model
    cands, queries = roster(), {97: [1, 0]}
    plain = forward_scores_with_peaks(checkpoint, cands, queries, spectra, workers=1, peaks=tmp_path / "plain")
    donors = SimpleNamespace(candidates=cands, acquisitions=lambda _: queries)
    records = candidate_store(cands["smiles"].to_list(), 1)
    slices = []
    for k in range(3):
        stage_native(donors, spectra, cfg, records, tmp_path / f"pack-{k}", 0, 1 << 40, 0, shuffle_seed=0,
                     lease=(k, 3))
        slices.append(tmp_path / f"pack-{k}")
    target = tmp_path / "packed"
    with pytest.raises(ValueError, match="another slice"):
        forward_scores_with_peaks(checkpoint, cands, queries, None, workers=1, peaks=target, staged=slices[1],
                                  shuffle_seed=0, lease=(0, 3))
    for k in range(3):
        out = forward_scores_with_peaks(checkpoint, cands, queries, None, workers=1, peaks=target, staged=slices[k],
                                        shuffle_seed=0, lease=(k, 3))
        assert (out is None) == (k < 2)
    assert_frame_equal(out, plain, check_exact=False, rel_tol=1e-6, abs_tol=0)
    manifest = json.loads((target / "complete.json").read_text())
    assert len(manifest["timing"]) == 3 and manifest["loader_workers"] == 0
