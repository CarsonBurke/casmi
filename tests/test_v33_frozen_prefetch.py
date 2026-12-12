"""Frozen host prefetch may bypass molecule work only on exact physical hits."""

from __future__ import annotations

import threading
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import async_pack
from casmi.v33.async_pack import AsyncJointBatchPrefetcher, prepack_joint_batch_host
from casmi.v33.frozen_grid import FrozenGrid, FrozenReader
from casmi.v33.joint_forward_pairformer import joint_v33_loss


@pytest.fixture
def frozen(toy_world, tmp_path):
    ms, sp, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(
        len(toy_world["adducts"]),
        freeze_forward=True,
        dropout=0.15,
        prior_clear_prob=0.35,
    ).train()
    with closing(FrozenGrid(model, ms, sp, tmp_path)) as cache:
        model.frozen_grid = cache
        yield model, cache, bags


def _stream(model, cache, batches, reader=None, **kwargs):
    return AsyncJointBatchPrefetcher(
        batches,
        cache.ms,
        cache.spectra,
        model.joint_cfg,
        model.pairformer.cfg,
        training=True,
        num_workers=2,
        prefetch_depth=2,
        seed=321,
        frozen_reader=reader,
        **kwargs,
    )


def _step(model, cache, batch, pack):
    model.zero_grad(set_to_none=True)
    out = model(batch, cache.ms, cache.spectra, prepacked_all=pack, return_debug=True)
    loss, _ = joint_v33_loss(out)
    loss.backward()
    return {
        **out,
        "loss": loss,
        "rng": torch.get_rng_state(),
        **{name: p.grad for name, p in model.named_parameters() if p.grad is not None},
    }


def _prime(model, cache, batch):
    pack = prepack_joint_batch_host(
        batch,
        cache.ms,
        cache.spectra,
        model.joint_cfg,
        model.pairformer.cfg,
        batch_seed=110,
    )
    with torch.no_grad():
        model(batch, cache.ms, cache.spectra, prepacked_all=pack)


def test_staged_hit_preserves_fresh_judge_rng_gradients_and_batch_order(frozen, monkeypatch):
    model, cache, bags = frozen
    updated = replace(bags[0], ctx_feat=bags[0].ctx_feat + 0.75, templates=None, target=2)
    batches = [bags[2:], [updated, bags[1]]]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _prime(model, cache, bags[:2])
        _prime(model, cache, bags[2:])
        reader = cache.reader(model._device(), 2)
    with torch.no_grad():
        model.frag_post_proj[1].bias.add_(0.21)
    torch.manual_seed(502)
    with _stream(model, cache, batches) as stream:
        expected = []
        for batch, pack in stream:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                expected.append(_step(model, cache, batch, pack))
    assert cache.hits == 2

    def forbidden(*args, **kwargs):
        pytest.fail("A verified frozen hit must not touch the molecule store or run a physical scorer")

    monkeypatch.setattr(async_pack, "pack_mol_scan_host", forbidden)
    monkeypatch.setattr(cache.ms, "group_sizes", forbidden)
    monkeypatch.setattr(cache.ms, "read_ahead", forbidden)
    monkeypatch.setattr(model.forward_model.frag_proj, "forward", forbidden)
    torch.manual_seed(502)
    with _stream(model, cache, batches, reader, read_ahead=True) as stream:
        for i, (batch, pack) in enumerate(stream):
            assert all(a is b for a, b in zip(batch, batches[i], strict=True))
            assert pack.host_all is None and pack.nbytes > 0
            assert isinstance(pack.frozen_hit.payload, bytes)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actual = _step(model, cache, batch, pack)
            assert actual.keys() == expected[i].keys()
            for field in actual:
                assert torch.equal(expected[i][field], actual[field]), field
    assert cache.hits == 4 and cache.prefetched == 2 and cache.staged_bytes == cache.written


def test_reader_overlap_mixed_misses_and_truncation_are_ordered(frozen, monkeypatch, tmp_path):
    model, cache, bags = frozen
    # Truncation uses a separate per-batch generator. Populate only the first
    # and third slates at precisely the same per-batch seeds.
    model.joint_cfg = replace(model.joint_cfg, k_total=3, k_grad=1)
    with closing(FrozenGrid(model, cache.ms, cache.spectra, tmp_path)) as changed:
        model.frozen_grid = changed
        batches = [[replace(b)] for b in bags]
        expected = []
        with _stream(model, changed, batches) as stream:
            for i, (batch, pack) in enumerate(stream):
                expected.append((pack.batch_seed, pack.bag_cands[0].copy()))
                if i % 2 == 0:
                    with torch.no_grad():
                        model(batch, cache.ms, cache.spectra, prepacked_all=pack)

        done = threading.Event()
        main = threading.get_ident()
        probe = FrozenReader.probe

        def watched(self, packed):
            assert threading.get_ident() != main
            result = probe(self, packed)
            if packed.batch_seed == expected[2][0]:
                done.set()
            return result

        monkeypatch.setattr(FrozenReader, "probe", watched)
        with _stream(model, changed, batches, changed.reader(model._device(), 2)) as stream:
            for i, (batch, pack) in enumerate(stream):
                if i == 0:
                    assert done.wait(2)
                    before = batch[0].scan_instrument_ids
                    batch[0].scan_instrument_ids = np.asarray([1, 2])
                    with pytest.raises(ValueError, match="acquisition"):
                        model(batch, cache.ms, cache.spectra, prepacked_all=pack)
                    batch[0].scan_instrument_ids = before
                assert (pack.host_all is None) == (i % 2 == 0)
                assert pack.batch_seed == expected[i][0]
                np.testing.assert_array_equal(pack.bag_cands[0], expected[i][1])
                with torch.no_grad():
                    model(batch, cache.ms, cache.spectra, prepacked_all=pack)
        assert changed.hits == changed.prefetched == 2
        assert len(changed.index) == 4


def test_oversize_replay_skips_molecules_and_checks_precision_store_and_model(frozen):
    model, cache, bags = frozen
    batch = bags[:1]
    _prime(model, cache, batch)
    reader = cache.reader(model._device(), 2, budget_bytes=1)
    with pytest.raises(ValueError, match="depth"):
        _stream(model, cache, [batch], cache.reader(model._device(), 1))
    with _stream(model, cache, [batch], reader) as stream:
        _, pack = next(iter(stream))
    assert pack.host_all is None and pack.frozen_hit is not None and pack.nbytes == 0
    model(batch, cache.ms, cache.spectra, prepacked_all=pack)
    assert cache.hits == 1 and cache.prefetched == 0
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="precision"):
        model(batch, cache.ms, cache.spectra, prepacked_all=pack)
    with pytest.raises(ValueError, match="store"):
        model(batch, cache.ms, replace(cache.spectra), prepacked_all=pack)
    model.frozen_grid = None
    with pytest.raises(ValueError, match="no molecule pack"):
        model(batch, cache.ms, cache.spectra, prepacked_all=pack)
    model.frozen_grid = cache
    with torch.no_grad():
        next(model.forward_model.parameters()).add_(0.01)
    with pytest.raises(ValueError, match="changed"):
        model(batch, cache.ms, cache.spectra, prepacked_all=pack)


def test_revalidate_physical_hit_at_consume_and_check_worker_checksum(frozen):
    model, cache, bags = frozen
    suppressed = np.asarray([42.0])
    batch = [replace(bags[0], scan_suppressed_mz=[suppressed, None])]
    _prime(model, cache, batch)
    reader = cache.reader(model._device(), 2)
    with _stream(model, cache, [batch], reader) as stream:
        _, pack = next(iter(stream))
    assert cache.hits == 0
    hit = pack.frozen_hit
    with pytest.raises(ValueError, match="damaged"):
        replace(hit, payload=hit.payload[::-1])
    with pytest.raises(ValueError, match="damaged"):
        replace(hit, payload=bytearray(hit.payload))
    suppressed[0] += 1
    with pytest.raises(ValueError, match="key"):
        model(batch, cache.ms, cache.spectra, prepacked_all=pack)
    suppressed[0] -= 1
    cache.file.truncate(4)
    with _stream(model, cache, [batch], reader) as stream, pytest.raises(ValueError, match="damaged"):
        next(iter(stream))
    assert cache.hits == 0 and cache.active is None
