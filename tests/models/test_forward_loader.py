"""Forward training input pipeline: the epoch schedule is built once and the loader's batches are bit-identical
to collating that schedule in order; the validation set is collated once and replayed."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_forward import SMILES, ToySpectra, _shape

from casmi.forward.data import COSTS, Collator, pack_greedy
from casmi.forward.train import (
    MoleculeBatchSampler,
    Progress,
    ReplayLoader,
    StoreCollator,
    TrainConfig,
    make_loader,
    physical_updates,
)
from casmi.molstore import MolStore, build_store


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    out = tmp_path_factory.mktemp("loaderstore")
    build_store(SMILES * 3, out, workers=1)  # nine molecules
    store = MolStore(out)
    spectra = ToySpectra(store, np.random.default_rng(0))
    groups = {m: np.arange(3 * m, 3 * m + 3) for m in range(len(store))}
    cfg = TrainConfig()
    cfg.spectra_per_mol = 2  # sampling draws from the epoch's generator
    items = [(m, [3 * m, 3 * m + 1, 3 * m + 2]) for m in range(len(store))]
    shape = _shape(store, spectra, items)
    limits = shape.limits().copy()
    limits[COSTS.index("mols")] = 2  # several batches per epoch
    return store, spectra, groups, cfg, shape, limits


def sampler_of(toy, seed=7) -> MoleculeBatchSampler:
    store, spectra, groups, cfg, _, limits = toy
    s = MoleculeBatchSampler(groups, store, np.diff(spectra.peak_off), cfg, seed)
    s.limits = limits
    return s


def reference_buffers(toy, epoch: int, skip: int) -> list[np.ndarray]:
    """The epoch's batches from a fresh sampler, collated in order in this process."""
    store, spectra, _, _, shape, _ = toy
    fresh = sampler_of(toy)
    fresh.epoch = epoch
    collate = StoreCollator(store, Collator(spectra, shape, max_peaks=64))
    return [p["buf"].numpy() for i, b in enumerate(fresh.batches()) if i >= skip
            for p in collate([(i, b)])["parts"]]


def unpacked(s: MoleculeBatchSampler) -> list:
    """The epoch's batches as the sampler packed them, before `Schedule` flattens them."""
    items = s.items()
    ends = pack_greedy(s.costs(items), s.limits)
    return [items[a:b] for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True)]


def test_schedule_is_built_once_per_epoch(toy):
    s = sampler_of(toy)
    first = s.batches()
    assert s.batches() is first
    for epoch in (0, 1, 2):
        s.epoch = epoch
        assert list(s.batches()) == unpacked(s)
        assert s.batches()[-1] == unpacked(s)[-1] and s.batches()[1:] == unpacked(s)[1:]
    s.epoch = 0
    assert list(s.batches()) == list(first) and s.batches() is not first  # only the current epoch is kept
    assert len(first) > 2


@pytest.mark.parametrize("workers", [0, 2])
def test_loader_batches_are_bit_identical(toy, workers):
    """Across epochs and a mid-epoch resume, the training stream equals the schedule collated in order."""
    store, spectra, _, _, shape, _ = toy
    sampler = sampler_of(toy)
    loader = make_loader(sampler, store, Collator(spectra, shape, max_peaks=64), workers)
    per_epoch = len(sampler.batches())
    build = sampler.items

    def items_outside_workers():
        assert torch.utils.data.get_worker_info() is None, "a loader worker rebuilt the epoch schedule"
        return build()

    sampler.items = items_outside_workers
    progress = Progress(batches=1, in_epoch=1)  # resumed after the first batch
    got = [part["buf"].numpy() for part, _, _ in physical_updates(loader, sampler, progress, 1 + 2 * per_epoch)]
    want = reference_buffers(toy, 0, 1) + reference_buffers(toy, 1, 0) + reference_buffers(toy, 2, 0)[:1]
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b)


def test_replay_loader_collates_once():
    passes = []

    class Once:
        def __iter__(self):
            passes.append(1)
            return iter([{"index": i, "parts": [{"buf": torch.full((4,), i)}]} for i in range(3)])

    replay = ReplayLoader(Once())
    first = [p["buf"] for item in replay for p in item["parts"]]
    second = [p["buf"] for item in replay for p in item["parts"]]
    assert len(passes) == 1
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
