"""The per-epoch input proof of a training run (`casmi.input_digest`): deterministic for the same inputs, changed by
any changed sampling decision, byte or batch order, carried across a resume, and read back by a replay's check."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from inverse_toys import ToyMolecules, ToySpectra, fp_store

from casmi.input_digest import FOLD, InputDigest, checksum, compare, fold, main, plan_key, read_records, words
from casmi.inverse.data import InverseShape, MolBatch
from casmi.spectra import MAX_CE_VALUES


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return fp_store(tmp_path_factory.mktemp("fp"))


def _buffers(n: int = 3, size: int = 4096, seed: int = 0) -> list[torch.Tensor]:
    rng = np.random.default_rng(seed)
    return [torch.from_numpy(rng.integers(0, 256, size, dtype=np.uint8)) for _ in range(n)]


def _keys(n: int = 3) -> list[bytes]:
    return [plan_key(0, b, (np.arange(8) + b, np.array([b, b + 1]))) for b in range(n)]


def _epoch(buffers, keys, epoch: int = 0) -> dict:
    d = InputDigest("cpu")
    for buf, key in zip(buffers, keys, strict=True):
        d.observe(buf)
        d.index(key)
    return d.close(epoch, len(buffers))


def test_the_same_inputs_give_the_same_record_and_the_digest_restarts_after_each_epoch():
    a = _epoch(_buffers(), _keys())
    assert a == _epoch(_buffers(), _keys())
    d = InputDigest("cpu")
    for _ in range(2):  # two epochs of the same batches through one instance: the second starts afresh
        for buf, key in zip(_buffers(), _keys(), strict=True):
            d.observe(buf)
            d.index(key)
        assert d.close(0, 3) == a
    assert a["batches"] == 3 and a["first_index"] == 0 and len(a["index_blake2b"]) == 64 and len(a["content_fold"]) == 16


def test_a_changed_byte_word_order_batch_order_or_plan_changes_its_digest():
    buffers, keys = _buffers(), _keys()
    base = _epoch(buffers, keys)

    byte = [b.clone() for b in buffers]
    byte[1][1000] ^= 1
    changed = _epoch(byte, keys)
    assert changed["content_fold"] != base["content_fold"] and changed["index_blake2b"] == base["index_blake2b"]

    swapped = [b.clone() for b in buffers]
    w = swapped[2].view(torch.int32)
    w[[3, 700]] = w[[700, 3]]
    assert not torch.equal(swapped[2], buffers[2])
    assert _epoch(swapped, keys)["content_fold"] != base["content_fold"]

    reordered = _epoch(buffers[::-1], keys)  # the same batches in another order, under the same plans
    assert reordered["content_fold"] != base["content_fold"]
    assert _epoch(buffers[::-1], keys[::-1])["index_blake2b"] != base["index_blake2b"]
    assert _epoch(buffers[:2], keys[:2])["content_fold"] != base["content_fold"]  # a skipped batch
    zeros = [torch.zeros(64, dtype=torch.uint8)] * 2  # all-zero batches still move the chain, one per batch
    assert _epoch(zeros[:1], keys[:1])["content_fold"] != _epoch(zeros, keys[:2])["content_fold"]

    plans = list(keys)
    plans[1] = plan_key(0, 1, (np.arange(8) + 1, np.array([1, 3])))  # one sampled row differs
    replanned = _epoch(buffers, plans)
    assert replanned["index_blake2b"] != base["index_blake2b"] and replanned["content_fold"] == base["content_fold"]
    # The key binds the epoch, the index, every array's dtype and shape, and absent arrays.
    arrays = (np.arange(8), None)
    assert len({plan_key(0, 0, arrays), plan_key(1, 0, arrays), plan_key(0, 1, arrays),
                plan_key(0, 0, (np.arange(8, dtype=np.int32), None)), plan_key(0, 0, (np.arange(8).reshape(2, 4), None)),
                plan_key(0, 0, (np.arange(8),))}) == 6


def test_no_single_word_change_leaves_a_batch_checksum_unchanged():
    """checksum moves by weight * delta mod 2**64 with an odd weight: never 0 for a nonzero delta."""
    w = torch.from_numpy(np.random.default_rng(1).integers(-2**31, 2**31, 257, dtype=np.int64).astype(np.int32))
    base = int(checksum(w))
    for i in (0, 1, 128, 256):
        for delta in (1, 2, 2**16, 2**31 - 1, -2**31 + 7):
            v = w.clone()
            v[i] = int((int(v[i]) + delta + 2**31) % 2**32 - 2**31)
            if not torch.equal(v, w):
                assert int(checksum(v)) != base, (i, delta)
    # The fold is Horner's rule over the batches mod 2**64.
    acc = torch.zeros((), dtype=torch.int64)
    acc = fold(fold(acc, w), w)
    assert int(acc) % 2**64 == (base * FOLD + base) % 2**64
    # A buffer whose length is no multiple of 4 is read byte by byte.
    odd = torch.arange(7, dtype=torch.uint8)
    assert words(odd).tolist() == list(range(7))


def test_a_resumed_epoch_continues_its_checkpointed_digest():
    buffers, keys = _buffers(5), _keys(5)
    whole = _epoch(buffers, keys)
    first = InputDigest("cpu")
    for buf, key in zip(buffers[:2], keys[:2], strict=True):
        first.observe(buf)
        first.index(key)
    state = json.loads(json.dumps(first.state()))  # as a checkpoint holds it
    resumed = InputDigest("cpu")
    resumed.load(state, in_epoch=2)
    for buf, key in zip(buffers[2:], keys[2:], strict=True):
        resumed.observe(buf)
        resumed.index(key)
    assert resumed.close(0, 5) == whole
    older = InputDigest("cpu")
    older.load(None, in_epoch=2)  # a checkpoint from before the digest, or one that disagrees with the cursor
    assert older.first == 2
    older.load(state, in_epoch=3)
    assert older.first == 3 and older.batches == 0


def _runs(tmp_path, name: str, records: list[dict]):
    path = tmp_path / name / "inputs.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r | {"attempt": name}) + "\n" for r in records))
    return path


def test_a_replay_check_names_the_epochs_whose_inputs_differ(tmp_path, capsys):
    e0, e1 = _epoch(_buffers(), _keys(), 0), _epoch(_buffers(seed=1), _keys(), 1)
    reference = _runs(tmp_path, "ref", [e0, e1, e1])  # epoch 1 written twice by a resumed session: agreeing
    same = _runs(tmp_path, "same", [e0, e1])
    other = _runs(tmp_path, "other", [e0, e1 | {"content_fold": "0" * 16}])
    assert compare(reference, same) == []
    assert compare(reference, other) == ["epoch 1: differs in content_fold"]
    main([str(reference), str(same)])
    assert "identical over epochs [0, 1]" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="epoch 1: differs in content_fold"):
        main([str(reference), str(other)])
    partial = _runs(tmp_path, "partial", [e0 | {"first_index": 2}])
    assert compare(reference, partial) == ["epoch 0: a partial record (resumed without its digest state) proves nothing"]
    # A whole and a partial record of one epoch (a run extended past a mid-epoch end): the whole one stands.
    extended = _runs(tmp_path, "extended", [e0 | {"first_index": 2, "content_fold": "1" * 16}, e0, e1])
    assert read_records(extended)[0] == e0 and compare(reference, extended) == []
    assert compare(reference, _runs(tmp_path, "later", [e0 | {"last_step": 99}])) == ["epoch 0: differs in last_step"]
    conflicting = _runs(tmp_path, "conflicting", [e0, e0 | {"index_blake2b": "0" * 64}])
    with pytest.raises(ValueError, match="recorded twice"):
        read_records(conflicting)


def test_the_trainers_keyed_batches_give_the_same_digests_for_the_same_seed(store):
    """Two samplers of the same config and seed, collated on the host, give the same epoch records; another seed
    gives other plans and other bytes."""
    from casmi.inverse.collate import HostCollator
    from casmi.inverse.train import ContrastiveBatches, InverseTrainConfig

    class Mols(ToyMolecules):
        def fp_lengths(self, src, rows):
            return np.full(len(src), 4)

        def atoms(self, src, rows):
            return np.full(len(src), 3)

        def formula_of(self, src, rows):
            return np.zeros((len(src), 1), np.int16)

        def foreign_rows(self, m, train=True):
            return np.zeros(0, np.int64)

        def batch(self, src, rows, slots):
            return MolBatch(self.store.gather(np.zeros(len(src), np.int64)), slots, self._per_source(self.hashes, src, rows))

    spectra = ToySpectra(30, np.random.default_rng(3))
    groups = {m: np.array([3 * m, 3 * m + 1, 3 * m + 2]) for m in range(10)}
    cfg = InverseTrainConfig(batch_mols=2, decoys=4, hard=0, mined=0, foreign=0)
    shape = InverseShape(spectra=2, rows=2, row_len=40, peaks=32, mols=2 * 5 + 1, entries=4096, ce_values=MAX_CE_VALUES)

    def records(seed: int) -> list[dict]:
        mols = Mols(store=store)
        ds = ContrastiveBatches(groups, mols, cfg, seed)
        ds.shape = shape
        collator, digest, out = HostCollator(shape, spectra, mols), InputDigest("cpu"), []
        for epoch in range(2):
            ds.epoch = epoch
            pairs = list(ds.batches(collator, 0, len(ds)))
            for (b, buf, key), (b2, buf2) in zip(ds.keyed_batches(collator, 0, len(ds)), pairs, strict=True):
                assert b == b2 and torch.equal(buf, buf2)
                digest.observe(buf)
                digest.index(key)
            out.append(digest.close(epoch, (epoch + 1) * len(ds)))
        return out

    first = records(0)
    assert first == records(0)
    assert first[0]["index_blake2b"] != first[1]["index_blake2b"]  # each epoch has its own order
    other = records(1)
    assert all(a["index_blake2b"] != b["index_blake2b"] and a["content_fold"] != b["content_fold"]
               for a, b in zip(first, other, strict=True))


def test_a_graphed_step_shows_each_loaded_batch_to_its_observer_before_the_body(monkeypatch):
    """`after_load` sees every call's loaded buffer once, eager, capturing and replaying alike, before the body."""
    from types import SimpleNamespace

    import casmi.cuda_graph as graphs

    order = []
    monkeypatch.setattr(torch.cuda, "Stream", lambda: object())
    monkeypatch.setattr(graphs, "eager", lambda fn, stream: fn())
    monkeypatch.setattr(graphs, "capture", lambda fn, pool: SimpleNamespace(replay=fn))

    class Step(graphs.GraphedStep):
        def _body(self):
            order.append(("body", self.batch.buf))

    batch = SimpleNamespace(buf=None)
    batch.load = lambda buf: setattr(batch, "buf", buf)
    step = Step(batch, warmup=1)
    step.after_load = lambda buf: order.append(("seen", buf))
    for item in range(3):
        step(item)
    assert order == [(kind, i) for i in range(3) for kind in ("seen", "body")]


@pytest.mark.gpu
def test_the_device_fold_matches_the_host_fold_and_queues_no_sync():
    """The compiled CUDA fold gives the CPU's integers on an S1-A-sized batch, and observing queues work without a
    host sync (only `close` reads back)."""
    rng = np.random.default_rng(0)
    host = [torch.from_numpy(rng.integers(0, 256, 64 << 20, dtype=np.uint8)) for _ in range(2)]
    cpu, gpu = InputDigest("cpu"), InputDigest("cuda")
    for buf in host:
        cpu.observe(buf)
    device = [b.cuda() for b in host]
    gpu.observe(device[0])  # compiles
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        gpu.observe(device[1])
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert gpu.close(0, 2) == cpu.close(0, 2)
