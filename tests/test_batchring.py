"""`casmi.batchring.BatchRing`: items in order, each in a zeroed slot of its own size; slots reused only once
released; a slow item holds up its own worker alone; worker failures surface in the consumer; an abandoned
iteration leaves no worker behind; `uploads` hands each item's device copy, its buffers reused only once the
consumer's work on them has run."""

import multiprocessing as mp
import os
import time

import numpy as np
import pytest
import torch

from casmi.batchring import BatchRing

CPU = torch.device("cpu")


def content(j: int, size: int) -> np.ndarray:
    """Item j's bytes: its first half a pattern, the rest left to the ring's zeroing."""
    out = np.zeros(size, np.uint8)
    out[: size // 2] = (np.arange(size // 2) * 7 + j) % 251 + 1
    return out


def fill(j: int, buf: np.ndarray) -> None:
    half = len(buf) // 2
    buf[:half] = content(j, len(buf))[:half]


@pytest.mark.parametrize("dynamic", [True, False])
@pytest.mark.parametrize(("workers", "slots"), [(1, 2), (3, None), (4, 4), (2, 6), (4, 2), (2, 3)])
def test_every_item_arrives_in_order_whole_and_zero_padded(workers, slots, dynamic):
    # Sizes rise and fall, so a slot is refilled by a smaller item after a larger one: its tail must read zeros.
    # Slots fewer than workers, or not a multiple of them, only leave workers waiting for a turn.
    sizes = np.array([5000, 9000, 300, 8192, 1, 7000, 4096, 9000, 20, 6000, 3000], np.int64)
    seen = []
    for j, buf in BatchRing(sizes, fill, workers, CPU, slots=slots, dynamic=dynamic):
        assert buf.dtype == torch.uint8 and buf.shape == (sizes[j],)
        np.testing.assert_array_equal(buf.numpy(), content(j, int(sizes[j])))
        seen.append(j)
    assert seen == list(range(len(sizes)))


@pytest.mark.parametrize(("workers", "slots"), [(1, 2), (3, 3)])
def test_a_yielded_buffer_holds_until_after_its_successor_is_yielded(workers, slots):
    # One item of grace: item j's buffer is intact while the consumer holds j + 1.
    sizes = np.full(12, 4096, np.int64)
    held = []
    for j, buf in BatchRing(sizes, fill, workers, CPU, slots=slots):
        held.append((j, buf))
        if len(held) == 2:
            k, old = held.pop(0)
            np.testing.assert_array_equal(old.numpy(), content(k, 4096))


@pytest.mark.parametrize("dynamic", [True, False])
def test_ahead_runs_once_for_every_item_before_it_is_filled(tmp_path, dynamic):
    sizes = np.full(9, 64, np.int64)
    log = tmp_path / "log"

    def ahead(j):
        with open(log, "a") as f:
            f.write(f"ahead {j}\n")

    def logged_fill(j, buf):
        with open(log, "a") as f:
            f.write(f"fill {j}\n")
        fill(j, buf)

    list(BatchRing(sizes, logged_fill, 2, CPU, ahead=ahead, dynamic=dynamic))
    lines = log.read_text().split("\n")[:-1]
    for j in range(len(sizes)):
        assert lines.count(f"ahead {j}") == 1 and lines.index(f"ahead {j}") < lines.index(f"fill {j}")


def test_a_failing_worker_raises_in_the_consumer():
    def broken(j, buf):
        if j == 5:
            raise ValueError("batch five overflowed")
        fill(j, buf)

    with pytest.raises(RuntimeError, match="batch five overflowed"):
        for _ in BatchRing(np.full(10, 128, np.int64), broken, 2, CPU):
            pass


def test_a_worker_failing_with_a_huge_message_still_raises():
    # A traceback past the pipe's buffer must not block the failing worker before the consumer reads it.
    def broken(j, buf):
        if j == 2:
            raise ValueError("y" * 200_000)
        fill(j, buf)

    with pytest.raises(RuntimeError, match="yyyy"):
        for _ in BatchRing(np.full(8, 128, np.int64), broken, 2, CPU):
            pass


TURN_LOCK = None  # in a worker: the slots' turn lock (`KeepsTheTurnLock`)


class KeepsTheTurnLock(BatchRing):
    def _work(self, w, pool, turn, cond, *rest):
        global TURN_LOCK
        TURN_LOCK = cond
        super()._work(w, pool, turn, cond, *rest)


def dies_holding_the_turn_lock(j, buf):
    if j == 3:  # as the OOM killer would kill a worker that holds it
        TURN_LOCK.acquire()
        os._exit(9)
    fill(j, buf)


def test_a_worker_killed_holding_the_turn_lock_fails_the_ring():
    # The consumer waits for the lock (to release a slot) as it waits for items, checking on its workers: not forever.
    with pytest.raises(RuntimeError, match="exit code 9"):
        for _ in KeepsTheTurnLock(np.full(12, 128, np.int64), dies_holding_the_turn_lock, 2, CPU):
            pass


def test_an_abandoned_iteration_stops_its_workers():
    ring = iter(BatchRing(np.full(50, 4096, np.int64), fill, 3, CPU, slots=3))
    next(ring)
    assert mp.active_children()
    ring.close()
    assert not mp.active_children()


@pytest.mark.parametrize(("workers", "slots"), [(1, 1), (4, 1)])
def test_slots_fewer_than_two_are_refused(workers, slots):
    with pytest.raises(ValueError, match="two slots"):
        BatchRing(np.full(3, 8, np.int64), fill, workers, CPU, slots=slots)


def slow_first(j, buf):
    if j == 0:
        time.sleep(1.0)
    fill(j, buf)


@pytest.mark.parametrize("dynamic", [True, False])
def test_a_slow_item_holds_up_its_own_worker_alone(dynamic):
    """Item 0 takes a second. Claimed dynamically, the other two workers fill the items after it meanwhile, as far as
    the slots allow (2 x 3 workers: items 1-5); dealt statically, worker 0's later items (3, then 6) wait behind it.
    Either way the items arrive whole and in order, and every item's timeline is stamped in order."""
    sizes = np.full(9, 256, np.int64)
    ring = BatchRing(sizes, slow_first, 3, CPU, dynamic=dynamic)
    for j, buf in ring:
        np.testing.assert_array_equal(buf.numpy(), content(j, 256))
    t = ring.timeline()
    assert (t["claimed"] > 0).all() and (t["fill_cpu"] >= 0).all()
    assert (t["claimed"] <= t["slot"]).all() and (t["slot"] <= t["filled"]).all() and (t["filled"] <= t["taken"]).all()
    assert len(set(t["pid"].tolist())) == 3 and os.getpid() not in t["pid"].tolist()
    if dynamic:
        assert (t["filled"][1:6] < t["filled"][0]).all()
        assert t["pid"][3] != t["pid"][0]
    else:
        assert t["filled"][3] > t["filled"][0] and t["pid"][3] == t["pid"][0]


def test_dynamic_and_static_claims_yield_the_same_items():
    sizes = np.array([5000, 9000, 300, 8192, 1, 7000, 4096, 9000, 20, 6000, 3000] * 3, np.int64)
    runs = [[(j, buf.clone()) for j, buf in BatchRing(sizes, fill, 3, CPU, dynamic=d)] for d in (True, False)]
    assert [j for j, _ in runs[0]] == [j for j, _ in runs[1]] == list(range(len(sizes)))
    for (_, a), (_, b) in zip(*runs, strict=True):
        assert torch.equal(a, b)


def test_no_items_start_no_workers():
    assert list(BatchRing(np.zeros(0, np.int64), fill, 2, CPU)) == []
    assert list(BatchRing(np.zeros(0, np.int64), fill, 2, CPU).uploads()) == []
    assert not mp.active_children()


def test_iteration_starts_the_workers_before_the_first_request():
    ring = BatchRing(np.full(6, 64, np.int64), fill, 2, CPU)
    for start in (iter, BatchRing.uploads):
        items = start(ring)
        assert len(mp.active_children()) == 2  # collating already, as a lookahead's ring must
        items.close()
        assert not mp.active_children()


def test_cpu_uploads_are_the_host_buffers():
    sizes = np.array([300, 9000, 1, 4096, 7000], np.int64)
    seen = []
    for j, host, device in BatchRing(sizes, fill, 2, CPU).uploads():
        assert device is host
        np.testing.assert_array_equal(host.numpy(), content(j, int(sizes[j])))
        seen.append(j)
    assert seen == list(range(len(sizes)))


@pytest.mark.gpu
def test_pinned_slots_are_reused_only_after_the_device_has_read_them():
    # The device is held busy before each non-blocking copy out of a yielded slot, so the host runs well ahead of
    # it: a slot released before its copy ran would be overwritten by a later item first.
    device = torch.device("cuda")
    sizes = np.array([1 << 20, 3 << 18, 1 << 20, 1 << 19] * 6, np.int64)
    got = []
    for j, buf in BatchRing(sizes, fill, 2, device, slots=2):
        assert buf.is_pinned()
        torch.cuda._sleep(20_000_000)
        dev = torch.empty(int(sizes[j]), dtype=torch.uint8, device=device)
        dev.copy_(buf, non_blocking=True)
        got.append(dev)
    for j, dev in enumerate(got):
        np.testing.assert_array_equal(dev.cpu().numpy(), content(j, int(sizes[j])))


@pytest.mark.gpu
def test_uploaded_buffers_are_reused_only_after_the_consumer_work_queued_on_them():
    # The consumer queues a long sleep and then a read of each device buffer, so the host (and the copy stream) run
    # ahead of the reads: a device buffer refilled before its read ran, or a host slot refilled before its copy ran,
    # would show in a read.
    device = torch.device("cuda")
    sizes = np.array([1 << 20, 3 << 18, 1 << 20, 1 << 19] * 6, np.int64)
    got = []
    for _, host, dev in BatchRing(sizes, fill, 2, device, slots=2).uploads():
        assert host.is_pinned() and dev.device.type == "cuda" and dev.shape == host.shape
        torch.cuda._sleep(20_000_000)
        got.append(dev.clone())
    for j, dev in enumerate(got):
        np.testing.assert_array_equal(dev.cpu().numpy(), content(j, int(sizes[j])))
