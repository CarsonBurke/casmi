"""Bounded pinned replay of the signed compressed native tapes."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

from casmi.compile_cache import grant


def replay_buffers(steps, count, workers, *, order=None):
    workers = max(1, min(2, workers, grant()))
    if order is not None and len(order) != count:
        raise ValueError("replay schedule width differs from the sealed tape")
    indices = iter(range(count) if order is None else map(int, order))

    def load(i):
        buf = steps.load(i, int(steps.nbytes[i]))
        return i, int(steps.bucket[i]), buf.pin_memory()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(load, i) for _, i in zip(range(workers), indices, strict=False))
        while pending:
            done = pending.popleft().result()
            i = next(indices, None)
            if i is not None:
                pending.append(pool.submit(load, i))
            yield done
