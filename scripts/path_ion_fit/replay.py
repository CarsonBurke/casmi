"""Bounded pinned replay of the signed compressed native tapes."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

from casmi.compile_cache import grant


def replay_buffers(steps, count, workers):
    # Process loaders accumulate shared-memory tensor transports on W1's
    # 5,737-buffer tape. Zstd decode is native and releases the GIL. Bound
    # this replay to two futures and copy only pinned local buffers.
    workers = max(1, min(2, workers, grant()))
    indices = iter(range(count))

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
