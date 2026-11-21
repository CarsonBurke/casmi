"""Read sparse packed-fingerprint rows with bounded concurrent disk requests."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
import os
from pathlib import Path

import numpy as np

from casmi.cache import page_spans

# Btrfs compression works in extents of up to 128 KiB. Closely spaced
# requests share one read and never put an entire file in memory.
_EXTENT = 128 << 10
_MAX_READ = 8 << 20


class PackedStore:
    def __init__(self, path: Path, workers: int):
        self.path = path
        header = np.load(path, mmap_mode="r")
        if header.ndim != 2 or header.dtype != np.uint64 or not header.flags.c_contiguous:
            raise ValueError(f"{path} is not a row-major packed fingerprint store")
        self.offset = header.offset
        self.shape = header.shape
        self.stride = header.strides[0]
        self.workers = workers
        self.file_bytes = path.stat().st_size

    def take(self, rows):
        """Return ascending, unique physical rows, touching only their byte spans."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.ndim != 1 or (len(rows) and (rows[0] < 0 or rows[-1] >= self.shape[0]
                                            or np.any(np.diff(rows) <= 0))):
            raise ValueError("packed row indices must be ascending, unique and in range")
        result = np.empty((len(rows), self.shape[1]), np.uint64)
        starts = self.offset + rows * self.stride
        first = starts // _EXTENT * _EXTENT
        last = (starts + self.stride + _EXTENT - 1) // _EXTENT * _EXTENT
        spans = zip(*page_spans(first, last, gap=0), strict=True)

        fd = os.open(self.path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)

            def read(span):
                start, stop = span
                left, right = np.searchsorted(starts, [start, stop])
                if left == right:
                    return
                # A packed row can straddle a read boundary.
                end = min(self.file_bytes, max(stop, int(starts[right - 1] + self.stride)))
                block = bytearray(end - start)
                view = memoryview(block)
                count = 0
                while count < len(block):
                    received = os.preadv(fd, [view[count:]], start + count)
                    if received == 0:
                        raise OSError(f"short read from {self.path}")
                    count += received
                initial = int((self.offset - start) % self.stride)
                values = np.frombuffer(block, np.uint64, count=((len(block) - initial) // self.stride)
                                       * self.shape[1], offset=initial).reshape(-1, self.shape[1])
                result[left:right] = values[(starts[left:right] - start - initial) // self.stride]

            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                tasks = ((left, min(left + _MAX_READ, end))
                         for start, end in spans for left in range(start, end, _MAX_READ))
                pending = {pool.submit(read, task) for task in islice(tasks, self.workers * 2)}
                while pending:
                    completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for task in completed:
                        task.result()
                    pending.update(pool.submit(read, task) for task in islice(tasks, len(completed)))
        finally:
            os.close(fd)
        return result
