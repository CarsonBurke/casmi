"""Read FIT composition ranges directly into the existing pair of pinned DMA buffers."""

from __future__ import annotations

import json
import os
from contextlib import ExitStack, contextmanager
from time import perf_counter

from scripts.discovery import rel_bank as bank
from scripts.discovery.refit_catalogue import _check as require
from scripts.discovery.refit_model_catalogue import PackedReader
from scripts.discovery.refit_model_catalogue import Stream as DeviceStream


def _verify(handle, proof):
    st = os.fstat(handle.fileno())
    require(
        st.st_nlink == 1
        and not st.st_mode & 0o222
        and (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        == (proof["dev"], proof["ino"], proof["bytes"], proof["mtime"], proof["ctime"]),
        "changed projection descriptor",
    )


def _check(readers, proofs):
    for reader, proof in zip(readers, proofs, strict=True):
        _verify(reader.file, proof)


def direct(bits, readers, lo, dest):
    """Split only at a change of source file or a physical gap in the same file."""
    hi = lo + len(dest)
    require(
        0 <= lo <= hi <= len(bits)
        and dest.dtype == bits.dtype
        and dest.shape == (len(dest), bank.WIDTH)
        and dest.flags.c_contiguous,
        "invalid packed interval or buffer",
    )
    k = int(bits._off.searchsorted(lo, side="right")) - 1
    pos = lo
    while pos < hi:
        end = min(hi, bits._off[k + 1])
        reader = readers[int(bits._source[k])]
        reader.read(pos + bits._delta[k], dest[pos - lo : end - lo])
        pos, k = end, k + 1


@contextmanager
def open_readers(bits):
    """Validate the descriptors themselves, even if a path changed since bank open."""
    require(isinstance(bits, bank.Packed), "expected the composite FIT bank")
    extra = json.loads(bank.original._small(bank.ROOT, "receipt.json", bank.RECEIPT_SHA))
    _, shared = bank.replay._proof()
    proofs = (extra["bits"], shared["bits"])
    with ExitStack() as stack:
        readers = [stack.enter_context(PackedReader(x)) for x in bits._data]
        _check(readers, proofs)
        yield readers
        _check(readers, proofs)


class Stream(DeviceStream):
    """Same transfer schedule and CUDA event ownership as the one-file stream."""

    def read(self, lo, hi):
        with open_readers(self.bits) as readers:
            for i, (a, b, span) in enumerate(self.layout.tiles(lo, hi)):
                p = i % 2
                if self.live[p]:
                    self.ready[p].synchronize()
                dest = self.host[p, : b - a]
                before = perf_counter()
                direct(self.bits, readers, a, dest.numpy())
                self.read_seconds += perf_counter() - before
                device = dest.to("cuda", non_blocking=True)
                self.ready[p].record()
                self.live[p] = True
                yield a, b, span, device
