"""Exact Morgan-family exclusion using a Jaccard prefix index."""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from casmi.fingerprint_bits import _popcount


@njit(cache=True)
def _ranked_bits(words, order, result):
    count = 0
    for word_id, value in enumerate(words):
        while value:
            lower = (value - np.uint64(1)) & ~value
            result[count] = order[64 * word_id + _popcount(lower)]
            count += 1
            value &= value - np.uint64(1)
    result[:count].sort()
    return count


@njit(cache=True)
def _prefix(bits, numerator, denominator):
    return bits - (numerator * bits + denominator - 1) // denominator + 1


@njit(cache=True)
def _postings(reference, order, numerator, denominator, bit_counts):
    offsets = np.zeros(len(reference) + 1, np.int64)
    for row in range(len(reference)):
        n = bit_counts[row]
        offsets[row + 1] = offsets[row] + (_prefix(n, numerator, denominator) if n else 0)
    ranks = np.empty(offsets[-1], np.int16)
    ranked_bits = np.empty(len(order), np.int16)
    for row in range(len(reference)):
        _ranked_bits(reference[row], order, ranked_bits)
        lo, hi = offsets[row], offsets[row + 1]
        ranks[lo:hi] = ranked_bits[:hi - lo]
    return ranks, offsets


@njit(parallel=True, cache=True)
def _mask(candidates, reference, order, offsets, posting_rows, bit_counts, numerator, denominator, workers):
    veto = np.zeros(len(candidates), np.bool_)
    for stripe in prange(workers):
        begin = len(candidates) * stripe // workers
        end = len(candidates) * (stripe + 1) // workers
        last_seen = np.full(len(reference), -1, np.int32)
        ranked = np.empty(len(order), np.int16)
        for row in range(begin, end):
            candidate = candidates[row]
            count = _ranked_bits(candidate, order, ranked)
            if count == 0:
                continue
            prefix_len = _prefix(count, numerator, denominator)
            for at in range(prefix_len):
                bit = ranked[at]
                for ref_id in posting_rows[offsets[bit]:offsets[bit + 1]]:
                    if last_seen[ref_id] == row:
                        continue
                    last_seen[ref_id] = row
                    ref_count = bit_counts[ref_id]
                    upper = max(count, ref_count)
                    if min(count, ref_count) * denominator < numerator * upper:
                        continue
                    needed = (numerator * (count + ref_count) + numerator + denominator - 1) // (
                        numerator + denominator
                    )
                    intersection = 0
                    for c_word, r_word in zip(candidate, reference[ref_id]):
                        intersection += _popcount(c_word & r_word)
                    if intersection >= needed:
                        veto[row] = True
                        break
                if veto[row]:
                    break
    return veto


@dataclass(frozen=True)
class FamilyIndex:
    """Return whether any held fingerprint reaches the exact rational threshold."""

    reference: np.ndarray
    order: np.ndarray
    offsets: np.ndarray
    posting_rows: np.ndarray
    bit_counts: np.ndarray
    numerator: int = 7
    denominator: int = 10

    @classmethod
    def build(cls, reference, numerator=7, denominator=10):
        reference = np.ascontiguousarray(reference, dtype=np.uint64)
        if reference.ndim != 2 or not 0 < numerator <= denominator or reference.shape[1] * 64 > 32767:
            raise ValueError("invalid packed fingerprints or Jaccard threshold")
        n_bits = reference.shape[1] * 64
        popularity = np.unpackbits(reference.view(np.uint8), axis=1, bitorder="little").sum(axis=0)
        order = np.empty(n_bits, dtype=np.int16)
        order[np.argsort(popularity, kind="stable")] = np.arange(n_bits, dtype=np.int16)
        bit_counts = np.bitwise_count(reference).sum(axis=1, dtype=np.int32)
        ranks, row_offsets = _postings(reference, order, numerator, denominator, bit_counts)
        posting_rows = np.repeat(np.arange(len(reference), dtype=np.int32), np.diff(row_offsets))
        offsets = np.r_[0, np.cumsum(np.bincount(ranks, minlength=n_bits))]
        return cls(reference, order, offsets, posting_rows[np.argsort(ranks, kind="stable")],
                   bit_counts, numerator, denominator)

    def excludes(self, candidates, workers):
        candidates = np.ascontiguousarray(candidates, dtype=np.uint64)
        if candidates.ndim != 2 or candidates.shape[1] != self.reference.shape[1] or workers < 1:
            raise ValueError("fingerprint width or worker count differs from the guard contract")
        return _mask(candidates, self.reference, self.order, self.offsets, self.posting_rows,
                     self.bit_counts, self.numerator, self.denominator, workers)
