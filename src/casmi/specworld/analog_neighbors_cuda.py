"""Exact acquisition-conditioned fingerprint retrieval on a CUDA-resident V4 bank."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import triton
import triton.language as tl

from casmi.specworld.analog_neighbors import NeighbourIndex


@triton.jit
def _tile_topk(bank, counts, components, folds, eligible, candidate, query_counts, blocked, held, exact,
               output, n_donors, n_slots, minimum, WORDS: tl.constexpr, BLOCK: tl.constexpr, K: tl.constexpr):
    query = tl.program_id(0)
    tile = tl.program_id(1)
    position = tile * BLOCK + tl.arange(0, BLOCK)
    donor = tl.load(eligible + position, position < n_donors, other=0)
    n = tl.load(counts + donor)
    q = tl.load(query_counts + query)
    authorized = ((position < n_donors) & (q > 0) & (donor != tl.load(exact + query))
                  & (tl.load(components + donor) != tl.load(blocked + query))
                  & (tl.load(folds + donor) != tl.load(held + query))
                  & (tl.minimum(n, q) >= minimum * tl.maximum(n, q)))
    word = tl.arange(0, WORDS)
    fingerprint = tl.load(candidate + query * WORDS + word)
    donor_words = tl.load(bank + donor[:, None] * WORDS + word[None, :], authorized[:, None], other=0)
    intersect_count = tl.inline_asm_elementwise(
        "popc.b64 $0, $1;", constraints="=r,l", args=[fingerprint[None, :] & donor_words],
        dtype=tl.int32, is_pure=True, pack=1,
    )
    common = tl.sum(intersect_count, 1)
    similarity = tl.div_rn(common.to(tl.float32), tl.maximum(n + q - common, 1).to(tl.float32))
    # With at most 2,048 bits, distinct intersection/union fractions
    # are separated by > 2^-22. Float32 preserves their order and ties.
    rank = (similarity.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (0x7FFF_FFFF - donor).to(tl.int64)
    rank = tl.where(authorized & (similarity >= minimum), rank, 0)
    for i in tl.static_range(K):
        best = tl.max(rank, 0)
        tl.store(output + query * n_slots + tile * K + i, best)
        rank = tl.where(rank == best, 0, rank)


class CudaNeighbourIndex:
    """Run exact candidate-side retrieval in bounded chunks, with host-precision winning scores."""

    def __init__(self, index: NeighbourIndex, device):
        if index.fingerprint.ndim != 2 or index.fingerprint.shape[1] != 32:
            raise ValueError("the CUDA index expects the shared 2,048-bit V4 fingerprints")
        self.index = index
        self.device = torch.device(device)
        self.bank = torch.from_numpy(np.array(index.fingerprint.view(np.int64), copy=True)).to(self.device)
        self.counts = self._tensor(index.bit_count)
        self.components = self._tensor(index.component)
        self.folds = self._tensor(index.fold)
        self._lanes = OrderedDict()

    def _tensor(self, values):
        array = np.asarray(values, dtype=np.int32)
        return torch.from_numpy(array if array.flags.writeable else array.copy()).to(self.device)

    def _lane(self, scans):
        if scans.flags.writeable:
            return self._tensor(np.flatnonzero(scans >= 0))
        identity = id(scans)
        if identity in self._lanes:
            self._lanes.move_to_end(identity)
        else:
            active = np.flatnonzero(scans >= 0)
            self._lanes[identity] = (scans, self._tensor(active))
            if len(self._lanes) > 64:
                self._lanes.popitem(last=False)
        return self._lanes[identity][1]

    def query(self, candidates, scans, blocked_component, held_fold, exact_owner, *, k, minimum):
        if k != 4 or minimum != .5:
            return self.index.query(candidates, scans, blocked_component, held_fold, exact_owner, k=k, minimum=minimum)
        active = self._lane(scans)
        owners = np.full((len(candidates), k), -1, np.int32)
        physical = np.full_like(owners, -1)
        scores = np.zeros(owners.shape, np.float64)
        if not len(candidates) or not len(active):
            return owners, physical, scores
        query_count = np.bitwise_count(candidates).sum(-1, dtype=np.int32)
        block = 256
        n_tiles = triton.cdiv(len(active), block)
        slots = n_tiles * k
        fingerprints = torch.from_numpy(np.ascontiguousarray(candidates.view(np.int64))).to(self.device)
        counts, blocked, held, exact = map(self._tensor, (query_count, blocked_component, held_fold, exact_owner))
        winners = []
        for start in range(0, len(candidates), 256):
            stop = min(start + 256, len(candidates))
            part = slice(start, stop)
            out = torch.empty((stop - start, slots), dtype=torch.int64, device=self.device)
            _tile_topk[(stop - start, n_tiles)](
                self.bank, self.counts, self.components, self.folds, active, fingerprints[part], counts[part],
                blocked[part], held[part], exact[part], out, len(active), slots, minimum, WORDS=32, BLOCK=block, K=k,
                num_warps=8,
            )
            winners.append(out.topk(k, sorted=True).values)
        best = torch.cat(winners).cpu().numpy()
        query, rank = np.nonzero(best > 0)
        ids = (0x7FFF_FFFF - (best[query, rank] & 0xFFFF_FFFF)).astype(np.int32)
        owners[query, rank] = ids
        physical[query, rank] = scans[ids]
        common = np.bitwise_count(candidates[query] & self.index.fingerprint[ids]).sum(-1, dtype=np.int32)
        scores[query, rank] = common / (query_count[query] + self.index.bit_count[ids] - common)
        return owners, physical, scores
