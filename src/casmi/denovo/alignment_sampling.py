"""Model-free replacement sampling for the prospective twelve-epoch A/F recipe."""
from __future__ import annotations

import copy
import math

import numpy as np

from casmi.denovo.alignment_selection import canonical_digest


class IdentitySampler:
    """P(stratum)=.5, uniform identity, then uniform eligible acquisition.

    Stratum membership is the OR of exact source-library labels over all eligible
    acquisitions of a metric identity. Draw means have no importance weights.
    Repeats, including repeats within a batch, are intentional and counted.
    """

    def __init__(self, owner, keys, development, libraries):
        owner, keys, development, libraries = map(np.asarray, (owner, keys, development, libraries))
        if (owner.ndim != 1 or owner.dtype.kind not in 'iu' or not len(owner) or
                keys.ndim != 1 or development.shape != keys.shape or development.dtype.kind != 'b' or
                libraries.shape != owner.shape or owner.max() >= len(keys) or np.any(owner < 0) or
                any(not isinstance(k, str) or not k for k in keys.tolist()) or
                any(not isinstance(k, str) or not k for k in libraries.tolist())):
            raise ValueError('aligned eligible ownership, metric keys, split and source libraries required')
        unique, inverse = np.unique(keys, return_inverse=True)
        flags = np.zeros(len(unique), dtype=bool)
        all_dev = np.ones(len(unique), dtype=bool)
        np.logical_or.at(flags, inverse, development)
        np.logical_and.at(all_dev, inverse, development)
        if np.any(flags != all_dev):
            raise ValueError('metric identity crosses training/development')
        groups = inverse[owner]
        order = np.argsort(groups, kind='stable')
        ids, starts, counts = np.unique(groups[order], return_index=True, return_counts=True)
        keep = ~flags[ids]
        ids, starts, counts = ids[keep], starts[keep], counts[keep]
        if not len(ids):
            raise ValueError('eligible training identities required')
        self.keys = unique[ids]
        self.rows = [order[start:start + count] for start, count in zip(starts, counts, strict=True)]
        self.flat = np.concatenate(self.rows)
        self.acquisition_identity = np.full(len(owner), -1, dtype=np.int64)
        for i, rows in enumerate(self.rows):
            self.acquisition_identity[rows] = i
        self.counts = counts
        self.starts = np.r_[0, np.cumsum(counts)[:-1]]
        self.e180 = np.asarray([np.any(libraries[rows] == 'enveda-180') for rows in self.rows])
        self.strata = [np.flatnonzero(~self.e180), np.flatnonzero(self.e180)]
        if any(not len(g) for g in self.strata):
            raise ValueError('both e180-containing and other training strata required')
        self.binding = canonical_digest({'keys': self.keys.tolist(), 'rows': [r.tolist() for r in self.rows],
                                         'e180': self.e180.tolist(), 'rng': 'PCG64(0)',
                                         'algorithm': 'bernoulli-stratum-uniform-identity-uniform-acquisition-v1'})
        self.rng = np.random.Generator(np.random.PCG64(0))
        self.identity_exposures = np.zeros(len(self.keys), dtype=np.int64)
        self.acquisition_exposures = np.zeros(len(owner), dtype=np.int64)
        self.draws = 0

    def sample(self, batch):
        if type(batch) is not int or batch < 1:
            raise ValueError('positive integer batch required')
        stratum = self.rng.integers(0, 2, size=batch)
        # Independent uniforms preserve one documented RNG consumption order.
        identity_uniform = self.rng.random(batch)
        acquisition_uniform = self.rng.random(batch)
        identity = np.empty(batch, dtype=np.int64)
        for label, group in enumerate(self.strata):
            mask = stratum == label
            identity[mask] = group[(identity_uniform[mask] * len(group)).astype(np.int64)]
        rows = self.flat[self.starts[identity] + (acquisition_uniform * self.counts[identity]).astype(np.int64)]
        self.identity_exposures += np.bincount(identity, minlength=len(self.keys))
        self.acquisition_exposures += np.bincount(rows, minlength=len(self.acquisition_exposures))
        self.draws += batch
        return rows

    def budget(self, batch):
        if type(batch) is not int or batch < 1:
            raise ValueError('positive integer batch required')
        steps = math.ceil(len(self.keys) / batch)
        return {'epochs': 12, 'steps_per_epoch': steps, 'total_steps': 12 * steps,
                'draws_per_epoch': batch * steps, 'total_draws': 12 * batch * steps,
                'retained_training_identities': len(self.keys),
                'stratum_identity_counts': {'other': len(self.strata[0]), 'e180-containing': len(self.strata[1])}}

    def state_dict(self):
        return {'binding': self.binding, 'rng': copy.deepcopy(self.rng.bit_generator.state),
                'identity_exposures': self.identity_exposures.copy(),
                'acquisition_exposures': self.acquisition_exposures.copy(), 'draws': self.draws}

    def load_state_dict(self, state):
        a, b = np.asarray(state['identity_exposures']), np.asarray(state['acquisition_exposures'])
        if (state['binding'] != self.binding or type(state['draws']) is not int or state['draws'] < 0 or
                a.shape != self.identity_exposures.shape or b.shape != self.acquisition_exposures.shape or
                a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu' or np.any(a < 0) or np.any(b < 0) or
                a.sum() != state['draws'] or b.sum() != state['draws']):
            raise ValueError('sampler replay binding/exposures differ')
        implied = np.zeros(len(self.keys), dtype=np.int64)
        training = self.acquisition_identity >= 0
        np.add.at(implied, self.acquisition_identity[training], b[training])
        if np.any(b[~training]) or not np.array_equal(implied, a):
            raise ValueError('sampler replay identity/acquisition exposures disagree')
        rng = np.random.Generator(np.random.PCG64())
        rng.bit_generator.state = copy.deepcopy(state['rng'])
        self.rng, self.identity_exposures, self.acquisition_exposures = rng, a.copy(), b.copy()
        self.draws = state['draws']
