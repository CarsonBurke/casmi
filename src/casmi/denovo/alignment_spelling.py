"""Observed-spelling similarity operators; no exhaustive tautomer claim or model use."""
from __future__ import annotations

import numpy as np


class CandidateIndex:
    """Preindex candidate identities/popcounts once; O(spellings) workspace."""

    def __init__(self, keys, fingerprints):
        keys, c = np.asarray(keys), np.asarray(fingerprints)
        if (keys.ndim != 1 or not len(keys) or c.ndim != 2 or len(c) != len(keys) or
                c.dtype != np.uint64 or any(not isinstance(k, str) or not k for k in keys.tolist()) or
                np.any(~np.any(c, axis=1))):
            raise ValueError('nonempty identified nonzero uint64 fingerprints required')
        self.keys, self.fp = keys, c
        self.identities = np.unique(keys)
        self.order = np.argsort(keys, kind='stable')
        ordered = keys[self.order]
        self.starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        self.counts = np.bitwise_count(c).sum(1, dtype=np.int32)

    def maximum(self, reference_fps, *, block=8192):
        """Both spelling maxima; tie by reference row then original candidate row."""
        r = np.asarray(reference_fps)
        if (r.ndim != 2 or not len(r) or r.shape[1] != self.fp.shape[1] or
                r.dtype != np.uint64 or np.any(~np.any(r, axis=1)) or
                not isinstance(block, int) or block < 1):
            raise ValueError('nonempty nonzero uint64 references and positive block required')
        best = np.full(len(self.keys), -1., dtype=np.float64)
        ref_witness = np.full(len(self.keys), -1, dtype=np.int64)
        for ri, ref in enumerate(r):
            rc = int(np.bitwise_count(ref).sum())
            for start in range(0, len(self.fp), block):
                end = min(start + block, len(self.fp))
                inter = np.bitwise_count(self.fp[start:end] & ref).sum(1, dtype=np.int32)
                similarity = inter / (self.counts[start:end] + rc - inter)
                improved = similarity > best[start:end]
                best[start:end][improved] = similarity[improved]
                ref_witness[start:end][improved] = ri
        maximum = np.maximum.reduceat(best[self.order], self.starts)
        group = np.repeat(np.arange(len(self.starts)), np.diff(np.r_[self.starts, len(best)]))
        winners = best[self.order] == maximum[group]
        rw = np.minimum.reduceat(np.where(winners, ref_witness[self.order], len(r)), self.starts)
        winners &= ref_witness[self.order] == rw[group]
        cw = np.minimum.reduceat(np.where(winners, self.order, len(best)), self.starts)
        return self.identities, maximum, cw, rw


def identity_maximum(candidate_keys, candidate_fps, reference_fps, *, block=8192):
    """Convenience API; reuse CandidateIndex across a production reference stream."""
    return CandidateIndex(candidate_keys, candidate_fps).maximum(reference_fps, block=block)


def exclusion_union(candidate_keys, candidate_fps, references, caps, *, block=8192):
    """Stream per-reference masks/witnesses; caller must consume before advancing.

    No cross-reference dense matrix or result dictionary is retained. Caps are
    already frozen; equality excludes. Identity indexing/popcounts happen once.
    """
    if set(references) != set(caps) or not references:
        raise ValueError('one frozen cap per reference required')
    index = CandidateIndex(candidate_keys, candidate_fps)
    for qid, fps in references.items():
        cap = caps[qid]
        if not np.isfinite(cap) or not 0 <= cap <= 1:
            raise ValueError('finite similarity cap required')
        keys, maximum, candidate, reference = index.maximum(fps, block=block)
        yield qid, dict(keys=keys, maximum=maximum, excluded=maximum >= cap,
                        candidate_witness=candidate, reference_witness=reference)


def verified_raw_occurrences(meta, raw, measured, relevant):
    """All permitted metadata-linked raw spellings of declared relevant identities.

    raw.spec_id is ORIGINAL file row index; it must be assigned before filtering.
    This deliberately covers all metadata rows, not only adapter-eligible spectra.
    """
    import polars as pl

    maps = measured.select('mol_id', 'train_ik14s').explode('train_ik14s', empty_as_null=True).rename({'train_ik14s': 'inchikey14'})
    joined = meta.join(raw, on='spec_id', how='left', validate='m:1').join(
        maps.with_columns(mapped=pl.lit(True)), on=['mol_id', 'inchikey14'], how='left', validate='m:1')
    if (len(joined) != len(meta) or not joined['mapped'].fill_null(False).all() or
            not (joined['lib'] == joined['ingest_lib']).fill_null(False).all()):
        raise ValueError('raw competition acquisition/library/structure lineage differs')
    if joined['lib'].str.to_lowercase().str.contains('nist|npatlas|npass|hmdb').any():
        raise ValueError('prohibited library in declared measured metadata')
    result = joined.join(measured.select('mol_id', pl.col('key').alias('metric_key')), on='mol_id', validate='m:1').filter(
        pl.col('metric_key').is_in(relevant)).select('metric_key', pl.col('normalized_smiles').alias('smiles'),
                                                  pl.col('spec_id').cast(pl.UInt64).alias('source_row'))
    if result['smiles'].null_count():
        raise ValueError('missing raw observed spelling')
    return result
