"""CPU contracts for common U-derived production context; no neural execution.

Retrieval itself remains the frozen CUDA production implementation. These helpers
assemble its inputs and freeze its outputs once, shared by U/A/F. They do not
certify decoder runtime, inference quality, or any exhaustive chemistry closure.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.denovo.alignment_selection import (
    SelectionContract,
    _unit,
    canonical_digest,
    file_digest,
    verify_sources,
)

BUDGET = {'draws': 4096, 'beam_width': 512, 'retained': [128, 512], 'temperature': 1.0}


def aggregate_conditions(contract: SelectionContract, outputs: np.ndarray) -> dict[str, np.ndarray]:
    """First-three normalized output means, including explicit unsupported keys.

    Caller applies A/F to every acquisition BEFORE calling; U passes raw f.
    Unsupported identities have no invented condition and remain in gate outputs.
    """
    outputs = _unit(outputs)
    rows = contract.gate + contract.calibration
    if len(outputs) != sum(r['eligible_acquisition_count'] for r in rows):
        raise ValueError('complete bound acquisition outputs required')
    result = {}
    for row in rows:
        ids = row['first3_calibration_npz_rows']
        if not ids:
            continue
        value = outputs[ids].mean(0)
        norm = np.linalg.norm(value)
        if norm <= 0:
            raise ValueError('undefined normalized acquisition mean')
        result[row['metric_key']] = value / norm
    return result


def retrieval_universe(keys, excluded, validation_keys):
    """Full corpus with global/empty/ALL validation identities removed; no B1 caps."""
    keys, excluded = np.asarray(keys), np.asarray(excluded)
    validation = np.asarray(validation_keys)
    if (keys.ndim != 1 or excluded.shape != keys.shape or excluded.dtype.kind != 'b'
            or keys.dtype.kind not in 'US' or validation.ndim != 1 or not len(validation)
            or validation.dtype.kind not in 'US'):
        raise ValueError('aligned corpus keys/global mask and complete validation keys required')
    # Avoid truncating supplied validation identities to a shorter corpus dtype.
    keys, validation = keys.astype(str), validation.astype(str)
    if np.any(validation == '') or len(np.unique(validation)) != len(validation):
        raise ValueError('nonempty unique validation identities required')
    return np.flatnonzero(~excluded & (keys != '') & ~np.isin(keys, validation))


def freeze_context(*, metric_key, unadapted, rows, scores, keys, tokens, embeddings,
                   heavy, permitted, relative_count):
    """Capture ordered production retrieval result and exact decoder payload.

    No CPU substitute top-k or tie policy: rows/scores are supplied by the bound
    production retriever. Atomic source/hash binding is handled by packet writer.
    """
    u = _unit(np.asarray(unadapted)[None])[0]
    rows, scores, permitted = map(np.asarray, (rows, scores, permitted))
    keys, tokens, embeddings, heavy = map(np.asarray, (keys, tokens, embeddings, heavy))
    if (type(relative_count) is not int or relative_count < 1 or rows.shape != (relative_count,)
            or rows.dtype.kind not in 'iu' or scores.shape != rows.shape or not np.isfinite(scores).all()
            or len(np.unique(rows)) != len(rows) or permitted.ndim != 1 or permitted.dtype.kind not in 'iu'
            or not np.isin(rows, permitted).all() or np.any(rows < 0)
            or len(keys) != len(tokens) or len(keys) != len(embeddings) or len(keys) != len(heavy)
            or np.any(rows >= len(keys)) or embeddings.ndim != 2 or embeddings.shape[1] != len(u)
            or tokens.ndim != 2 or tokens.dtype.kind not in 'iu' or heavy.ndim != 2
            or not isinstance(metric_key, str) or not metric_key):
        raise ValueError('full ordered permitted relative payload required')
    relative_embeddings = np.asarray(embeddings[rows], dtype=np.float32)
    norms = np.linalg.norm(relative_embeddings, axis=1, keepdims=True)
    if not np.isfinite(relative_embeddings).all() or np.any(norms <= 0):
        raise ValueError('finite nonzero bank embeddings required')
    # Production normalizes only for retrieval; preserve original bank payload.
    normalized_bank = relative_embeddings / norms
    if not np.allclose(scores, normalized_bank @ u.astype(np.float32), atol=2e-5, rtol=2e-5):
        raise ValueError('relative scores do not match U condition and selected embeddings')
    if np.any(np.diff(scores) > 0) or np.any(keys[rows].astype(str) == '') or not np.isfinite(heavy[rows]).all():
        raise ValueError('invalid relative ordering/identity/features')
    return dict(metric_key=metric_key, unadapted=u.tolist(), corpus_rows=rows.tolist(),
                scores=scores.tolist(), metric_keys=keys[rows].astype(str).tolist(),
                tokens=tokens[rows].tolist(), embeddings=embeddings[rows].tolist(),
                heavy=heavy[rows].tolist())


def validate_contexts(contexts, *, contract, payload, relative_count):
    """Reconstruct every payload from bound raw U/cache and corpus inputs.

    Global top-k correctness remains a production retriever/runtime obligation;
    this validates the declared ordered selection and its exact decoder payload.
    """
    expected_keys = [r['metric_key'] for r in contract.gate if r['eligible_acquisition_count']]
    if [r['metric_key'] for r in contexts] != expected_keys:
        raise ValueError('all supported gate contexts in fixed order required')
    u = aggregate_conditions(contract, payload['unadapted_outputs'])
    validation_keys = [r['metric_key'] for r in contract.gate + contract.calibration]
    permitted = retrieval_universe(payload['keys'], payload['excluded'], validation_keys)
    for context in contexts:
        expected = freeze_context(metric_key=context['metric_key'], unadapted=u[context['metric_key']],
                                  rows=np.asarray(context['corpus_rows']), scores=np.asarray(context['scores']),
                                  keys=payload['keys'], tokens=payload['tokens'], embeddings=payload['embeddings'],
                                  heavy=payload['heavy'], permitted=permitted, relative_count=relative_count)
        if canonical_digest(context) != canonical_digest(expected):
            raise ValueError('common context differs from bound U/cache/corpus payload')


def load_context_payload(source_root, sources, contract):
    """Load semantic roles from verified files; never accept substitute arrays."""
    import polars as pl

    if set(sources) != {'calibration', 'keys', 'corpus', 'tokens', 'embeddings', 'counts'}:
        raise ValueError('complete exact common-context source roles required')
    calibration = sources['calibration']
    if contract.document['source_files'].get(calibration['path']) != calibration['sha256']:
        raise ValueError('common U cache must match bound selection source')
    verify_sources(source_root, {b['path']: b['sha256'] for b in sources.values()})
    def path(role):
        return source_root / sources[role]['path']
    with np.load(path('calibration'), allow_pickle=False) as cache:
        unadapted = cache['spectrum'].copy()
    return {'unadapted_outputs': unadapted,
            'keys': np.load(path('keys'), mmap_mode='r', allow_pickle=False),
            'excluded': pl.read_parquet(path('corpus'), columns=['excluded'])['excluded'].to_numpy(),
            'tokens': np.load(path('tokens'), mmap_mode='r', allow_pickle=False),
            'embeddings': np.load(path('embeddings'), mmap_mode='r', allow_pickle=False),
            'heavy': np.load(path('counts'), mmap_mode='r', allow_pickle=False)[:, :-1]}


def write_common_context(path: Path, *, packet_sha256, contract, source_root, source_bindings,
                         contexts, relative_count):
    """Create immutable common context after checking source bytes and payload."""
    if path.exists():
        raise ValueError('new immutable common-context destination required')
    if len(packet_sha256) != 64 or not source_bindings:
        raise ValueError('packet and complete retrieval inputs must be hash-bound')
    payload = load_context_payload(source_root, source_bindings, contract)
    contexts = list(contexts)
    validate_contexts(contexts, contract=contract, payload=payload, relative_count=relative_count)
    document = {'version': 1, 'packet_sha256': packet_sha256,
                'selection_sha256': contract.sha256, 'sources': source_bindings,
                'relative_count': relative_count, 'arms': ['U', 'A', 'F'],
                'budget': BUDGET, 'contexts': contexts,
                'scope': 'common production-retrieval payload; CUDA certificate still required'}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(document, stream, sort_keys=True)
        stream.write('\n')
    return file_digest(path)


def load_common_context(path: Path, *, expected_sha256, packet_sha256, contract,
                        source_root, expected_sources, relative_count):
    if file_digest(path) != expected_sha256:
        raise ValueError('common context digest differs')
    document = json.loads(path.read_text())
    if (document['packet_sha256'] != packet_sha256 or document['selection_sha256'] != contract.sha256
            or document['arms'] != ['U', 'A', 'F'] or document['budget'] != BUDGET
            or document['sources'] != expected_sources or document['relative_count'] != relative_count):
        raise ValueError('context population, sources, packet, or arm contract differs')
    payload = load_context_payload(source_root, expected_sources, contract)
    validate_contexts(document['contexts'], contract=contract, payload=payload, relative_count=relative_count)
    return document


def validate_production_evidence(evidence, *, packet_sha256, context_sha256,
                                 selection_sha256, relative_count, max_len):
    """Validate receipt structure only; actual CUDA evidence must also be rehashed.

    Deliberately cannot turn booleans from a CPU test into a runtime certificate.
    The future decoder runner must supply raw-output hashes and cache/shape facts.
    """
    if (evidence.get('packet_sha256') != packet_sha256
            or evidence.get('common_context_sha256') != context_sha256
            or evidence.get('selection_sha256') != selection_sha256
            or evidence.get('budget') != BUDGET or set(evidence.get('arms', {})) != {'U', 'A', 'F'}
            or evidence.get('runtime') != 'compiled-native-bf16-cuda'):
        raise ValueError('new packet/common context production evidence required')
    for arm, cell in evidence['arms'].items():
        if (cell.get('sample_draws') != 4096 or cell.get('beam_width') != 512
                or cell.get('max_len') != max_len or cell.get('relative_count') != relative_count
                or cell.get('raw_selection_parity') is not True or cell.get('cache_dtype') != 'bfloat16'
                or set(cell.get('outputs', {})) != {'raw', 'products', 'readout'}
                or any(not isinstance(v, str) or len(v) != 64 for v in cell['outputs'].values())):
            raise ValueError(f'incomplete production shape/accounting evidence: {arm}')
    return canonical_digest(evidence)
