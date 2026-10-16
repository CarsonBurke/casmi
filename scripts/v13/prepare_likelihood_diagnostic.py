#!/usr/bin/env python3
"""Prepare a source-bound likelihood request from completed24C3 outputs; no models.

This command performs only bounded CPU metadata/token/chemistry work. It neither
submits jobs nor scores sequences. The packet explicitly requires future model
execution and does not authorize that execution.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

PREPARER_BYTES = Path(__file__).read_bytes()


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path, root):
    return {'path': path.resolve().relative_to(root.resolve()).as_posix(), 'sha256': file_digest(path)}


def verify(root, binding):
    if bind(root / binding['path'], root) != binding:
        raise ValueError('changed source artifact: ' + binding['path'])


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile('w', prefix=path.name + '.partial-', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def load_contract(path):
    spec = importlib.util.spec_from_file_location('_likelihood_diagnostic_contract', path)
    module = importlib.util.module_from_spec(spec)
    source = path.read_bytes()
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module, source


class SourceReader:
    """Bind the exact bytes consumed, never silently replace an earlier binding."""
    def __init__(self, root):
        self.root = root
        self.hashes = {}

    def record(self, path, sha, expected=None):
        name = path.resolve().relative_to(self.root).as_posix()
        if name in self.hashes and self.hashes[name] != sha:
            raise ValueError('changed previously consumed source: ' + name)
        if expected is not None and sha != expected:
            raise ValueError('recorded source hash differs: ' + name)
        self.hashes[name] = sha
        return {'path': name, 'sha256': sha}

    def consumed(self, path, expected=None):
        data = path.read_bytes()
        self.record(path, hashlib.sha256(data).hexdigest(), expected)
        return data

    def document(self, path, expected=None):
        return json.loads(self.consumed(path, expected))

    def checked(self, path, expected=None):
        return self.record(path, file_digest(path), expected)


def validate_destination(out, protected):
    if out.exists() or out.is_relative_to(protected):
        raise ValueError('fresh request destination outside the completed experiment/runtime required')


def validate_condition_seal(outputs, folder, root):
    if set(outputs) != {'acquisitions.npz', 'conditions.npz', 'contexts.json'}:
        raise ValueError('exact sealed acquisition/condition/context outputs required')
    for name, item in outputs.items():
        if item['path'] != (folder / name).relative_to(root).as_posix():
            raise ValueError('condition seal points outside this completed experiment')


def prepare(args):
    import numpy as np
    import polars as pl

    contract, contract_bytes = load_contract(args.contract)
    root, experiment = args.source_root, args.experiment
    validate_destination(args.out, experiment)
    reader = SourceReader(root)
    fresh = reader.hashes
    consumed, document, checked = reader.consumed, reader.document, reader.checked
    parent = document(experiment / 'protocol.json')
    parent_sha = fresh[(experiment / 'protocol.json').resolve().relative_to(root).as_posix()]
    complete = document(experiment / 'complete.json')
    if complete['protocol_sha256'] != parent_sha or len(parent['rows']) != 24:
        raise ValueError('completed full24 benchmark required')
    runtime = root / parent['config']['runtime_root']
    validate_destination(args.out, runtime)
    for name, expected in parent['runtime_sources'].items():
        checked(runtime / name, expected)
    sys.path.insert(0, str(runtime / 'src'))
    from casmi.chem import metric_key
    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.tokens import Vocab, canonical_smiles, heavy_counts

    verify_loaded_modules(runtime, parent['runtime_sources'])
    vocab_source = parent['inputs']['corpus_vocab']
    checked(root / vocab_source['path'], vocab_source['sha256'])
    vocab = Vocab(tuple(document(root / vocab_source['path'], vocab_source['sha256'])['tokens']))
    vocab_contract = {'tokens': list(vocab.tokens), 'pad': vocab.pad, 'bos': vocab.bos, 'eos': vocab.eos,
                      'atoms': vocab.atoms().astype(int).tolist(), 'source': vocab_source}
    budget = parent['config']['budget']
    if budget != {'draws': 128, 'sample_batch': 128, 'beam_width': 32, 'retained': 128,
                  'max_len': 162, 'relative_count': 4, 'temperature': 1.0}:
        raise ValueError('completed source decoding budget differs')
    condition_receipt = document(experiment / 'conditions/receipt.json')
    if condition_receipt['protocol_sha256'] != parent_sha:
        raise ValueError('condition source belongs to another benchmark')
    validate_condition_seal(condition_receipt['outputs'], experiment / 'conditions', root)
    for item in condition_receipt['outputs'].values():
        checked(root / item['path'], item['sha256'])
    with np.load(io.BytesIO(consumed(experiment / 'conditions/conditions.npz',
                                     condition_receipt['outputs']['conditions.npz']['sha256'])), allow_pickle=False) as data:
        conditions = dict(data)
    contexts = {int(c['qid']): c for c in document(experiment / 'conditions/contexts.json',
                    condition_receipt['outputs']['contexts.json']['sha256'])}
    index = {int(q): i for i, q in enumerate(conditions['qid'])}
    queries = []
    for row in parent['rows']:
        qid = row['qid']
        if not row['supported'] or qid not in index or qid not in contexts:
            raise ValueError('all24 actual target/context records required; unsupported needs explicit revised request')
        heavy = heavy_counts(row['formula']).astype(int).tolist()
        target_spelling = canonical_smiles(row['smiles'])
        encoded = vocab.encode(target_spelling) if target_spelling is not None else None
        if encoded is None or metric_key(target_spelling) != row['metric_key']:
            raise ValueError('canonical target vocabulary/metric identity differs')
        target = {'role': 'target', 'sequence_id': 'target', 'spelling': target_spelling,
                  'metric_key': row['metric_key'], 'origins': [],
                  'sequence': contract.sequence_contract(encoded.astype(int).tolist(), vocab_contract,
                                                         heavy, max_len=budget['max_len'])}
        raw_by_arm, old_reach = {}, {}
        observed_target_spelling = {a: False for a in contract.ARMS}
        for arm in contract.ARMS:
            folder = experiment / 'shards' / f'{qid:06d}' / arm
            marker = document(folder / 'complete.json')
            if marker['binding_sha256'] != parent_sha:
                raise ValueError('saved decoded shard belongs to another benchmark')
            if set(marker['outputs']) != {'raw.parquet', 'products.parquet', 'readout.json'}:
                raise ValueError('exact sealed raw/product/readout outputs required')
            for name, expected in marker['outputs'].items():
                checked(folder / name, expected)
            readout = document(folder / 'readout.json', marker['outputs']['readout.json'])
            if (readout['qid'] != qid or readout['arm'] != arm or readout['metric_key'] != row['metric_key'] or
                    readout['status'] != 'ok' or type(readout['truth_reach128']) is not bool):
                raise ValueError('complete matched decoded identity/arm readout required')
            old_reach[arm] = readout['truth_reach128']
            raw_path = folder / 'raw.parquet'
            raw_bytes = consumed(raw_path, marker['outputs']['raw.parquet'])
            raw_source = {'path': raw_path.relative_to(root).as_posix(), 'sha256': hashlib.sha256(raw_bytes).hexdigest()}
            raw_by_arm[arm] = pl.read_parquet(io.BytesIO(raw_bytes)).to_dicts()
            for candidate in raw_by_arm[arm]:
                candidate['source'] = {'artifact': raw_source, 'method': candidate['method'], 'ordinal': candidate['ordinal']}
                if candidate['terminated'] and candidate['status'] == 'valid':
                    prefix = candidate['tokens'][:candidate['tokens'].index(vocab.eos) + 1]
                    if prefix == target['sequence']['tokens']:
                        observed_target_spelling[arm] = True
        rivals = contract.choose_rivals(raw_by_arm, row['metric_key'], vocab_contract, heavy,
                                        max_len=budget['max_len'], per_method=2)
        for rival in rivals:
            if metric_key(rival['spelling']) != rival['metric_key']:
                raise ValueError('saved rival metric identity differs under frozen tokenizer/metric')
            if vocab.decode(rival['sequence']['tokens']) != rival['spelling']:
                raise ValueError('saved raw rival spelling differs from exact token sequence')
        condition_refs = {}
        for arm in contract.ARMS:
            values = conditions[arm][index[qid]]
            if values.shape != (512,) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError('actual source-bound condition vectors required')
            ref = {'artifact': condition_receipt['outputs']['conditions.npz'], 'array': arm,
                'row': index[qid], 'dtype': '<f4', 'shape': [512], 'values': values.tolist(),
                'value_bytes_sha256': hashlib.sha256(struct.pack('<512f', *values.tolist())).hexdigest()}
            condition_refs[arm] = {**ref, 'sha256': contract.digest(ref)}
        common = contexts[qid]
        if common['metric_key'] != row['metric_key']:
            raise ValueError('common relatives belong to another metric identity')
        empty = {'relative_tokens': None, 'relative_embeddings': None, 'relative_scores': None, 'relative_heavy': None,
                 'policy': 'omit all relative arguments; Generator.encode takes the no-relative path, not zeroed present slots'}
        queries.append({'qid': qid, 'metric_key': row['metric_key'], 'pool': row['pool'], 'formula': row['formula'],
            'heavy': heavy, 'source_qid': row['source_qid'], 'all_listed_acquisitions': row['all_listed_acquisitions'],
            'conditioning_acquisitions': row['conditioning_acquisitions'],
            'omitted_eligible_acquisitions': row['omitted_eligible_acquisitions'],
            'edit_truth_present': row['edit_truth_present'], 'original_reach128': old_reach,
            'previously_unreached': not row['edit_truth_present'] and not any(old_reach.values()),
            'canonical_target_spelling_observed': observed_target_spelling,
            'spelling_warning': 'canonical spelling absence is not metric identity absence; other truth-equivalent strings are excluded from rivals',
            'sequences': [target, *rivals], 'conditions': condition_refs,
            'contexts': {'common': {'artifact': condition_receipt['outputs']['contexts.json'], 'qid': qid,
                                    'payload': common, 'sha256': contract.digest(common)},
                         'empty': {'payload': empty, 'sha256': contract.digest(empty)}}})
    if Path(__file__).read_bytes() != PREPARER_BYTES or args.contract.read_bytes() != contract_bytes:
        raise ValueError('loaded CPU producer/contract source changed during preparation')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'source').mkdir(exist_ok=True)
    preparation_sources = {}
    for source_bytes, name in ((PREPARER_BYTES, 'prepare_likelihood_diagnostic.py'), (contract_bytes, 'likelihood_diagnostic.py')):
        target = args.out / 'source' / name
        with target.open('xb') as stream:
            stream.write(source_bytes)
        preparation_sources[name] = bind(target, root)
    sources = {'parent_protocol': {'path': (experiment / 'protocol.json').relative_to(root).as_posix(), 'sha256': parent_sha},
        'parent_complete': {'path': (experiment / 'complete.json').relative_to(root).as_posix(),
                            'sha256': fresh[(experiment / 'complete.json').relative_to(root).as_posix()]},
        'model': {'checkpoint': parent['inputs']['generator_checkpoint'],
                  'runtime_root': parent['config']['runtime_root'], 'runtime_sources': parent['runtime_sources'],
                  'runtime_sources_sha256': contract.digest(parent['runtime_sources']),
                  'environment': parent['environment']},
        'preparation': preparation_sources, 'freshly_verified': fresh,
        'declared_transitive_sources': parent['inputs'],
        'large_input_scope': 'parent transitive bindings retained; large inference banks/checkpoints are not freshly rehashed by this bounded CPU request preparation; future scoring must verify them'}
    request = contract.build_request(queries, sources, vocab_contract, max_len=budget['max_len'],
                                    parent_protocol_sha256=parent_sha, environment=parent['environment'])
    # Detect changes during bounded preparation before immutable publication.
    for name, expected in fresh.items():
        if file_digest(root / name) != expected:
            raise ValueError('source changed during CPU preparation')
    for item in preparation_sources.values():
        verify(root, item)
    verify_loaded_modules(runtime, parent['runtime_sources'])
    atomic_json(args.out / 'request.json', request)
    receipt = {'status': request['status'], 'future_model_execution_authorized': False,
        'request': bind(args.out / 'request.json', root), 'request_sha256': request['request_sha256'],
        'coverage': request['coverage'], 'model_calls': 0, 'scope': request['scope'],
        'cached_decode_score_equivalence': 'UNPROVEN'}
    atomic_json(args.out / 'receipt.json', receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--contract', type=Path)
    args = p.parse_args()
    if not sys.dont_write_bytecode:
        p.error('invoke with python -B to preserve frozen sources')
    args.source_root, args.experiment, args.out = args.source_root.resolve(), args.experiment.resolve(), args.out.resolve()
    args.out.relative_to(args.source_root)
    args.contract = (args.contract or args.source_root / 'src/casmi/denovo/likelihood_diagnostic.py').resolve()
    print(json.dumps(prepare(args), indent=2))


if __name__ == '__main__':
    main()
