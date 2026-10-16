#!/usr/bin/env python3
"""Prepare an unscored sibling with saved successful truth-spelling controls.

The canonical request stays immutable. All work is bounded source/token arithmetic;
this command imports no neural model and grants no model-execution authority.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
from pathlib import Path


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def binding(path, root):
    return {'path': Path(path).resolve().relative_to(root).as_posix(), 'sha256': file_sha(path)}


def verify_files(root, sources):
    for name, expected in sources.items():
        if file_sha(root / name) != expected:
            raise ValueError('changed bound input: ' + name)


def merge_bindings(*groups):
    result = {}
    for group in groups:
        for path, expected in group.items():
            if path in result and result[path] != expected:
                raise ValueError('conflicting source bindings: ' + path)
            result[path] = expected
    return result


def publish_directory(staging, out):
    # Reserve exclusively: rename could replace somebody else's concurrent empty directory.
    out.mkdir(exist_ok=False)
    markers = (staging / 'request.json', staging / 'receipt.json')
    for path in staging.rglob('*'):
        if path.is_file() and path not in markers:
            target = out / path.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, target)
    for path in markers:
        os.link(path, out / path.name)
    for path in sorted(staging.rglob('*'), key=lambda p: len(p.parts), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    staging.rmdir()


def load_contract(path):
    data = path.read_bytes()
    spec = importlib.util.spec_from_file_location('_spelling_controls_contract', path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(data, str(path), 'exec'), module.__dict__)
    return module, data


def observed_controls(query, raw_by_arm, vocab, max_len, contract):
    """Retain every distinct observed noncanonical truth prefix, without inventing strings."""
    canonical = query['sequences'][0]['sequence']['tokens']
    controls = {}
    for arm in ('U', 'A', 'F'):
        for row in raw_by_arm[arm]:
            if row['status'] != 'valid' or row['metric_key'] != query['metric_key']:
                continue
            sequence = contract.sequence_contract(row['tokens'], vocab, query['heavy'], max_len=max_len)
            if sequence['tokens'] == canonical:
                continue
            spelling = ''.join(vocab['tokens'][i] for i in sequence['tokens'][1:-1])
            if spelling != row['smiles']:
                raise ValueError('saved truth spelling differs from exact token prefix')
            key = sequence['tokens_sha256']
            control = controls.setdefault(key, {'role': 'positive_control', 'metric_key': query['metric_key'],
                'spelling': spelling, 'sequence': sequence, 'origins': {}})
            if control['spelling'] != spelling:
                raise ValueError('one token prefix cannot have two spellings')
            origin_key = (arm, row['method'])
            previous = control['origins'].get(origin_key)
            count = 1 + (previous['observed_occurrences'] if previous else 0)
            if previous is None or (-row['log_probability'], row['ordinal']) < (
                    -previous['saved_log_probability'], previous['ordinal']):
                previous = {'arm': arm, 'method': row['method'], 'ordinal': row['ordinal'],
                    'saved_log_probability': row['log_probability'], 'raw_tokens': row['tokens'],
                    'raw_tokens_sha256': contract.digest(row['tokens']), 'raw_smiles': spelling,
                    'metric_key': query['metric_key'], 'source': row['source']}
                control['origins'][origin_key] = previous
            previous['observed_occurrences'] = count
    result = []
    for i, key in enumerate(sorted(controls)):
        value = controls[key]
        value['origins'] = list(value['origins'].values())
        result.append({**value, 'sequence_id': f'positive-{i:03d}'})
    return result


def compare_audit(query, controls, audit_row, contract):
    if (query['qid'] != audit_row['qid'] or query['metric_key'] != audit_row['metric_key'] or
            query['source_qid'] != audit_row['source_qid'] or query['pool'] != audit_row['pool']):
        raise ValueError('audit identity differs from frozen request')
    canonical = query['sequences'][0]['sequence']['tokens']
    expected = {contract.digest(v['tokens']): v['spelling']
                for v in audit_row['observed_truth_positive_control_union'] if v['tokens'] != canonical}
    actual = {v['sequence']['tokens_sha256']: v['spelling'] for v in controls}
    if actual != expected or len(controls) != audit_row['additional_truth_spellings_beyond_frozen_canonical']:
        raise ValueError('observed control union differs from bound raw audit')


def prepare(args):
    import polars as pl

    root, out = args.source_root, args.out
    if out.exists() or out.is_relative_to(args.request.parent) or out.is_relative_to(args.audit.parent):
        raise ValueError('fresh external sibling directory required')
    contract, contract_bytes = load_contract(args.contract)
    producer_bytes = Path(__file__).read_bytes()
    parent_bytes, audit_bytes = args.request.read_bytes(), args.audit.read_bytes()
    parent, audit = json.loads(parent_bytes), json.loads(audit_bytes)
    contract.validate_request(parent)
    if (parent.get('schema') != 1 or audit['schema'] != 'saved-truth-spelling-audit-v1' or
            parent['request_sha256'] != audit['request_sha256'] or audit['model_calls'] != 0):
        raise ValueError('exact unscored canonical request and saved-token audit required')
    audit_sources = audit['sources']
    request_binding = {'path': args.request.relative_to(root).as_posix(),
                       'sha256': hashlib.sha256(parent_bytes).hexdigest()}
    if audit_sources.get(request_binding['path']) != request_binding['sha256']:
        raise ValueError('audit does not bind the supplied canonical request bytes')
    fresh = merge_bindings(parent['sources']['freshly_verified'], audit_sources,
                          {args.audit.relative_to(root).as_posix(): hashlib.sha256(audit_bytes).hexdigest()})
    verify_files(root, fresh)
    protected = [(root / parent['sources']['parent_protocol']['path']).parent]
    if parent['sources']['model'].get('runtime_root'):
        protected.append(root / parent['sources']['model']['runtime_root'])
    if any(out.is_relative_to(path) for path in protected):
        raise ValueError('original marginal experiment/runtime must remain immutable')
    audit_by_qid = {q['qid']: q for q in audit['queries']}
    if set(audit_by_qid) != {q['qid'] for q in parent['queries']} or len(audit_by_qid) != len(audit['queries']):
        raise ValueError('all24 matched audit identities required')
    experiment = (root / parent['sources']['parent_protocol']['path']).parent
    positives = {}
    for query in parent['queries']:
        raw = {}
        for arm in ('U', 'A', 'F'):
            path = experiment / 'shards' / f"{query['qid']:06d}" / arm / 'raw.parquet'
            raw_bytes = path.read_bytes()
            ref = {'path': path.relative_to(root).as_posix(),
                   'sha256': hashlib.sha256(raw_bytes).hexdigest()}
            if (fresh.get(ref['path']) != ref['sha256'] or
                    audit_sources.get(ref['path']) != ref['sha256']):
                raise ValueError('raw source must match both canonical request and truth-spelling audit')
            raw[arm] = pl.read_parquet(io.BytesIO(raw_bytes)).to_dicts()
            for row in raw[arm]:
                row['source'] = {'artifact': ref, 'method': row['method'], 'ordinal': row['ordinal']}
        controls = observed_controls(query, raw, parent['vocabulary'], parent['max_len'], contract)
        compare_audit(query, controls, audit_by_qid[query['qid']], contract)
        positives[query['qid']] = controls
    if sum(map(len, positives.values())) != audit['summary']['additional_observed_truth_spellings']:
        raise ValueError('complete observed positive-control count differs')
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=out.name + '.partial-', dir=out.parent))
    (staging / 'source/parent').mkdir(parents=True)

    def retain(data, name):
        target = staging / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return {'path': (out / 'source' / name).relative_to(root).as_posix(),
                'sha256': hashlib.sha256(data).hexdigest()}

    retained_parent = retain(parent_bytes, 'parent/request.json')
    retained_audit = retain(audit_bytes, 'parent/truth_spelling_audit.json')
    parent_sources = {name: retain((root / item['path']).read_bytes(), 'parent/' + name)
                      for name, item in parent['sources']['preparation'].items()}
    if any(item['sha256'] != parent['sources']['preparation'][name]['sha256'] for name, item in parent_sources.items()):
        raise ValueError('original request producer source bytes differ')
    sources = {**parent['sources'],
        'preparation': {'prepare_likelihood_spelling_controls.py': retain(producer_bytes, 'prepare_likelihood_spelling_controls.py'),
                        'likelihood_diagnostic.py': retain(contract_bytes, 'likelihood_diagnostic.py')},
        'parent_request': retained_parent, 'truth_spelling_audit': retained_audit,
        'parent_preparation': parent_sources, 'freshly_verified': fresh}
    sibling = contract.build_spelling_control_request(parent, positives, sources)
    contract.validate_request(sibling)
    verify_files(root, fresh)
    if args.contract.read_bytes() != contract_bytes or Path(__file__).read_bytes() != producer_bytes:
        raise ValueError('preparation implementation changed during request construction')
    (staging / 'request.json').write_text(json.dumps(sibling, sort_keys=True, indent=2, allow_nan=False) + '\n')
    receipt = {'status': sibling['status'], 'future_model_execution_authorized': False, 'model_calls': 0,
        'request': {'path': (out / 'request.json').relative_to(root).as_posix(),
                    'sha256': file_sha(staging / 'request.json')},
        'request_sha256': sibling['request_sha256'], 'canonical_parent_request': request_binding,
        'coverage': sibling['coverage'], 'cached_decode_score_equivalence': 'UNPROVEN',
        'scope': sibling['scope'], 'selection': 'positive controls selected from inspected generation successes; no generalization or missing-truth mass claim'}
    (staging / 'receipt.json').write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + '\n')
    publish_directory(staging, out)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'request', 'audit', 'out', 'contract'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if not sys.dont_write_bytecode:
        parser.error('invoke with python -B')
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    args.out.relative_to(args.source_root)
    print(json.dumps(prepare(args), indent=2))


if __name__ == '__main__':
    main()
