"""Bounded saved-proposal formula taxonomy; no models or metric rekeying."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import polars as pl
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from casmi import chem
from casmi.denovo import likelihood_diagnostic as contract
from casmi.denovo import tokens as token_module

PRODUCER_BYTES = Path(__file__).read_bytes()

def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(path, expected):
    data = Path(path).read_bytes()
    if sha(data) != expected:
        raise ValueError(f'source binding differs: {path}')
    return data


def original_binding(request, root, path, seal_digest=None):
    relative = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    expected = request['sources']['freshly_verified'].get(relative)
    if expected is None or (seal_digest is not None and expected != seal_digest):
        raise ValueError('decoded shard differs from frozen request source bindings')
    return expected


def token_progress(ids, vocab, heavy, max_len):
    """Token-budget arithmetic only; EOS permission does not certify SMILES closure."""
    end = ids.index(vocab['eos']) if vocab['eos'] in ids else len(ids)
    remaining = list(heavy)
    prefix_feasible = bool(ids) and ids[0] == vocab['bos']
    for token in ids[:end]:
        if type(token) is not int or not 0 <= token < len(vocab['tokens']):
            raise ValueError('illegal token ID in progress projection')
        remaining = [n - a for n, a in zip(remaining, vocab['atoms'][token], strict=True)]
        prefix_feasible &= all(n >= 0 for n in remaining)
    eos_allowed = bool(prefix_feasible and not any(remaining))
    return {'remaining_heavy_counts': dict(zip(token_module.HEAVY, remaining, strict=True)),
            'remaining_heavy_total': sum(remaining), 'eos_allowed_by_heavy_mask': eos_allowed,
            'at_decoder_token_limit': len(ids) == max_len,
            'saved_token_count': len(ids),
            'prefix_heavy_mask_feasible': bool(prefix_feasible and (vocab['eos'] not in ids or eos_allowed))}


def inspect_row(row, formula, vocab, heavy, max_len):
    """Inspect one saved row; fresh chemistry is limited to two inherited statuses."""
    ids = row['tokens']
    eos = vocab['eos']
    terminated = eos in ids
    legal_ids = all(type(i) is int and 0 <= i < len(vocab['tokens']) for i in ids)
    if not legal_ids or type(row['terminated']) is not bool or row['terminated'] != terminated:
        raise ValueError('saved token IDs/termination contradict raw status')
    if (row['status'] == 'incomplete') == terminated:
        raise ValueError('incomplete status contradicts first EOS')
    if row['status'] not in ('valid', 'formula_mismatch', 'invalid', 'incomplete', 'metric_unsupported'):
        raise ValueError('unknown inherited chemistry status')
    end = ids.index(eos) if terminated else len(ids)
    decoded = ''.join(vocab['tokens'][i] for i in ids[:end] if i not in (vocab['bos'], vocab['pad']))
    if terminated and decoded != row['smiles']:
        raise ValueError('saved spelling/token roundtrip differs')
    progress = token_progress(ids, vocab, heavy, max_len)
    try:
        sequence = contract.sequence_contract(ids, vocab, heavy, max_len=max_len)
        feasible, failure = True, None
    except ValueError as exc:
        sequence, feasible, failure = None, False, str(exc)
    result = {'method': row['method'], 'ordinal': row['ordinal'], 'status': row['status'],
              'smiles': row['smiles'], 'raw_tokens': ids, 'raw_tokens_sha256': contract.digest(ids),
              'terminated': terminated, 'token_roundtrip': terminated and decoded == row['smiles'],
              **progress,
              'heavy_mask_feasible': feasible if terminated else None,
              'completed_sequence_contract_valid': feasible, 'sequence_contract_failure': failure,
              'active_predictions': sequence['active_predictions'] if sequence else None}
    result['fresh_chemistry_checked'] = row['status'] in ('valid', 'formula_mismatch')
    if row['status'] not in ('valid', 'formula_mismatch'):
        return result
    if not terminated:
        raise ValueError('chemistry-classified row has no EOS')
    mol = Chem.MolFromSmiles(row['smiles'])
    if mol is None:
        raise ValueError('inherited parseable status contradicts fresh RDKit parse')
    actual_formula = rdMolDescriptors.CalcMolFormula(mol)
    expected, actual = chem.parse_formula(formula), chem.parse_formula(actual_formula)
    delta = {e: actual.get(e, 0) - expected.get(e, 0) for e in sorted(set(actual) | set(expected))}
    delta = {e: n for e, n in delta.items() if n}
    heavy_delta = {e: n for e, n in delta.items() if e != 'H'}
    matches = not delta
    if (row['status'] == 'valid') != matches:
        raise ValueError('inherited formula status contradicts fresh element counts')
    result.update(actual_rdkit_formula=actual_formula, formal_charge=Chem.GetFormalCharge(mol),
                  element_delta=delta, heavy_atom_delta=heavy_delta, hydrogen_delta=delta.get('H', 0),
                  taxonomy='full_formula_match' if matches else 'heavy_atom_mismatch' if heavy_delta else 'hydrogen_only_mismatch')
    return result


def audit(root, request_path):
    root, request_path = Path(root).resolve(), Path(request_path).resolve()
    sources = {}

    def capture(path, expected=None):
        path = Path(path).resolve()
        path.relative_to(root)
        data = path.read_bytes()
        digest = sha(data)
        if expected is not None and digest != expected:
            raise ValueError(f'source binding differs: {path}')
        if str(path) in sources and sources[str(path)] != digest:
            raise ValueError('source changed during audit')
        sources[str(path)] = digest
        return data

    request = json.loads(capture(request_path))
    contract.validate_request(request)
    parent_binding = request['sources']['parent_protocol']
    parent_path = root / parent_binding['path']
    parent = json.loads(capture(parent_path, parent_binding['sha256']))
    if request['parent_protocol_sha256'] != parent_binding['sha256']:
        raise ValueError('request parent binding differs')
    complete_binding = request['sources']['parent_complete']
    if (root / complete_binding['path']).resolve() != parent_path.parent / 'complete.json':
        raise ValueError('request parent completion path differs')
    complete = json.loads(capture(parent_path.parent / 'complete.json', complete_binding['sha256']))
    if complete['protocol_sha256'] != parent_binding['sha256']:
        raise ValueError('parent completion differs')
    rows = {r['qid']: r for r in parent['rows']}
    queries = request['queries']
    if len(rows) != 24 or len(queries) != 24 or {q['qid'] for q in queries} != set(rows):
        raise ValueError('exact frozen24 query population required')
    if parent['config']['budget']['draws'] != 128:
        raise ValueError('declared sample denominator must be128')
    if tuple(map(int, rdBase.rdkitVersion.split('.'))) != tuple(map(int, parent['environment']['packages']['rdkit'].split('.'))):
        raise ValueError('RDKit version differs from producer environment')
    for module in (chem, token_module):
        relative = Path(module.__file__).resolve().relative_to(root).as_posix()
        frozen = root / parent['config']['runtime_root'] / relative
        expected = parent['runtime_sources'][relative]
        capture(module.__file__, expected)
        capture(frozen, expected)
    capture(contract.__file__)
    capture(__file__, sha(PRODUCER_BYTES))
    vocab_binding = parent['inputs']['corpus_vocab']
    vocab = token_module.Vocab(tuple(json.loads(capture(root / vocab_binding['path'], vocab_binding['sha256']))['tokens']))
    expected_vocab = {'tokens': list(vocab.tokens), 'pad': vocab.pad, 'bos': vocab.bos, 'eos': vocab.eos,
                      'atoms': vocab.atoms().astype(int).tolist(), 'source': vocab_binding}
    if request['vocabulary'] != expected_vocab:
        raise ValueError('request vocabulary differs from source-bound token implementation')

    def original_capture(path, seal_digest=None):
        return capture(path, original_binding(request, root, path, seal_digest))
    results, groups = [], []
    for query in queries:
        owner = rows[query['qid']]
        if any(query[name] != owner[name] for name in ('metric_key', 'formula', 'pool', 'source_qid')):
            raise ValueError('request query owner/formula differs')
        if query['heavy'] != token_module.heavy_counts(query['formula']).astype(int).tolist():
            raise ValueError('request heavy counts differ')
        for arm in contract.ARMS:
            folder = parent_path.parent / 'shards' / f"{query['qid']:06d}" / arm
            marker = json.loads(original_capture(folder / 'complete.json'))
            if marker['binding_sha256'] != parent_binding['sha256']:
                raise ValueError('raw shard parent differs')
            if set(marker['outputs']) != {'raw.parquet', 'products.parquet', 'readout.json'}:
                raise ValueError('exact sealed decoded shard output names required')
            readout = json.loads(original_capture(folder / 'readout.json', marker['outputs']['readout.json']))
            if (readout['qid'], readout['arm'], readout['metric_key'], readout['status']) != (query['qid'], arm, query['metric_key'], 'ok'):
                raise ValueError('raw shard query/arm owner differs')
            raw_path = folder / 'raw.parquet'
            raw = pl.read_parquet(io.BytesIO(original_capture(raw_path, marker['outputs']['raw.parquet']))).to_dicts()
            for method in ('sample', 'beam'):
                subset = [r for r in raw if r['method'] == method]
                if sorted(r['ordinal'] for r in subset) != list(range(len(subset))):
                    raise ValueError('raw method ordinals incomplete/duplicated')
                if method == 'sample' and len(subset) != 128:
                    raise ValueError('all128 sample draws required')
                inspected = [inspect_row(r, query['formula'], request['vocabulary'], query['heavy'], request['max_len']) for r in subset]
                groups.append({'qid': query['qid'], 'arm': arm, 'method': method,
                    'denominator': len(subset), 'denominator_scope': 'sample draws' if method == 'sample' else 'archived completed beam rows, not independent draws',
                    'status_counts': dict(Counter(r['status'] for r in inspected)),
                    'taxonomy_counts': dict(Counter(r['taxonomy'] for r in inspected if 'taxonomy' in r)),
                    'completed_sequence_contract_failures': sum(r['heavy_mask_feasible'] is False for r in inspected),
                    'prefix_heavy_mask_infeasible': sum(not r['prefix_heavy_mask_feasible'] for r in inspected)})
                results.extend({'qid': query['qid'], 'arm': arm, 'pool': query['pool'], 'expected_formula': query['formula'],
                                'source_raw': str(raw_path.relative_to(root)), **r} for r in inspected)
            if any(r['method'] not in ('sample', 'beam') for r in raw):
                raise ValueError('unknown raw method')
    for path, expected in sources.items():
        checked_bytes(path, expected)
    return {'schema': 'saved-generation-formula-taxonomy-v1', 'model_calls': 0,
            'scope': 'Saved24-query U/A/F proposals only; formula validity is not truth identity coverage. Fresh chemistry ONLY for valid/formula_mismatch; invalid/metric_unsupported parse/key statuses inherited unverified. No metric rekeying. Charge suffix ignored for element-count equality exactly as producer.',
            'rdkit_version': rdBase.rdkitVersion, 'producer_source': PRODUCER_BYTES.decode(),
            'sources': sources, 'groups': groups, 'rows': results,
            'totals': {'status_counts': dict(Counter(r['status'] for r in results)),
                       'taxonomy_counts': dict(Counter(r['taxonomy'] for r in results if 'taxonomy' in r))}}


def publish(out, result):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result, sort_keys=True, allow_nan=False).encode() + b'\n'
    # Publish complete bytes exclusively; interrupted temporary files are not receipts.
    descriptor, temporary = tempfile.mkstemp(prefix='.' + out.name, dir=out.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, out)
    finally:
        os.unlink(temporary)


def project_progress(audit_path, request_path):
    """Derive unfinished-prefix details from a completed audit; no chemistry calls."""
    audit_path, request_path = Path(audit_path).resolve(), Path(request_path).resolve()
    dependencies = {str(Path(module.__file__).resolve()): sha(Path(module.__file__).read_bytes())
                    for module in (contract, token_module)}
    saved_bytes, request_bytes = audit_path.read_bytes(), request_path.read_bytes()
    saved, request = json.loads(saved_bytes), json.loads(request_bytes)
    if saved['schema'] != 'saved-generation-formula-taxonomy-v1':
        raise ValueError('completed v1 formula taxonomy required')
    contract.validate_request(request)
    if saved['sources'].get(str(request_path)) != sha(request_bytes):
        raise ValueError('projection request differs from v1 source binding')
    if sha(saved['producer_source'].encode()) not in saved['sources'].values():
        raise ValueError('v1 embedded producer differs from historical source hash')
    queries = {q['qid']: q for q in request['queries']}
    rows = []
    for row in saved['rows']:
        if row['status'] != 'incomplete':
            continue
        query = queries[row['qid']]
        if (row['expected_formula'], row['pool']) != (query['formula'], query['pool']):
            raise ValueError('projection query owner differs')
        if contract.digest(row['raw_tokens']) != row['raw_tokens_sha256'] or row['terminated']:
            raise ValueError('v1 unfinished token provenance differs')
        if request['vocabulary']['eos'] in row['raw_tokens']:
            raise ValueError('unfinished prefix includes EOS')
        rows.append({key: row[key] for key in ('qid', 'arm', 'method', 'ordinal', 'source_raw', 'raw_tokens_sha256')} |
                    token_progress(row['raw_tokens'], request['vocabulary'], query['heavy'], request['max_len']))
    checked_bytes(audit_path, sha(saved_bytes))
    checked_bytes(request_path, sha(request_bytes))
    checked_bytes(__file__, sha(PRODUCER_BYTES))
    for path, expected in dependencies.items():
        checked_bytes(path, expected)
    return {'schema': 'saved-generation-unfinished-progress-v2', 'model_calls': 0, 'fresh_chemistry_calls': 0,
            'scope': 'Unfinished prefixes only, derived from bound v1 rows. Token-limit equality is descriptive, not proof that a longer decoder would complete. Heavy-mask EOS permission does not establish syntax closure or why EOS was not selected.',
            'sources': {str(audit_path): sha(saved_bytes), str(request_path): sha(request_bytes),
                        str(Path(__file__).resolve()): sha(PRODUCER_BYTES), **dependencies},
            'producer_source': PRODUCER_BYTES.decode(), 'rows': rows,
            'totals': {'incomplete_rows': len(rows), 'at_decoder_token_limit': sum(r['at_decoder_token_limit'] for r in rows),
                       'remaining_heavy_positive': sum(r['remaining_heavy_total'] > 0 for r in rows),
                       'eos_allowed_by_heavy_mask': sum(r['eos_allowed_by_heavy_mask'] for r in rows)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--from-audit', type=Path, help='project unfinished token progress from completed v1; no chemistry')
    args = parser.parse_args()
    result = project_progress(args.from_audit, args.request) if args.from_audit else audit(args.root, args.request)
    publish(args.out, result)


if __name__ == '__main__':
    main()
