"""Audit negative rows against sealed original-row witness publications.

Witness recovery remains scripts/experiments/recover_allowed_source_witnesses.py.
This module adds owner, exclusion and multiplicity admission; it grants no
training readiness beyond those particular checks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import MappingProxyType

FLAGS = ('in_pubchem', 'in_coconut', 'in_lotus')
_LOAD_TOKEN = object()


class VerifiedWitnesses:
    """Sealed recovery rows with original source-column verification."""

    __slots__ = ('rows', 'manifest_sha256')

    def __init__(self, rows, manifest_sha256, *, _token=None):
        if _token is not _LOAD_TOKEN:
            raise ValueError('use sealed source verification, not caller-asserted witness rows')
        object.__setattr__(self, 'rows', MappingProxyType({k: MappingProxyType(dict(v)) for k, v in rows.items()}))
        object.__setattr__(self, 'manifest_sha256', manifest_sha256)

    def __setattr__(self, name, value):
        raise TypeError('verified source witnesses are immutable')


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _footer(path):
    with path.open('rb') as stream:
        stream.seek(-8, 2)
        end = stream.read(8)
        n = int.from_bytes(end[:4], 'little')
        if end[4:] != b'PAR1' or n > 4 * 1024**2:
            raise ValueError('bounded Parquet source footer required')
        stream.seek(-8-n, 2)
        return stream.read(n+8)


def load_witness_packet(packet: Path, manifest_sha256: str, source: Path, *, max_source_bytes=16 * 1024**2):
    """Verify the canonical recovery seal and consumed source chunks, boundedly."""
    if _sha(packet / 'manifest.json') != manifest_sha256:
        raise ValueError('witness manifest differs from expected seal')
    manifest = json.loads((packet / 'manifest.json').read_bytes())
    if (manifest['schema'] != 'bounded-allowed-row-witness-v1'
            or Path(manifest['source']).resolve() != source.resolve()):
        raise ValueError('canonical source witness publication required')
    before = _stamp(source)
    if (hashlib.sha256(_footer(source)).hexdigest() != manifest['source_footer_sha256']
            or before != manifest['source_stamp']):
        raise ValueError('original source footer or identity changed')
    for name, expected in manifest['outputs'].items():
        path = (packet / name).resolve()
        if not path.is_relative_to(packet.resolve()) or _sha(path) != expected:
            raise ValueError('changed witness publication output')
    chunks = [c for group in manifest['plan']['selected'] for c in group['chunks']]
    if sum(c['length'] for c in chunks) > max_source_bytes:
        raise ValueError('bounded witness source-read limit exceeded')
    with source.open('rb') as stream:
        for chunk in chunks:
            if chunk['offset'] < 4 or chunk['length'] <= 0:
                raise ValueError('invalid source chunk range')
            stream.seek(chunk['offset'])
            digest, remaining = hashlib.sha256(), chunk['length']
            while remaining:
                data = stream.read(min(1024**2, remaining))
                if not data:
                    raise ValueError('short source chunk')
                digest.update(data)
                remaining -= len(data)
            if digest.hexdigest() != chunk['sha256']:
                raise ValueError('original witness source column changed')
    if _stamp(source) != before:
        raise ValueError('original witness source changed during verification')
    witnesses = {}
    for row in json.loads((packet / 'witness_rows.json').read_bytes()):
        key = row['selected_row_id'], row['physical_row_id']
        if key in witnesses and witnesses[key] != row:
            raise ValueError('ambiguous original row witness')
        witnesses[key] = row
    return VerifiedWitnesses(witnesses, manifest_sha256, _token=_LOAD_TOKEN)


def audit(rows, witnesses, *, owner_graphs, forbidden_metric_keys):
    """Reproduce keys/formulas on exact original spellings; never trust labels.

``witnesses`` must come from load_witness_packet, under the caller's pinned
recovery manifest. Owner graphs and forbidden metric keys must be source-bound
by the caller's split protocol. No parent metadata substitutes for row flags.
"""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi.chem import metric_key

    if not isinstance(witnesses, VerifiedWitnesses):
        raise ValueError('load and verify the sealed witness publication first')
    seen, owners, refs = set(), set(), set()
    owner_keys = {i: metric_key(smiles) for i, smiles in owner_graphs.items()}
    for row in rows:
        if set(row) != {'owner_id', 'spelling', 'metric_key', 'formula', 'selected_row_id', 'physical_row_id'}:
            raise ValueError('exact negative fields required; no weights or selected controls')
        owner = row['owner_id']
        ref = row['selected_row_id'], row['physical_row_id']
        witness = witnesses.rows.get(ref)
        if witness is None or owner not in owner_graphs:
            raise ValueError('original source row and owner witness required')
        if not owner_keys[owner] or owner_keys[owner] in forbidden_metric_keys:
            raise ValueError('excluded evaluation owner identity')
        if (witness['smiles'] != row['spelling'] or witness['query_id'] != f'train:{owner}'
                or any(witness.get(f) is not None and type(witness[f]) is not bool for f in FLAGS)
                or not any(witness.get(f) is True for f in FLAGS)):
            raise ValueError('exact original spelling and actual Boolean source-row flags required')
        key = metric_key(row['spelling'])
        mol, owner_mol = Chem.MolFromSmiles(row['spelling']), Chem.MolFromSmiles(owner_graphs[owner])
        if (not key or key != row['metric_key'] or mol is None or owner_mol is None
                or CalcMolFormula(mol) != row['formula'] or CalcMolFormula(owner_mol) != row['formula']):
            raise ValueError('reproduced negative metric key and same-formula owner required')
        if key == owner_keys[owner] or key in forbidden_metric_keys:
            raise ValueError('equivalent owner truth or excluded evaluation identity')
        if (owner, key) in seen:
            raise ValueError('duplicate negative identity weight for owner')
        seen.add((owner, key))
        owners.add(owner)
        refs.add(ref)
    return {'rows': len(seen), 'owners': len(owners), 'source_refs': len(refs),
            'source_and_exclusion_checks_passed': True, 'trainable': False,
            'scope': 'source/exclusion fixture only; no hardness, neural-state, gradient or training admission'}
