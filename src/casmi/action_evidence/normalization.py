"""Audited exact-spelling metric reuse and resumable CPU candidate normalization.

The corpus audit proves keys of its exact input strings. It does not prove that a
different canonical spelling has the same metric key. Canonical spellings absent
from that audit are therefore keyed once, independently of their source alias.
"""
from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import sqlite3
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.action_evidence.chemistry import canonical_molecule
from casmi.chem import metric_key

AUDIT = 'data/tmp/inverse_architecture/corrected_corpus_metric_keys.parquet'
PROTOCOL = 'data/tmp/inverse_architecture/protocol.json'
STRUCTURES = 'data/corpus/structures.parquet'
# The historical whole-file digest is still checked against the frozen protocol.
AUDIT_CHEM_SHA256 = '993ca41c4332793f729bf1d0ac07206a3c6caab0cc40a05dbffccceea239287d'
# The audited metric AST at e6b7bea, including its RDKit bindings.
METRIC_SHA256 = 'f2bc5a952d9196e3296a104e84ad2c3a90834ccf9ef7c99108082eccca1d1efb'
AUDITED_RDKIT = '2026.03.3'
AUDIT_PINS = {
    AUDIT: '9e194dab95839da17b5dd011f35d22fc2cf996489b19d719cf7b31c77e0a5ca5',
    PROTOCOL: 'b40d9a763deb26f1cf9cc424d63298c32ab7e2fcdbaf03ee536775c8cc4fd546',
    STRUCTURES: '487733202f37cf89ad7abd87a7c412099667f231774ea04e5d59abd653775aab',
}
CHUNK = 512


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def _metric_digest(source: bytes) -> str:
    """Bind the metric and module-level code touching its external dependencies."""
    names = {'Chem', '_TAUTOMER', 'metric_key'}
    imports = names | {'rdMolStandardize'}
    nodes = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == 'metric_key':
                nodes.append(node)
            continue
        if any((isinstance(part, ast.Name) and part.id in names)
               or (isinstance(part, ast.Name) and part.id == 'rdMolStandardize' and not isinstance(part.ctx, ast.Load))
               or (isinstance(part, ast.Attribute) and part.attr == 'TautomerEnumerator')
               or (isinstance(part, ast.alias) and (part.asname or part.name) in imports)
               for part in ast.walk(node)):
            nodes.append(node)
    return hashlib.sha256(ast.dump(ast.Module(body=nodes, type_ignores=[])).encode()).hexdigest()


def _stamp(path: Path) -> tuple[int, ...]:
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def load_corpus_keys(root: Path, structures: pl.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    """Validate the complete pinned audit; return exact-spelling keys and sources."""
    if rdBase.rdkitVersion != AUDITED_RDKIT:
        raise ValueError('corpus metric audit requires RDKit ' + AUDITED_RDKIT)
    sources = {str((root / name).resolve()): expected for name, expected in AUDIT_PINS.items()}
    metric = Path(metric_key.__code__.co_filename).resolve()
    before = {path: _stamp(Path(path)) for path in (*sources, str(metric))}
    source = metric.read_bytes()
    if _metric_digest(source) != METRIC_SHA256:
        raise ValueError('audited key reuse requires the audited metric implementation')
    for path, expected in sources.items():
        if _digest(Path(path)) != expected:
            raise ValueError(f'audited normalization source changed: {path}')
    protocol = json.loads((root / PROTOCOL).read_text())
    if (protocol['artifacts']['corrected_corpus_metric_keys.parquet'] != {
            'path': AUDIT, 'sha256': AUDIT_PINS[AUDIT]}
            or protocol['source_changed_during_audit']
            or protocol['executing_source_hashes']['src/casmi/chem.py'] != AUDIT_CHEM_SHA256):
        raise ValueError('corpus metric audit source attestation differs')
    audit = pl.read_parquet(root / AUDIT)
    columns = ['mol_id', 'smiles', 'key', 'formula']
    if (not audit.select(columns).equals(structures.select(columns))
            or audit['mol_id'].n_unique() != audit.height or audit['metric_key'].null_count()
            or audit.filter(pl.col('key') != pl.col('metric_key')).height):
        raise ValueError('full-corpus exact-spelling metric audit differs')
    ambiguous = audit.group_by('smiles').agg(pl.col('metric_key').n_unique().alias('keys'))
    if ambiguous.filter(pl.col('keys') != 1).height:
        raise ValueError('audit has conflicting keys for one exact spelling')
    if any(_stamp(Path(path)) != stamp for path, stamp in before.items()):
        raise ValueError('audited normalization source changed during loading')
    sources[str(metric)] = hashlib.sha256(source).hexdigest()
    return dict(audit.select('smiles', 'metric_key').iter_rows()), sources


def _canonicalize(smiles: str) -> tuple[str, str, str | None]:
    try:
        mol = canonical_molecule(smiles)
        canonical = Chem.MolToSmiles(mol)
    except ValueError:
        canonical = smiles
        mol = Chem.MolFromSmiles(smiles)
    return smiles, canonical, None if mol is None else CalcMolFormula(mol)


def _identify(smiles: str) -> tuple[str, str | None]:
    return smiles, metric_key(smiles)


def _record_hash(binding: str, values: tuple) -> str:
    return _json_hash([binding, *values])


def normalize_many(smiles: list[str], cache_dir: Path, workers: int = 4, *,
                   audited_keys: dict[str, str] | None = None,
                   source_bindings: dict[str, str] | None = None) -> dict[str, dict]:
    """Normalize unknown unique strings once with at most four spawned CPU workers.

    Each committed chunk is resumable. The cache binds source bytes, metric/RDKit
    implementation and the exact audited-key mapping; changed bindings require a
    distinct cache. No neural model, CUDA, scheduler or external service is used.
    """
    if not 1 <= workers <= 4:
        raise ValueError('normalization requires one to four CPU workers')
    if any(not isinstance(s, str) for s in smiles):
        raise ValueError('normalization requires exact SMILES strings')
    requested = sorted(set(smiles))
    audited_keys = {} if audited_keys is None else audited_keys
    source_bindings = {} if source_bindings is None else source_bindings
    before = {path: _stamp(Path(path)) for path in source_bindings}
    for path, expected in source_bindings.items():
        if _digest(Path(path)) != expected:
            raise ValueError(f'normalization input changed: {path}')
    if audited_keys:
        if rdBase.rdkitVersion != AUDITED_RDKIT:
            raise ValueError('audited key reuse requires RDKit ' + AUDITED_RDKIT)
        if _metric_digest(Path(metric_key.__code__.co_filename).read_bytes()) != METRIC_SHA256:
            raise ValueError('audited key reuse requires the audited metric implementation')
        audits = [Path(path) for path, sha in source_bindings.items()
                  if path.endswith(AUDIT) and sha == AUDIT_PINS[AUDIT]]
        if len(audits) != 1:
            raise ValueError('audited keys require the exact pinned corpus normalization artifact')
        actual = dict(pl.read_parquet(audits[0], columns=['smiles', 'metric_key']).iter_rows())
        if actual != audited_keys:
            raise ValueError('provided keys differ from the exact audited spellings')
    implementation = {str(Path(path).resolve()): _digest(Path(path)) for path in (
        __file__, canonical_molecule.__code__.co_filename, metric_key.__code__.co_filename)}
    binding = {'schema': 'action-normalization-cache-v1', 'sources': source_bindings,
               'implementation': implementation, 'rdkit': rdBase.rdkitVersion,
               'audited_keys_sha256': _json_hash(audited_keys)}
    binding_sha = _json_hash(binding)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        database = cache_dir / 'records.sqlite'
        connection = sqlite3.connect(database)
        try:
            if connection.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('normalization cache database is corrupt')
            connection.execute('CREATE TABLE IF NOT EXISTS metadata (binding TEXT NOT NULL)')
            connection.execute('CREATE TABLE IF NOT EXISTS canonical '
                               '(original TEXT PRIMARY KEY, smiles TEXT NOT NULL, formula TEXT, checksum TEXT NOT NULL)')
            connection.execute('CREATE TABLE IF NOT EXISTS metric '
                               '(smiles TEXT PRIMARY KEY, key TEXT, checksum TEXT NOT NULL)')
            previous = connection.execute('SELECT binding FROM metadata').fetchone()
            if previous is not None and previous[0] != json.dumps(binding, sort_keys=True):
                raise ValueError('normalization cache source binding differs; use a distinct cache')
            if previous is None:
                with connection:
                    connection.execute('INSERT INTO metadata VALUES (?)', (json.dumps(binding, sort_keys=True),))
                    connection.executemany('INSERT INTO metric VALUES (?, ?, ?)',
                        ((s, key, _record_hash(binding_sha, (s, key))) for s, key in sorted(audited_keys.items())))
            canonical = {}
            for original, normalized, formula, checksum in connection.execute('SELECT * FROM canonical'):
                if checksum != _record_hash(binding_sha, (original, normalized, formula)):
                    raise ValueError('normalization cache canonical row changed')
                canonical[original] = (normalized, formula)
            keys = {}
            for normalized, key, checksum in connection.execute('SELECT * FROM metric'):
                if checksum != _record_hash(binding_sha, (normalized, key)):
                    raise ValueError('normalization cache metric row changed')
                keys[normalized] = key
            missing = [s for s in requested if s not in canonical]
            progress = {'binding_sha256': binding_sha, 'requested_unique': len(requested),
                        'canonical_cache_hits': len(requested) - len(missing),
                        'canonical_completed': 0, 'metric_completed': 0, 'phase': 'canonicalize'}

            def persist():
                _atomic_json(cache_dir / 'progress.json', progress)
                print(json.dumps({'normalization': progress}, sort_keys=True), flush=True)

            persist()
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
                for start in range(0, len(missing), CHUNK):
                    rows = list(pool.map(_canonicalize, missing[start:start + CHUNK], chunksize=16))
                    with connection:
                        connection.executemany('INSERT INTO canonical VALUES (?, ?, ?, ?)',
                            ((s, normalized, formula, _record_hash(binding_sha, (s, normalized, formula)))
                             for s, normalized, formula in rows))
                    canonical.update((s, (normalized, formula)) for s, normalized, formula in rows)
                    progress['canonical_completed'] += len(rows)
                    persist()
                unknown = sorted({canonical[s][0] for s in requested} - keys.keys())
                progress.update(phase='metric_keys', metric_unknown_unique=len(unknown),
                                metric_known_unique=len({canonical[s][0] for s in requested}) - len(unknown))
                persist()
                for start in range(0, len(unknown), CHUNK):
                    rows = list(pool.map(_identify, unknown[start:start + CHUNK], chunksize=16))
                    with connection:
                        connection.executemany('INSERT INTO metric VALUES (?, ?, ?)',
                            ((s, key, _record_hash(binding_sha, (s, key))) for s, key in rows))
                    keys.update(rows)
                    progress['metric_completed'] += len(rows)
                    persist()
            result = {s: {'canonical_smiles': canonical[s][0], 'metric_key': keys[canonical[s][0]],
                           'formula': canonical[s][1]} for s in requested}
            progress.update(phase='verify_sources', result_sha256=_json_hash(result))
            persist()
        finally:
            connection.close()
        if any(_stamp(Path(path)) != before[path] for path in source_bindings):
            raise ValueError('normalization input changed during processing')
        if any(_digest(Path(path)) != expected for path, expected in implementation.items()):
            raise ValueError('normalization implementation changed during processing')
        progress['phase'] = 'complete'
        persist()
        _atomic_json(cache_dir / 'manifest.json', {'status': 'complete', 'binding': binding,
            'binding_sha256': binding_sha, 'request_sha256': _json_hash(requested),
            'result_sha256': _json_hash(result), 'progress': progress,
            'outputs': {'records.sqlite': _digest(database)}})
        return result
