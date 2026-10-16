"""CPU publication gate for retained full-bank retrieval observations.

The v1 GPU envelope completed all ranking and reference work, then expired while
rehashing inputs. This separate verifier never edits that observation, extends
its deadline, or executes CUDA. It publishes a NEW receipt only after complete
content verification and checks of the retained context payload.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

PROFILER_SHA256 = 'eda4560f3a960047d0bfc29062f8af360fec003839225f4b22d0795f3f2f3404'


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def stamp(path: Path) -> tuple[int, ...]:
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def read_bound_files(paths: list[Path]) -> tuple[dict[Path, bytes], dict[Path, tuple[int, ...]]]:
    """Snapshot before reading; parse and hash the same bytes, then check stability."""
    initial = {path: stamp(path) for path in paths}
    content = {path: path.read_bytes() for path in paths}
    if any(stamp(path) != initial[path] for path in paths):
        raise ValueError('publication evidence changed while reading its bound bytes')
    return content, initial


def validate_observation(report: dict, context: dict[str, np.ndarray]) -> dict:
    """Check completed compute separately from the failed enclosing deadline."""
    if report['status'] != 'incomplete_deadline':
        raise ValueError('observation did not reach the publication-verification boundary')
    if report.get('hard_deadline_seconds') != 110:
        raise ValueError('unexpected original diagnostic deadline')
    shape, coverage = report['shape'], report['coverage']
    if (shape['dimensions'] != 512 or shape['block'] != 65536 or shape['k'] != 4
            or shape['queries'] != coverage['supported'] or shape['queries'] < 2
            or coverage['identities'] != coverage['supported'] + coverage['unsupported']):
        raise ValueError('full production query/shape/coverage contract differs')
    rows, scores, keys = (context[name] for name in ('rows', 'scores', 'metric_key'))
    if (rows.shape != (shape['queries'], shape['k']) or scores.shape != rows.shape
            or rows.dtype != np.dtype('int64') or scores.dtype != np.dtype('float32')
            or keys.shape != (shape['queries'],) or len(np.unique(keys)) != len(keys)
            or not np.isfinite(scores).all() or (rows < 0).any() or (rows >= shape['bank_rows']).any()):
        raise ValueError('retained context payload has invalid shape, type or values')
    if hashlib.sha256(rows.tobytes() + scores.tobytes()).hexdigest() != report['shared_context_sha256']:
        raise ValueError('retained context payload differs from GPU observation')
    if hashlib.sha256('\n'.join(keys.tolist()).encode()).hexdigest() != report['query_keys_sha256']:
        raise ValueError('retained query order differs from GPU observation')
    references = report['reference_queries']
    if [r['index'] for r in references] != [0, shape['queries'] - 1]:
        raise ValueError('both declared first/last references are required')
    for reference in references:
        index = reference['index']
        if (reference['row_equal'] is not True or reference['score_bytes_equal'] is not True
                or reference['max_score_error'] != 0 or reference['metric_key'] != keys[index]
                or not np.array_equal(rows[index], np.asarray(reference['rows'], dtype=np.int64))
                or scores[index].tobytes() != np.asarray(reference['scores'], dtype=np.float32).tobytes()):
            raise ValueError('retained sampled reference does not prove exact row/score parity')
    costs = [report['setup_seconds'], report['shared_seconds'], *(r['wall_seconds'] for r in references)]
    if not all(math.isfinite(cost) and cost > 0 for cost in costs):
        raise ValueError('incomplete or invalid compute timing')
    extrapolated = sum(r['wall_seconds'] for r in references) / len(references) * shape['queries']
    if report['legacy_full_population_seconds_extrapolated'] != extrapolated:
        raise ValueError('legacy full-population extrapolation differs from retained observations')
    # This field is written by the frozen v1 profiler only after both references
    # pass. Requiring it rejects observations stopped within a reference call.
    if not isinstance(report['cuda_peak_allocated'], int) or report['cuda_peak_allocated'] < 1:
        raise ValueError('compute-completion marker missing')
    return {'setup_seconds': report['setup_seconds'], 'shared_seconds': report['shared_seconds'],
            'legacy_singleton_reference_seconds': [r['wall_seconds'] for r in references],
            'legacy_full_population_seconds_extrapolated': extrapolated,
            'retrieval_speed_ratio_extrapolated': extrapolated / report['shared_seconds'],
            'parity_scope': 'first and last supported queries, byte-exact rows and scores; not all-query empirical parity'}


def main() -> None:
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observations', type=Path, required=True)
    p.add_argument('--contexts', type=Path, required=True)
    p.add_argument('--source-manifest', type=Path, required=True)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--original-job', type=int, required=True,
                   help='failed enclosing mlq job, recorded separately from completed measurement')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise ValueError('publication receipt is immutable; choose a new output path')
    if args.original_job < 1:
        raise ValueError('original mlq job must be positive')
    observations, contexts, manifest, verifier = (path.resolve() for path in
        (args.observations, args.contexts, args.source_manifest, Path(__file__)))
    raw, initial_stamps = read_bound_files([observations, contexts, manifest, verifier])
    initial_hashes = {path: hashlib.sha256(content).hexdigest() for path, content in raw.items()}
    observation_sha = initial_hashes[observations]
    report = json.loads(raw[observations])
    with np.load(io.BytesIO(raw[contexts]), allow_pickle=False) as payload:
        context = {name: np.array(payload[name]) for name in payload.files}
    metrics = validate_observation(report, context)
    profilers = [(path, sha) for path, sha in report['inputs'].items()
                 if Path(path).name == 'profile_shared_retrieval.py']
    if len(profilers) != 1 or profilers[0][1] != PROFILER_SHA256:
        raise ValueError('observation does not bind the reviewed v1 profiler')
    bank = [sha for path, sha in report['inputs'].items() if Path(path).name == 'emb.f16.npy']
    if bank != [report['embedding_bank_sha256']]:
        raise ValueError('embedding bank input binding is absent or inconsistent')
    source_manifest = json.loads(raw[manifest])
    source_root = args.source_root.resolve()
    expected_sources = {str((source_root / name).resolve()): sha
                        for name, sha in source_manifest['source_hashes'].items()}
    recorded_sources = {path: sha for path, sha in report['inputs'].items()
                        if Path(path).resolve().is_relative_to(source_root)}
    if expected_sources != recorded_sources:
        raise ValueError('observation sources differ from the original frozen runtime manifest')
    inputs = {Path(path): expected for path, expected in report['inputs'].items()}
    inputs.update(initial_hashes)
    before = {path: stamp(path) for path in inputs}
    # Preserve the original pre-read stamps; replacing these with stamps taken
    # after parsing would allow a changed file to bind unvalidated bytes.
    before.update(initial_stamps)
    for path, expected in inputs.items():
        if digest(path) != expected:
            raise ValueError(f'input/source/observation changed: {path}')
    if any(stamp(path) != before[path] for path in inputs):
        raise ValueError('input/source metadata changed during content verification')
    receipt = {'schema': 'casmi.shared-retrieval-publication.v2', 'status': 'complete',
        'scope': report['scope'], 'original_observation_status': report['status'],
        'original_execution': {'mlq_job': args.original_job, 'status': 'failed_deadline',
                               'measurement_recovered_by': 'separate full-content CPU verification'},
        'original_deadline_seconds': report['hard_deadline_seconds'],
        'observations': str(args.observations.resolve()), 'observations_sha256': observation_sha,
        'source_root': str(source_root), 'source_manifest': str(args.source_manifest.resolve()),
        'inputs': {str(path.resolve()): sha for path, sha in inputs.items()},
        'shape': report['shape'], 'coverage': report['coverage'],
        'query_keys_sha256': report['query_keys_sha256'],
        'permitted_rows_sha256': report['permitted_rows_sha256'],
        'shared_context_sha256': report['shared_context_sha256'],
        'metrics': metrics, 'postverification_seconds': time.monotonic() - started,
        'limits': 'no model/quality/full-chain speed claim; old timed-out observation preserved unchanged'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Publish a fully written file atomically, without replacing an existing
    # receipt. An interrupted write leaves only a private temporary artifact.
    with tempfile.NamedTemporaryFile(mode='w', dir=args.out.parent,
            prefix=f'.{args.out.name}.', suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(receipt, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, args.out)
    finally:
        temporary.unlink()


if __name__ == '__main__':
    main()
