#!/usr/bin/env python3
"""Bounded acquisition cache preparation and full-shape old/new execution proof.

Queue every invocation through mlq with a 120s lease. Preparation resumes exact full
population mappings; GPU profiling uses two frozen real chunks and a 90s soft limit.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.inverse.acquisition_storage import atomic_json, commit_chunk, evidence_lock
from casmi.inverse.data import fp_cache
from casmi.inverse.provenance import file_digest, file_stat, input_identifier, verify_data_inputs
from casmi.inverse.score import JointScoringContext, load_inverse
from casmi.molgraph import graph_cache
from casmi.spectra import SpectrumStore


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def initialize_report(old_source, new_source, inputs, **measurements):
    """Each phase starts with independent mutable reporting collections."""
    return {'old_source': old_source, 'new_source': new_source, **inputs, **measurements,
            'passed': False, 'performance_passed': False, 'phases': {},
            'comparisons': [], 'oracle_sha256': {}}


def attach_reference(report, reference, reference_sha256):
    """Import only a complete oracle for the same inputs, source and selected chunks."""
    identities = ('old_source', 'new_source', 'checkpoint', 'queries', 'candidates', 'chunks')
    records = reference.get('phases', {}).get('old', [])
    expected_oracles = {f'oracle-{chunk}-{field}.npy' for chunk in report['chunks']
                        for field in ('scores', 'states', 'metadata')}
    if (reference.get('status') != 'old_complete'
            or any(reference.get(key) != report[key] for key in identities)
            or [record.get('chunk') for record in records] != report['chunks']
            or any(not np.isfinite(record.get('seconds', np.nan)) or record['seconds'] <= 0 for record in records)
            or set(reference.get('oracle_sha256', {})) != expected_oracles):
        raise ValueError('old oracle phase is incomplete or differently bound')
    report['phases']['old'] = list(records)
    report['oracle_sha256'] = dict(reference['oracle_sha256'])
    report['old_reference_sha256'] = reference_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-cache', action='store_true')
    parser.add_argument('--phase', choices=('old', 'new'), default='new')
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--old-snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seconds', type=float, default=90.)
    args = parser.parse_args()
    started = time.monotonic()
    root = Path(__file__).resolve().parents[2]
    wf = module(root / 'scripts/inverse_architecture/acquisitions.py', 'preflight_workflow')
    args.cache.mkdir(parents=True, exist_ok=True)
    old_binding = json.loads((args.evidence / 'extraction-binding.json').read_text())['binding']
    inputs = {k: wf.sha256(p) for k, p in [('queries', args.queries), ('candidates', args.candidates),
                                         ('checkpoint', args.checkpoint)]}
    if any(old_binding[k] != v for k, v in inputs.items()):
        raise ValueError('preflight inputs differ from frozen evidence')
    cands = pl.read_parquet(args.candidates).sort('qid', maintain_order=True)
    cache_binding = {'candidates': inputs['candidates'], 'rows': cands.height}
    progress_path = args.cache / 'progress.json'
    if args.prepare_cache:
        with evidence_lock(args.cache):
            progress = json.loads(progress_path.read_text()) if progress_path.exists() else {'binding': cache_binding, 'rows': 0, 'seconds': 0.}
            if progress['binding'] != cache_binding:
                raise ValueError('prepared row cache population differs')
            stores = (fp_cache(), graph_cache())
            arrays = [np.lib.format.open_memmap(args.cache / name, mode='r+' if (args.cache / name).exists() else 'w+',
                                                shape=(cands.height,), dtype=np.int64)
                      for name in ('fp_rows.npy', 'graph_rows.npy')]
            # Each cache resolves the whole duplicate-heavy population in one join.
            # Chunked store.rows would rescan the complete SMILES index hundreds of times.
            completed_tables = progress.setdefault('completed_mapping_tables', [])
            for name, array, store in zip(('fp_rows.npy', 'graph_rows.npy'), arrays, stores, strict=True):
                if name in completed_tables:
                    continue
                if time.monotonic() - invocation_start > args.seconds - 20:
                    break
                table_start = time.monotonic()
                array[:] = store.rows(cands['smiles'])
                array.flush()
                with (args.cache / name).open('rb') as stream:
                    os.fsync(stream.fileno())
                completed_tables.append(name)
                progress.setdefault('mapping_table_seconds', {})[name] = time.monotonic() - table_start
                progress['seconds'] += time.monotonic() - started
                started = time.monotonic()
                if len(completed_tables) == 2:
                    progress['rows'] = cands.height
                atomic_json(progress_path, progress)
            progress['complete'] = False
            if len(completed_tables) == 2:
                cache_inputs = progress.setdefault('cache_inputs', {})
                files = [(store.root / name, True) for store in stores for name in ('idx.bin', 'val.bin', 'off.bin')
                         if (store.root / name).exists()]
                files += [(path, False) for store in stores for path in (store.root / 'index').rglob('*.parquet')]
                files += [(args.cache / name, False) for name in ('fp_rows.npy', 'graph_rows.npy')]
                for path, prefix in files:
                    identifier = input_identifier(root, path)
                    if identifier in cache_inputs:
                        continue
                    if time.monotonic() - invocation_start > args.seconds - 15:
                        break
                    before = file_stat(path)
                    cache_inputs[identifier] = {'stat': before, 'sha256': file_digest(path, before['size']),
                                                'append_only_prefix': prefix}
                    progress['seconds'] += time.monotonic() - started
                    started = time.monotonic()
                    atomic_json(progress_path, progress)
                progress['complete'] = len(cache_inputs) == len(files)
                if progress['complete']:
                    verify_data_inputs(root, cache_inputs)
            atomic_json(progress_path, progress)
            print(json.dumps(progress), flush=True)
        return
    progress = json.loads(progress_path.read_text())
    if progress['binding'] != cache_binding or not progress.get('complete'):
        raise ValueError('full-population cache preparation must complete before GPU profiling')
    verify_data_inputs(root, progress['cache_inputs'])
    mappings = tuple(np.load(args.cache / name, mmap_mode='r') for name in ('fp_rows.npy', 'graph_rows.npy'))
    # The oracle is frozen old scoring code; all of its numerical model/feature dependencies stay identical.
    dependencies = ['src/casmi/inverse/model.py', 'src/casmi/inverse/data.py', 'src/casmi/inverse/annotate.py',
                    'src/casmi/inverse/fragments.py', 'src/casmi/transformer.py', 'src/casmi/molgraph.py',
                    'src/casmi/forward/model.py', 'src/casmi/spectra.py']
    current_source = wf.source_binding()
    if any(old_binding['source'][name] != current_source[name] for name in dependencies):
        raise ValueError('numerical dependency changed; execution-only migration cannot certify it')
    old_score_path = args.old_snapshot / 'src/casmi/inverse/score.py'
    if wf.sha256(old_score_path) != old_binding['source']['src/casmi/inverse/score.py']:
        raise ValueError('old scoring oracle does not match the original evidence execution binding')
    old_score = module(old_score_path, 'frozen_score_oracle')
    queries = pl.read_parquet(args.queries).sort('qid', maintain_order=True)
    counts = dict(cands.group_by('qid').len().iter_rows())
    chunks = wf.extraction_chunks(queries.select('qid', pl.col('spectra').list.len()).iter_rows(), counts,
                                  old_binding['chunk_spectra'], old_binding['chunk_candidates'])
    bounds_frame = cands.group_by('qid', maintain_order=True).len().with_columns(pl.col('len').cum_sum().alias('end'))
    bounds = {qid: (end - count, end) for qid, count, end in bounds_frame.iter_rows()}
    query_rows = {qid: i for i, qid in enumerate(queries['qid'])}
    offsets = np.load(args.evidence / 'offsets.npy', mmap_mode='r')
    written = np.load(args.evidence / 'written.npy', mmap_mode='r')
    completed = [i for i, qids in enumerate(chunks) if written[offsets[bounds[qids[0]][0]]:offsets[bounds[qids[-1]][1]]].all()]
    if len(completed) < 3:
        raise ValueError('three committed real chunks required')
    # Two successive full training shapes include a cold run and a steady run.
    selected = completed[-2:]
    spectra = SpectrumStore('data/corpus/spectra_store')
    from casmi.data.domains import DOMAINS
    metadata_width = 5 + len(spectra.adducts.names) + len(DOMAINS)
    tables = []
    for index in selected:
        qids = chunks[index]
        begin, end = bounds[qids[0]][0], bounds[qids[-1]][1]
        tables.append((index, begin, end, queries[[query_rows[q] for q in qids]]))
    artifact_directory = args.output.parent / (args.output.stem + '.artifacts')
    scratch = artifact_directory / 'writer-scratch'
    scratch.mkdir(parents=True, exist_ok=True)
    maximum = max(int(offsets[end] - offsets[begin]) for _, begin, end, _ in tables)
    exported_row_bytes = 3 * 4 + old_binding['storage_plan']['arrays']['states.npy']['shape'][1] * 2 + metadata_width * 4
    operational_estimate = cands.height * 16 + maximum * (3 * exported_row_bytes + 1) + 1048576
    frozen_resources = old_binding['resource_policy']
    frozen_allowance = old_binding['storage_plan']['array_bytes'] + frozen_resources['fit_artifact_bytes'] + frozen_resources['evidence_control_bytes']
    if frozen_allowance + operational_estimate > frozen_resources['budget_bytes']:
        raise ValueError('bounded preflight/cache artifacts exceed the complete evidence budget')
    import shutil
    if shutil.disk_usage(args.cache).free < operational_estimate + frozen_resources['reserve_bytes']:
        raise ValueError('preflight scratch allocation would violate the filesystem reserve')
    arrays = {name: np.lib.format.open_memmap(scratch / name, mode='w+', shape=shape, dtype=dtype)
              for name, shape, dtype in [('scores.npy', (maximum, 3), np.float32),
                                         ('states.npy', (maximum, old_binding['storage_plan']['arrays']['states.npy']['shape'][1]), np.float16),
                                         ('metadata.npy', (maximum, metadata_width), np.float32),
                                         ('written.npy', (maximum,), bool)]}
    report = initialize_report(old_binding['source'], current_source, inputs,
                               cache_preparation_seconds=progress['seconds'], cache_rows=cands.height,
                               operational_artifact_estimate_bytes=operational_estimate, chunks=selected,
                               soft_deadline_seconds=args.seconds,
                               writer_contract='old per-batch full-map msync; new bounded-row msync+fsync before written publication',
                               cache_cost_scope='separate complete-population CPU preparation; excluded from steady ratio, reported for amortization',
                               performance_gate='steady end-to-end new/old <= 0.8; exact exported parity')
    old_report_path = args.output.with_suffix('.old.json')
    if args.phase == 'new':
        reference = json.loads(old_report_path.read_text())
        attach_reference(report, reference, wf.sha256(old_report_path))
    phase = args.phase
    report['status'] = phase + '_loading_model'
    def phase_save():
        report['elapsed_seconds'] = time.monotonic() - invocation_start
        report['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        atomic_json(old_report_path if args.phase == 'old' else args.output, report)
    save = phase_save
    save()
    for phase in (args.phase,):
        model, cfg = load_inverse(args.checkpoint, torch.device('cuda'))
        phase_records = []
        report['phases'][phase] = phase_records
        report['status'] = phase + '_context_setup'
        save()
        context = JointScoringContext(model, cfg, cands, spectra, torch.device('cuda'), args.workers,
                                      capture=True, mapped_rows=mappings,
                                      max_candidates=old_binding['chunk_candidates'],
                                      max_spectra=old_binding['chunk_spectra']) if phase == 'new' else None
        if context is not None:
            report['context_setup_seconds'] = context.setup_seconds
        try:
            next_prepared = None
            for position, (index, begin, end, query) in enumerate(tables):
                if time.monotonic() - invocation_start > args.seconds - 10:
                    report['status'] = 'deadline_incomplete'
                    save()
                    return
                lookup = wf.ChunkAcquisitionLookup(query, len(spectra.precursor_mz))
                metadata = wf.acquisition_metadata(spectra, lookup.spectra, len(spectra.adducts.names), len(DOMAINS))
                rows = np.arange(begin, end)
                qids = cands['qid'].to_numpy()[begin:end]
                pairs = int(offsets[end] - offsets[begin])
                arrays['written.npy'][:] = False
                pending = []
                sink_seconds = 0.
                def sink(dest, ids, scores, state, rows=rows, begin=begin, lookup=lookup, qids=qids,
                         metadata=metadata, phase=phase, pending=pending):
                    nonlocal sink_seconds
                    start = time.monotonic()
                    local, ids = dest.cpu().numpy(), ids.cpu().numpy()
                    target = offsets[rows[local]] - offsets[begin] + lookup.slots(qids[local], ids)
                    arrays['scores.npy'][target] = torch.stack([scores[k].float() for k in ('inv', 'xe', 'joint')], -1).cpu().numpy()
                    arrays['states.npy'][target] = state.float().cpu().numpy()
                    arrays['metadata.npy'][target] = metadata[np.searchsorted(lookup.spectra, ids)]
                    if phase == 'old':
                        for name in ('scores.npy', 'states.npy', 'metadata.npy'):
                            arrays[name].flush()
                        arrays['written.npy'][target] = True
                        arrays['written.npy'].flush()
                    else:
                        pending.append(target)
                    sink_seconds += time.monotonic() - start
                report['status'] = phase + '_chunk_start'
                report['active_chunk'] = index
                save()
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                if phase == 'old':
                    old_score.score_joint(model, cfg, cands.slice(begin, end-begin), query, spectra,
                                          torch.device('cuda'), args.workers, pair_sink=sink, capture=True)
                else:
                    prepared = next_prepared if next_prepared is not None else context.prepare(rows, query)
                    next_prepared = None
                    if position + 1 < len(tables):
                        _, next_begin, next_end, next_queries = tables[position + 1]
                        next_prepared = context.prepare(np.arange(next_begin, next_end), next_queries)
                    context.score(prepared, pair_sink=sink, reduce=False)
                    commit_chunk(arrays, np.concatenate(pending))
                torch.cuda.synchronize()
                elapsed = time.monotonic() - start
                record = {'chunk': index, 'pairs': pairs, 'seconds': elapsed, 'pairs_per_second': pairs / elapsed,
                          'sink_seconds': sink_seconds, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()}
                if context is not None:
                    record['scorer_timings'] = context.last_timings
                phase_records.append(record)
                for name in ('scores', 'states', 'metadata'):
                    saved = artifact_directory / f'oracle-{index}-{name}.npy'
                    observed = arrays[name + '.npy'][:pairs]
                    if phase == 'old':
                        temporary = saved.with_suffix('.npy.tmp')
                        with temporary.open('wb') as stream:
                            np.save(stream, observed)
                            stream.flush()
                            os.fsync(stream.fileno())
                        temporary.replace(saved)
                        report['oracle_sha256'][saved.name] = wf.sha256(saved)
                    else:
                        if wf.sha256(saved) != report['oracle_sha256'][saved.name]:
                            raise ValueError('frozen old oracle payload changed between profile phases')
                        expected = np.load(saved, mmap_mode='r')
                        error = float(np.max(np.abs(observed.astype(np.float32)-expected.astype(np.float32))))
                        report['comparisons'].append({'chunk': index, 'field': name, 'max_abs_error': error,
                                                      'exact': bool(np.array_equal(observed, expected))})
                save()
        finally:
            if context is not None:
                context.close()
            if context is not None:
                context.buffers.clear()
                context.model = None
            model._joint_functions.clear()
            del context, model
            gc.collect()
            torch.cuda.empty_cache()
    if args.phase == 'old':
        report['status'] = 'old_complete'
        save()
        return
    if any([record['chunk'] for record in report['phases'][phase]] != selected for phase in ('old', 'new')):
        raise ValueError('performance comparison requires both complete matching phases')
    old_steady = sum(r['seconds'] for r in report['phases']['old'][1:])
    new_steady = sum(r['seconds'] for r in report['phases']['new'][1:])
    report['steady_time_ratio'] = new_steady / old_steady
    report['amortized_cache_preparation_seconds_per_chunk'] = progress['seconds'] / len(chunks)
    report['amortized_new_chunk_seconds'] = new_steady + progress['seconds'] / len(chunks)
    report['performance_passed'] = report['steady_time_ratio'] <= .8
    report['passed'] = all(c['exact'] for c in report['comparisons']) and len(report['comparisons']) == 6
    report['status'] = 'complete'
    save()
    print(json.dumps({'status': report['status'], 'passed': report['passed'],
                      'performance_passed': report['performance_passed'], 'steady_time_ratio': report['steady_time_ratio']}))


if __name__ == '__main__':
    invocation_start = time.monotonic()
    main()
