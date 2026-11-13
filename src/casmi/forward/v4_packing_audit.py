"""Source-bound parallel packing audit for a cloned v4 data namespace.

Run through an exclusive mlq lease with a host-memory scope. Workers only collate
CPU inputs and return small records; no neural execution or padded batch cache.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import resource
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi.forward.v4_data import (
    GRID_GEOMETRY_RULE,
    ROOT,
    TARGET_RULE,
    GroupSampler,
    TrainingData,
    V4BatchShape,
    V4Collator,
    _write_json,
    audit_packing,
    static_memory_inventory,
    verify_manifest_inputs,
)
from casmi.molstore import MolStore, mol_cache
from casmi.receipt import file_digest
from casmi.spectra import SpectrumStore

_DATA = None
_COLLATOR = None
_MANIFEST_SHA = None


def cgroup_memory() -> dict:
    """This lease's cgroup-v2 aggregate, not summed shared worker RSS."""
    lines = Path('/proc/self/cgroup').read_text().splitlines()
    relative = next((line.split('::',1)[1] for line in lines if line.startswith('0::')),None)
    if relative is None:
        return {'available':False,'reason':'no cgroup-v2 membership'}
    folder = Path('/sys/fs/cgroup')/relative.lstrip('/')
    result = {'available':True,'path':str(folder)}
    for name in ('memory.current','memory.peak','memory.max','memory.swap.current','memory.swap.max'):
        try:
            value = (folder/name).read_text().strip()
            result[name] = int(value) if value != 'max' else value
        except OSError as error:
            result[name] = str(error)
    for name in ('memory.events','memory.stat'):
        try:
            values = {key:int(value) for key,value in (line.split() for line in (folder/name).read_text().splitlines())}
            result[name] = values if name == 'memory.events' else {
                key:values[key] for key in ('anon','file','kernel','file_mapped','shmem','pagetables') if key in values}
        except OSError as error:
            result[name] = str(error)
    return result


def worker_resident_memory() -> dict:
    """Separate anonymous/file residency without pretending shared RSS is additive."""
    result = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        key,_,value = line.partition(':')
        if key in ('VmRSS','RssAnon','RssFile','RssShmem'):
            result[key+'_bytes'] = int(value.split()[0])*1024
    return result


def _policy(source: Path, certificate: Path, certificate_source: Path, edge_cap: int, bin_cap: int,
            workers: int, source_archive: Path | None) -> dict:
    return {'version':3,'target_rule':TARGET_RULE,'grid_geometry_rule':GRID_GEOMETRY_RULE,
            'origin_manifest':{'path':str(source.resolve()),**file_digest(source)},
            'certificate':{'path':str(certificate.resolve()),**file_digest(certificate)},
            'certificate_source':{'path':str(certificate_source.resolve()),**file_digest(certificate_source)},
            'audit_source':file_digest(Path(__file__)), 'grid_edge_cap':edge_cap,'grid_bin_cap':bin_cap,
            'active_data_source':file_digest(ROOT/'src/casmi/forward/v4_data.py'),
            'source_archive':None if source_archive is None else {
                'path':str(source_archive.resolve()),'manifest':file_digest(source_archive)},
            'workers':workers,'max_inflight':2*workers,'epoch':0,'start_prefix':'empty',
            'worker_storage_policy':'controller-only roster; workers keep store and numeric spectrum views; ce/offsets readonly mmap; no unused metadata frame',
            'worker_result':'small counts/timings/RSS only; padded buffers are discarded in worker'}


def validate_certificate(report: dict, origin: Path, certificate_source: Path, edge_cap: int,
                         bin_cap: int) -> None:
    if not report.get('refinement_complete'):
        raise ValueError('atomic capacity certificate refinement is incomplete')
    if report['binding']['manifest'] != file_digest(origin)['sha256']:
        raise ValueError('atomic certificate names another origin manifest')
    if report['binding']['source'] != file_digest(certificate_source)['sha256']:
        raise ValueError('atomic certificate source changed')
    if report['grid_width'] != .01 or report['cutoff_sigma'] != 8.:
        raise ValueError('atomic certificate uses another grid/kernel policy')
    if report.get('target_rule',report.get('binding',{}).get('target_rule')) != TARGET_RULE:
        raise ValueError('atomic certificate does not bind the active Gaussian-observed V2 producer')
    if edge_cap < report['guaranteed_edge_upper_bound'] or bin_cap < report['guaranteed_atomic_bin_upper_bound']:
        raise ValueError('chosen capacities are below the certified atomic upper bounds')


def clone_namespace(origin: Path, out: Path, certificate: Path, certificate_source: Path,
                    edge_cap: int, bin_cap: int, workers: int, source_archive: Path | None = None) -> Path:
    """Copy biological inputs verbatim; change only explicit packing resources."""
    origin,out = origin.resolve(),out.resolve()
    if not 1 <= workers <= 8 or min(edge_cap,bin_cap)<=0:
        raise ValueError('packing requires positive capacities and1..8 workers')
    if out == origin.parent:
        raise ValueError('parallel packing needs a new namespace')
    policy = _policy(origin,certificate,certificate_source,edge_cap,bin_cap,workers,source_archive)
    target = out/'manifest.json'
    if target.exists():
        manifest = json.loads(target.read_text())
        if manifest.get('parallel_packing_policy') != policy:
            raise ValueError('parallel packing source/resource recipe changed; use a new namespace')
        verify_manifest_inputs(target,manifest)
        return target
    if out.exists() and any(out.iterdir()):
        raise ValueError('new packing namespace is nonempty without its bound manifest')
    from casmi.forward.v4_budget import verify_inventory_origin
    manifest = verify_inventory_origin(origin,source_archive)
    report = json.loads(certificate.read_text())
    validate_certificate(report,origin,certificate_source,edge_cap,bin_cap)
    if report['owners'] != manifest['eligible_owners'] or report['acquisitions'] != manifest['eligible_acquisitions']:
        raise ValueError('atomic certificate covers another biological roster')
    out.mkdir(parents=True,exist_ok=True)
    manifest = copy.deepcopy(manifest)
    original_sources = copy.deepcopy(manifest['source_hashes'])
    original_target_rule = manifest.get('target_rule','delta_observed_v1')
    for filename in ('owners.parquet','negative_exclusions.json'):
        before = origin.parent/filename
        after = out/filename
        shutil.copy2(before,after)
        for key in list(manifest['inputs']):
            if Path(key).resolve() == before.resolve():
                del manifest['inputs'][key]
        manifest['inputs'][str(after)] = file_digest(after)
    # Keep the old failure/prefix untouched. This larger-cap partition starts empty.
    manifest['status'] = 'packing_audit'
    manifest.pop('parallel_packing_profile',None)
    manifest['preparation_recipe'].update(grid_edge_cap=edge_cap,grid_bin_cap=bin_cap,
        packing_engine='casmi.forward.v4_packing_audit:v3',target_rule=TARGET_RULE,
        grid_geometry_rule=GRID_GEOMETRY_RULE)
    manifest['target_rule'] = TARGET_RULE
    manifest['grid_geometry_rule'] = GRID_GEOMETRY_RULE
    manifest['audit'].update(target_rule=TARGET_RULE,
        grid_geometry_rule=GRID_GEOMETRY_RULE,
        target_kernel='observed-mz centered, same frozen parent sigma, no offset; finite-range normalized8sigma')
    manifest['source_hashes'] = {name:file_digest(ROOT/name)['sha256'] for name in original_sources}
    manifest['producer_transition'] = {'from_target_rule':original_target_rule,
        'to_target_rule':TARGET_RULE,'origin_source_hashes':original_sources,
        'source_archive':None if source_archive is None else str(source_archive.resolve()),
        'biological_roster':'owners and exclusions copied byte-for-byte; identities, acquisitions and parent weights unchanged'}
    manifest['shape'].update(grid_edges=edge_cap,grid_bins=bin_cap)
    manifest['memory_inventory'] = static_memory_inventory(V4BatchShape(**manifest['shape']),
        manifest['memory_inventory']['parent_weight_storage_bytes'])
    manifest['exposure'] = {'frozen':False,'eligible_owners':manifest['eligible_owners'],
        'total_positive_exposure':manifest['eligible_owners']*manifest['epochs'],
        'batches_per_epoch':None,'positive_spectra_per_batch':None}
    manifest['parallel_packing_policy'] = policy
    manifest['source_hashes'][str(Path(__file__).resolve().relative_to(ROOT))] = policy['audit_source']['sha256']
    for path in (origin,certificate,certificate_source):
        manifest['inputs'][str(path.resolve())] = file_digest(path)
    if source_archive is not None:
        archive_manifest = source_archive
        manifest['inputs'][str(archive_manifest.resolve())] = file_digest(archive_manifest)
        archive_entries = json.loads(archive_manifest.read_text())
        for name,expected in original_sources.items():
            if file_digest(ROOT/name)['sha256'] != expected:
                archived = ROOT/archive_entries[name]['archive']
                manifest['inputs'][str(archived.resolve())] = file_digest(archived)
    _write_json(target,manifest)
    _write_json(out/'packing_audit.json',[])
    return target


def _worker_init(manifest_path: str, manifest_sha: str) -> None:
    global _DATA,_COLLATOR,_MANIFEST_SHA
    path = Path(manifest_path)
    if file_digest(path)['sha256'] != manifest_sha:
        raise ValueError('worker manifest changed after admission')
    _MANIFEST_SHA = manifest_sha
    manifest = json.loads(path.read_text())
    # The controller already froze and validated the complete biological roster.
    # Workers receive explicit atomic plans; duplicating its Python acquisition
    # lists/owner frame in every worker is unnecessary live anonymous memory.
    spectra = SpectrumStore()
    spectra.ce = np.load(spectra.path/'ce.npy',mmap_mode='r')
    spectra.peak_off = np.load(spectra.path/'peak_off.npy',mmap_mode='r')
    del spectra.meta
    _DATA = SimpleNamespace(store=MolStore(mol_cache()),spectra=spectra)
    _COLLATOR = V4Collator(_DATA.spectra,V4BatchShape(**manifest['shape']),
        {k:np.asarray(v) for k,v in manifest['measurement_reference'].items()},
        max_peaks=manifest['parent_train_config'].get('max_peaks',128))


def _worker_audit(task) -> dict:
    logical,groups,deadline = task
    started,cpu_started = time.monotonic(),time.process_time()
    record = {'logical':logical,'group_sizes':[],'max_grid_edges':0,'max_grid_bins':0,
              'successful_part_seconds':0.0,'complete':False,'packing_manifest_sha256':_MANIFEST_SHA}
    if started >= deadline:
        return record
    for part in _COLLATOR.iter_groups(_DATA,groups):
        record['group_sizes'].append(part['n_groups'])
        record['max_grid_edges'] = max(record['max_grid_edges'],part['grid_edges'])
        record['max_grid_bins'] = max(record['max_grid_bins'],part['grid_bins'])
        record['successful_part_seconds'] += part['collate_seconds']
        # Do not retain the previous successful buffer while requesting the next.
        del part
        if time.monotonic() >= deadline:
            return record
    record.update(complete=True,seconds=time.monotonic()-started,
        worker_cpu_seconds=time.process_time()-cpu_started,
        worker_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
        worker_resident_memory=worker_resident_memory())
    return record


def validate_prefix(records: list[dict], manifest_sha: str | None = None) -> None:
    if any(not record.get('complete') or record['logical'] != i for i,record in enumerate(records)):
        raise ValueError('packing checkpoint is not a complete ordered logical prefix')
    if manifest_sha is not None and any(r.get('packing_manifest_sha256') != manifest_sha for r in records):
        raise ValueError('packing checkpoint names another source/manifest/resource recipe')


def run_parallel(manifest_path: Path, *, workers: int = 4, session_minutes: float = 12) -> bool:
    """Bounded two-tasks-per-worker queue with an atomically committed prefix."""
    started = time.monotonic()
    if not 1 <= workers <= 8 or not 0 < session_minutes <= 12:
        raise ValueError('parallel audit supports1..8 workers and <=12min cooperative sessions')
    manifest = json.loads(manifest_path.read_text())
    verify_manifest_inputs(manifest_path,manifest)
    if workers != manifest['parallel_packing_policy']['workers']:
        raise ValueError('worker count differs from bound packing resource policy')
    if manifest['status'] == 'ready':
        print(json.dumps({'status':'ready','profile':manifest.get('parallel_packing_profile')},indent=2),flush=True)
        return True
    data = TrainingData(manifest_path,allow_unready=True)
    sampler = GroupSampler(data,V4BatchShape(**manifest['shape']),
        max_peaks=manifest['parent_train_config'].get('max_peaks',128))
    batches = sampler.batches(0)
    del sampler,data
    progress_path = manifest_path.parent/'packing_audit.json'
    records = json.loads(progress_path.read_text())
    manifest_sha = file_digest(manifest_path)['sha256']
    validate_prefix(records,manifest_sha)
    if len(records)>len(batches):
        raise ValueError('packing prefix exceeds logical epoch')
    profile_path = manifest_path.parent/'parallel_packing_sessions.json'
    sessions = json.loads(profile_path.read_text()) if profile_path.exists() else []
    memory_before = cgroup_memory()
    deadline = started+60*session_minutes
    submit_until = deadline-min(60.,session_minutes*15.)
    next_submit = next_commit = len(records)
    inflight = {}
    failure = None
    try:
        with ProcessPoolExecutor(workers,mp_context=mp.get_context('forkserver'),
                initializer=_worker_init,initargs=(str(manifest_path),manifest_sha)) as executor:
            def submit_available():
                nonlocal next_submit
                while (next_submit<len(batches) and len(inflight)<2*workers
                       and time.monotonic()<submit_until):
                    inflight[next_submit] = executor.submit(_worker_audit,(next_submit,batches[next_submit],deadline))
                    next_submit += 1
            submit_available()
            while next_commit in inflight:
                record = inflight.pop(next_commit).result()
                if not record['complete']:
                    break
                records.append(record)
                _write_json(progress_path,records)
                next_commit += 1
                if next_commit%25 == 0:
                    print(f'parallel packing {next_commit}/{len(batches)} wall={time.monotonic()-started:.1f}s',flush=True)
                submit_available()
            for future in inflight.values():
                future.cancel()
    except BaseException as error:
        failure = repr(error)
        raise
    finally:
        session = {'wall_seconds':time.monotonic()-started,'workers':workers,'max_inflight':2*workers,
            'prefix_after':len(records),'logical_batches':len(batches),'cgroup_before':memory_before,
            'cgroup_after_workers_exit':cgroup_memory(),'failure':failure,
            'worker_rss_scope':'ru_maxrss per worker includes shared mmap pages; summing these is NOT physical RAM',
            'task_seconds_scope':'seconds includes failed recursive attempts; successful_part_seconds excludes them'}
        sessions.append(session)
        _write_json(profile_path,sessions)
    if len(records)<len(batches):
        print(json.dumps({'status':'packing_audit','prefix':len(records),'logical':len(batches),'session':session},indent=2),flush=True)
        return False
    # The frozen finalizer sees an already complete prefix and does no collation.
    if not audit_packing(manifest_path,session_minutes=.1):
        raise RuntimeError('completed-prefix frozen finalizer unexpectedly requested more work')
    manifest = json.loads(manifest_path.read_text())
    manifest['parallel_packing_profile'] = {'sessions':sessions,
        'sum_worker_task_wall_seconds':sum(r['seconds'] for r in records),
        'sum_worker_cpu_seconds':sum(r['worker_cpu_seconds'] for r in records),
        'sum_successful_part_wall_seconds':sum(r['successful_part_seconds'] for r in records),
        'largest_reported_worker_peak_rss_bytes':max(r['worker_peak_rss_bytes'] for r in records),
        'rss_scope':session['worker_rss_scope'],
        'summed_task_timing_scope':'Committed prefix tasks; session wall also includes startup, drain and discarded incomplete work'}
    _write_json(manifest_path,manifest)
    print(json.dumps(manifest['parallel_packing_profile'],indent=2),flush=True)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    inventory = sub.add_parser('inventory',help='run the public atomic-cap inventory without neural execution')
    inventory.add_argument('--manifest',type=Path,required=True)
    inventory.add_argument('--out',type=Path,required=True)
    inventory.add_argument('--candidate-cap',type=int,default=8_000_000)
    inventory.add_argument('--seconds',type=float,default=90.)
    inventory.add_argument('--source-archive',type=Path)
    parser.add_argument('--from-manifest',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--certificate',type=Path)
    parser.add_argument('--certificate-source',type=Path)
    parser.add_argument('--grid-edge-cap',type=int)
    parser.add_argument('--grid-bin-cap',type=int)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--session-minutes',type=float,default=12.)
    parser.add_argument('--source-archive',type=Path)
    args = parser.parse_args(argv)
    if args.command == 'inventory':
        from casmi.forward.v4_budget import inventory_atomic_cap
        inventory_atomic_cap(args.manifest,args.out,candidate_cap=args.candidate_cap,seconds=args.seconds,
                             source_archive=args.source_archive)
        return
    required = ('from_manifest','out','certificate','certificate_source','grid_edge_cap','grid_bin_cap')
    if any(getattr(args,name) is None for name in required):
        parser.error('packing requires --from-manifest,--out,--certificate,--certificate-source,--grid-edge-cap,--grid-bin-cap')
    path = clone_namespace(args.from_manifest,args.out,args.certificate,args.certificate_source,
                            args.grid_edge_cap,args.grid_bin_cap,args.workers,args.source_archive)
    run_parallel(path,workers=args.workers,session_minutes=args.session_minutes)


if __name__ == '__main__':
    main()
