"""Immutable CPU assembly and fail-closed runtime provenance for measured alignment.

Assembly is preparation, never an embedding export or training authorization. The
entire recovered measured Python tree is pinned, with a fixed reviewed overlay;
there is no caller-selected subset of inverse dependencies.
"""
from __future__ import annotations

import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from .alignment_selection import file_digest, load_contract, verify_source_registry, verify_sources

PARENTS = {
    'observed': ('docs/history/measured-alignment-observed-spellings-2026-10-15.json',
                 '91e1f8bf3f040f900389e4fef98e6f11c0d3e13a493c74e05b0d92ccff88c953'),
    'selection': ('docs/history/measured-alignment-contract-2026-10-14/selection.json',
                  'f917da1c695e2f4f4bc9c45beb736e9c32bc7585dba7b64218092f026a2cae18'),
    'registry': ('docs/history/measured-alignment-contract-2026-10-14/sources.json',
                 '4cbda5315805ee33ebb90e09ed8289ccbf8602484d478b837839a146088907b1'),
}
OVERLAYS = tuple('src/casmi/denovo/' + name + '.py' for name in (
    'alignment', 'alignment_sampling', 'train_alignment', 'alignment_selection', 'alignment_packet',
    'alignment_context', 'alignment_export', 'alignment_production', 'alignment_certify'))
PRODUCTION_CONTRACT = {
    'path': 'production_contract.json',
    'sha256': '23353cb6f721163a9eea1cf5bbb050fb2edd24d986d7b11f8a740fee0dbd6093'}
ENVIRONMENT = {'python': '3.12.13', 'packages': {
    'torch': '2.14.1+cu130', 'rdkit': '2026.3.3', 'numpy': '2.5.3', 'polars': '1.44.2'}}
REQUIRED_ROLES = {'structures', 'ownership', 'training_embeddings', 'calibration',
                  'calibration_formula', 'validation', 'development', 'spectrum_metadata', 'recipe'}


def _read(root, binding):
    verify_sources(root, {binding['path']: binding['sha256']})
    return json.loads((root / binding['path']).read_text())


def _bindings(value):
    """All explicit path/hash nodes in the observed contract, including witnesses."""
    out = {}
    if isinstance(value, dict):
        if {'path', 'sha256'} <= value.keys():
            out[value['path']] = value['sha256']
        for item in value.values():
            out.update(_bindings(item))
    elif isinstance(value, list):
        for item in value:
            out.update(_bindings(item))
    return out


def _parents(root):
    docs = {name: _read(root, {'path': path, 'sha256': digest})
            for name, (path, digest) in PARENTS.items()}
    measured = next(p for p in docs['registry']['source_packets']
                    if p['name'] == 'measured_alignment_preparation')
    return docs, measured


def verify_observed_chain(root: Path, observed: dict) -> None:
    """Check the digest-bound discovery, complete shard set and five receipt links."""
    verify_sources(root, _bindings(observed))
    discovery = _read(root, observed['discovery'])
    directory = (root / observed['discovery']['path']).parent
    verify_sources(root, discovery['inputs_sha256'])
    verify_sources(directory, discovery['outputs_sha256'])
    receipt_binding = observed['audit_observation']['fresh_validation_receipt']
    receipt = _read(root, receipt_binding)
    completion = _read(root, observed['audit_observation']['source_validation_completion'])
    expected_stages = completion['validation_stages_oldest_first']
    seen = []
    digest = receipt_binding['sha256']
    while True:
        if digest in seen or receipt['discovery_sha256'] != observed['discovery']['sha256']:
            raise ValueError('observed validation receipt chain differs')
        seen.append(digest)
        verify_sources(directory / 'validated', receipt['shards_sha256'])
        previous = receipt.get('previous_validation_sha256')
        if not previous:
            break
        path = directory / 'validation_history' / (previous + '.json')
        receipt = _read(path.parent, {'path': path.name, 'sha256': previous})
        digest = previous
    if seen[::-1] != [stage['sha256'] for stage in expected_stages]:
        raise ValueError('complete five-stage observed validation required')
    final = _read(root, receipt_binding)
    if (final['status'] != 'all_declared_spellings_validated' or
            final['validated_variants'] != observed['declared_universe']['distinct_key_smiles_variants']):
        raise ValueError('complete observed variant receipt required')


def runtime_inventory(runtime_root: Path, measured: dict, overlays: dict) -> dict:
    """Check the complete measured tree plus the exact permitted overlay set."""
    if set(overlays) != set(OVERLAYS):
        raise ValueError('exact reviewed overlay set required')
    if any((runtime_root / 'src/casmi').rglob('*.pyc')):
        raise ValueError('runtime bytecode cache forbidden; launch fresh assembly with python -B')
    expected = dict(measured['verified_source_sha256'])
    expected.update(overlays)
    actual = {p.relative_to(runtime_root).as_posix()
              for p in (runtime_root / 'src/casmi').rglob('*.py')}
    if actual != set(expected):
        raise ValueError('runtime Python inventory differs from complete measured tree plus overlays')
    verify_sources(runtime_root, expected)
    return expected


def verify_loaded_modules(runtime_root: Path, sources: dict) -> None:
    """Reject already imported mutable-main modules, namespace fallback and drift.

    Call again after lazy imports and before loading models. This attests loaded
    local Python modules, not third-party wheels, native kernels or future paths.
    """
    root = runtime_root.resolve()
    main = sys.modules.get('__main__')
    main_spec = getattr(main, '__spec__', None)
    main_name = getattr(main_spec, 'name', '') or ''
    modules = list(sys.modules.items())
    if main_name.startswith('casmi.'):
        modules.append((main_name, main))
    for name, module in modules:
        if name != 'casmi' and not name.startswith('casmi.'):
            continue
        filename = getattr(module, '__file__', None)
        if not filename:
            raise ValueError(f'unbound runtime module: {name}')
        path = Path(filename).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'runtime module outside frozen assembly: {name}')
        rel = path.relative_to(root).as_posix()
        if rel not in sources or file_digest(path) != sources[rel]:
            raise ValueError(f'unbound runtime module bytes: {name}')
        if hasattr(module, '__path__') and list(map(lambda x: Path(x).resolve(), module.__path__)) != [path.parent]:
            raise ValueError(f'namespace fallback forbidden: {name}')


def validate_retention(structures, retention, old_owner, old_spectra, retained, b1, validation,
                       witnesses):
    """Validate original IDs and return explicit original-to-compact remapping."""
    for col in ('mol_id', 'metric_key', 'development'):
        if not np.array_equal(np.asarray(structures[col]), np.asarray(retention[col])):
            raise ValueError(f'retention original identity differs: {col}')
    keep = np.asarray(retention['retained'])
    owner, spectra = np.asarray(old_owner), np.asarray(old_spectra)
    if (keep.dtype.kind != 'b' or np.asarray(b1).dtype.kind != 'b' or
            np.asarray(validation).dtype.kind != 'b' or keep.shape != np.shape(b1) or
            keep.shape != np.shape(validation) or owner.dtype.kind not in 'iu' or
            owner.shape != spectra.shape or owner.ndim != 1 or
            (len(owner) and (owner.min() < 0 or owner.max() >= len(keep))) or
            not np.array_equal(keep, ~(np.asarray(b1) | np.asarray(validation)))):
        raise ValueError('retained identity/exclusion ownership differs')
    rows = np.flatnonzero(keep[owner])
    wanted = {'original_acquisition_row': rows, 'original_prepared_owner': owner[rows],
              'store_spectrum_indices': spectra[rows]}
    if set(retained) != set(wanted) or any(not np.array_equal(retained[k], v) for k, v in wanted.items()):
        raise ValueError('retained eligible acquisition rows differ')
    for kind, mask in (('b1', b1), ('validation', validation)):
        found = set()
        for row in witnesses:
            if row['scope'] != 'both' or row['kind'] != kind:
                continue
            i = row['prepared_row']
            if (not 0 <= i < len(keep) or row['metric_key'] != structures['metric_key'][i] or
                    not np.isfinite(row['similarity']) or not row['similarity'] >= row['threshold']):
                raise ValueError('invalid final exclusion witness')
            found.add(i)
        if found != set(np.flatnonzero(mask).tolist()):
            raise ValueError('final exclusion witness coverage differs')
    mapping = np.full(len(keep), -1, dtype=np.int64)
    mapping[keep] = np.arange(keep.sum())
    return np.flatnonzero(keep), mapping


def files_binding(selection, suffix):
    matches = [{'path': p, 'sha256': h} for p, h in selection['source_files'].items()
               if p.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError('exact historical file role required')
    return matches[0]


def relocate_historical_inputs(bindings):
    """Relocate the original declared root, rejecting unrelated absolute paths."""
    original = Path('/home/marvin/Documents/repositories/casmi')
    out = {}
    for name, digest in bindings.items():
        path = Path(name)
        if not path.is_absolute() or not path.is_relative_to(original):
            raise ValueError('historical input path outside original repository')
        out[path.relative_to(original).as_posix()] = digest
    return out


def prepare_retention(source_root, docs, destination):
    """Materialize explicit maps without replacing immutable historical files.

    Trainer targets keep original structure indexing. Compact tables are emitted
    for inspection and future consumers, whose choice must itself be source-bound.
    """
    import polars as pl
    outputs = docs['observed']['audit_observation']['retention_outputs']
    verify_sources(source_root, {v['path']: v['sha256'] for v in outputs.values()})
    structures_binding = files_binding(docs['selection'], '/prepared/structures.parquet')
    ownership_binding = files_binding(docs['selection'], '/prepared/ownership.npz')
    verify_sources(source_root, {b['path']: b['sha256'] for b in (structures_binding, ownership_binding)})
    structures = pl.read_parquet(source_root / structures_binding['path'])
    retention = pl.read_parquet(source_root / outputs['identity_retention.parquet']['path'])
    witnesses = pl.read_parquet(source_root / outputs['exclusion_witnesses.parquet']['path']).to_dicts()
    with np.load(source_root / ownership_binding['path'], allow_pickle=False) as old, np.load(
            source_root / outputs['retained_ownership.npz']['path'], allow_pickle=False) as retained:
        rows, mapping = validate_retention(structures.to_dict(as_series=False),
            retention.to_dict(as_series=False), old['owner'], old['spectra'], dict(retained),
            np.load(source_root / outputs['b1_both_union.npy']['path'], allow_pickle=False),
            np.load(source_root / outputs['validation_both_union.npy']['path'], allow_pickle=False), witnesses)
        np.savez(destination / 'identity_mapping.npz', retained_identity_rows=rows, old_to_new=mapping)
        np.savez(destination / 'remapped_ownership.npz',
                 original_acquisition_row=retained['original_acquisition_row'],
                 original_prepared_owner=retained['original_prepared_owner'],
                 owner=mapping[retained['original_prepared_owner']],
                 spectra=retained['store_spectrum_indices'])
    structures[rows].write_parquet(destination / 'retained_structures.parquet')
    return {name: file_digest(destination / name) for name in (
        'identity_mapping.npz', 'remapped_ownership.npz', 'retained_structures.parquet')}


def assemble_packet(source_root: Path, overlay_root: Path, destination: Path, *, recipe: Path | None = None) -> dict:
    """Create a fresh source assembly and honest blocked preparation manifest.

    Small source bytes are verified; large data inputs retain historical declared
    hashes and are deliberately not rehashed by this CPU preparation operation.
    An execution packet must separately bind the missing export and recipe.
    """
    docs, measured = _parents(source_root)
    frozen = source_root / measured['source_root']
    verify_sources(frozen, measured['verified_source_sha256'])
    overlay = {p: file_digest(overlay_root / p) for p in OVERLAYS}
    production_path = overlay_root / 'docs/history/measured-alignment-production-sources-2026-10-15.json'
    if file_digest(production_path) != PRODUCTION_CONTRACT['sha256']:
        raise ValueError('reviewed production source declaration differs')
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(production_path, destination / PRODUCTION_CONTRACT['path'])
    for name in measured['verified_source_sha256']:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(frozen / name, target)
    for name in OVERLAYS:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(overlay_root / name, target)
    sources = runtime_inventory(destination, measured, overlay)
    observed = docs['observed']
    outputs = observed['audit_observation']['retention_outputs']
    selection = docs['selection']['source_files']
    def select(suffix):
        matches = [(p, h) for p, h in selection.items() if p.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError('ambiguous historical source role')
        p, h = matches[0]
        return {'path': p, 'sha256': h}
    files = {role: select(suffix) for role, suffix in (
        ('structures', '/prepared/structures.parquet'), ('calibration', '/calibration.npz'),
        ('validation', '/validation.parquet'), ('development', '/development.npy'))}
    files['ownership'] = outputs['retained_ownership.npz']
    prepared = _read(source_root, files_binding(docs['selection'], '/prepared/manifest.json'))
    metadata = 'data/corpus/spectra_store/meta.parquet'
    inputs = relocate_historical_inputs(prepared['inputs'])
    files['spectrum_metadata'] = {'path': metadata, 'sha256': inputs[metadata]}
    if recipe is not None:
        rel = recipe.resolve().relative_to(source_root.resolve()).as_posix()
        files['recipe'] = {'path': rel, 'sha256': file_digest(recipe)}
    derived = prepare_retention(source_root, docs, destination)
    missing = sorted(REQUIRED_ROLES - set(files))
    manifest = {'version': 1, 'status': 'blocked_missing_' + '_'.join(missing),
                'environment': ENVIRONMENT, 'production_contract': PRODUCTION_CONTRACT,
                'parents': {k: {'path': p, 'sha256': h} for k, (p, h) in PARENTS.items()},
                'runtime_sources': sources, 'overlays': overlay, 'data_files': files,
                'derived_retention': derived,
                'unverified_large_inputs': 'historical declared hashes only; execution verifier rehashes inputs',
                'missing_roles': missing,
                'not_authorization': True}
    (destination / 'packet.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def _verify_packet(packet: Path, expected_sha256: str, source_root: Path,
                   runtime_root: Path, *, for_export: bool) -> dict:
    """Verify complete executable input/source closure before any model/cache load.

    This deliberately rejects preparation receipts. Export provenance is bound to
    this exact assembly, checkpoint and original/retained ownership, never inferred
    from compatible array shapes. Full data hashing belongs to authorized execution.
    """
    manifest = _read(packet.parent, {'path': packet.name, 'sha256': expected_sha256})
    ready = manifest.get('status') == 'ready_for_separately_authorized_execution'
    prep = str(manifest.get('status', '')).startswith('blocked_missing_')
    if manifest.get('version') != 1 or (not for_export and not ready) or (for_export and not prep):
        raise ValueError('packet is CPU preparation only; missing paired embeddings/formula/recipe')
    if manifest.get('environment') != ENVIRONMENT:
        raise ValueError('reviewed runtime environment binding differs')
    if '.'.join(map(str, sys.version_info[:3])) != ENVIRONMENT['python']:
        raise ValueError('runtime Python version differs')
    for package, version in ENVIRONMENT['packages'].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f'runtime dependency version differs: {package}')
    expected_parents = {k: {'path': p, 'sha256': h} for k, (p, h) in PARENTS.items()}
    if manifest.get('parents') != expected_parents:
        raise ValueError('historical parent bindings differ')
    if manifest.get('production_contract') != PRODUCTION_CONTRACT:
        raise ValueError('reviewed production contract binding differs')
    production = _read(runtime_root, PRODUCTION_CONTRACT)
    docs, measured = _parents(source_root)
    verify_source_registry(source_root / PARENTS['registry'][0],
                           expected_sha256=PARENTS['registry'][1], source_root=source_root)
    selection = load_contract(source_root / PARENTS['selection'][0],
                              expected_sha256=PARENTS['selection'][1], source_root=source_root)
    verify_observed_chain(source_root, docs['observed'])
    sources = runtime_inventory(runtime_root, measured, manifest['overlays'])
    if sources != manifest['runtime_sources']:
        raise ValueError('runtime source declaration differs')
    verify_loaded_modules(runtime_root, sources)
    if set(manifest.get('derived_retention', {})) != {
            'identity_mapping.npz', 'remapped_ownership.npz', 'retained_structures.parquet'}:
        raise ValueError('explicit derived retention maps required')
    verify_sources(runtime_root, manifest['derived_retention'])
    prepared = _read(source_root, files_binding(docs['selection'], '/prepared/manifest.json'))
    inputs = relocate_historical_inputs(prepared['inputs'])
    verify_sources(source_root, inputs)
    files = manifest['data_files']
    expected_roles = REQUIRED_ROLES if not for_export else REQUIRED_ROLES - {
        'training_embeddings', 'calibration_formula', 'recipe'}
    if set(files) != expected_roles and not (for_export and set(files) == expected_roles | {'recipe'}):
        raise ValueError('complete exact training data roles required')
    verify_sources(source_root, {v['path']: v['sha256'] for v in files.values()})
    if files['spectrum_metadata'] != {'path': 'data/corpus/spectra_store/meta.parquet',
            'sha256': inputs['data/corpus/spectra_store/meta.parquet']}:
        raise ValueError('historical spectrum metadata binding differs')
    outputs = docs['observed']['audit_observation']['retention_outputs']
    if files['ownership'] != outputs['retained_ownership.npz']:
        raise ValueError('observed retained eligible ownership required')
    # Historical roles cannot be substituted with a caller-chosen compatible file.
    for role, suffix in (('structures', '/prepared/structures.parquet'),
                         ('calibration', '/calibration.npz'),
                         ('validation', '/validation.parquet'), ('development', '/development.npy')):
        if files[role] != files_binding(docs['selection'], suffix):
            raise ValueError(f'unbound historical data role: {role}')
    if not for_export:
        export = _read(source_root, manifest['embedding_provenance'])
        if (export.get('runtime_sources') != sources or export.get('data_files') !=
                {k: files[k] for k in ('structures', 'ownership', 'calibration', 'training_embeddings', 'calibration_formula')} or
                export.get('inverse_checkpoint') != {'path': 'runs/inverse/v3_frag/best.pt',
                    'sha256': '844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7'}):
            raise ValueError('paired export lineage differs')
        verify_sources(source_root, {export['inverse_checkpoint']['path']: export['inverse_checkpoint']['sha256']})
    import polars as pl
    structures = pl.read_parquet(source_root / files['structures']['path']).to_dict(as_series=False)
    retention = pl.read_parquet(source_root / outputs['identity_retention.parquet']['path']).to_dict(as_series=False)
    witnesses = pl.read_parquet(source_root / outputs['exclusion_witnesses.parquet']['path']).to_dicts()
    original_path = next(p for p in docs['selection']['source_files'] if p.endswith('/prepared/ownership.npz'))
    with np.load(source_root / original_path, allow_pickle=False) as old, np.load(
            source_root / files['ownership']['path'], allow_pickle=False) as retained:
        rows, mapping = validate_retention(structures, retention, old['owner'], old['spectra'],
            dict(retained), np.load(source_root / outputs['b1_both_union.npy']['path'], allow_pickle=False),
            np.load(source_root / outputs['validation_both_union.npy']['path'], allow_pickle=False), witnesses)
    return {**manifest, '_retained_identity_rows': rows, '_old_to_new': mapping,
            '_selection_contract': selection, '_production_contract': production}


def verify_training_packet(packet: Path, expected_sha256: str, source_root: Path,
                           runtime_root: Path) -> dict:
    """Require complete paired export lineage and all frozen inputs before training."""
    return _verify_packet(packet, expected_sha256, source_root, runtime_root, for_export=False)


def verify_export_packet(packet: Path, expected_sha256: str, source_root: Path,
                         runtime_root: Path) -> dict:
    """Verify preparation and complete frozen inverse inputs before an authorized export.

    This is a runtime guard, never permission to launch an export. It hashes all
    declared historical data inputs, including large caches; CPU assembly does not.
    """
    return _verify_packet(packet, expected_sha256, source_root, runtime_root, for_export=True)


def finalize_packet(preparation: Path, expected_sha256: str, *, source_root: Path,
                    runtime_root: Path, certificate: Path, recipe: Path, output: Path) -> dict:
    """Bind separately produced exports into a fresh execution packet, never rewrite prep.

    Full verification is deferred to runtime before model loading; this function
    checks small certificate and recipe bindings and rejects invented output roles.
    """
    prep = _read(preparation.parent, {'path': preparation.name, 'sha256': expected_sha256})
    if not str(prep.get('status', '')).startswith('blocked_missing_'):
        raise ValueError('blocked preparation receipt required')
    if prep.get('parents') != {k: {'path': p, 'sha256': h} for k, (p, h) in PARENTS.items()}:
        raise ValueError('historical preparation parents differ')
    if prep.get('production_contract') != PRODUCTION_CONTRACT:
        raise ValueError('reviewed production source binding differs')
    _read(runtime_root, PRODUCTION_CONTRACT)
    if prep.get('environment') != ENVIRONMENT:
        raise ValueError('reviewed preparation environment differs')
    if output.exists():
        raise FileExistsError(output)
    root = source_root.resolve()
    cert_rel = certificate.resolve().relative_to(root).as_posix()
    recipe_rel = recipe.resolve().relative_to(root).as_posix()
    cert_binding = {'path': cert_rel, 'sha256': file_digest(certificate)}
    cert = _read(root, cert_binding)
    _, measured = _parents(root)
    sources = runtime_inventory(runtime_root, measured, prep['overlays'])
    if cert.get('inverse_checkpoint') != {'path': 'runs/inverse/v3_frag/best.pt',
            'sha256': '844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7'}:
        raise ValueError('export inverse checkpoint lineage differs')
    if cert['runtime_sources'] != sources or prep['runtime_sources'] != sources:
        raise ValueError('export runtime source lineage differs')
    for name in ('structures', 'ownership', 'calibration'):
        if cert['data_files'][name] != prep['data_files'][name]:
            raise ValueError('export original ownership lineage differs')
    if set(cert['data_files']) != {'structures', 'ownership', 'calibration',
                                   'training_embeddings', 'calibration_formula'}:
        raise ValueError('exact paired export roles required')
    files = {**prep['data_files'], **cert['data_files'],
             'recipe': {'path': recipe_rel, 'sha256': file_digest(recipe)}}
    for name in ('training_embeddings', 'calibration_formula'):
        binding = files[name]
        verify_sources(root, {binding['path']: binding['sha256']})
    manifest = {**prep, 'status': 'ready_for_separately_authorized_execution',
                'missing_roles': [], 'data_files': files, 'embedding_provenance': cert_binding,
                'preparation_sha256': expected_sha256}
    # x mode makes accidental historical overwrite fail closed.
    with output.open('x') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')
    return manifest
