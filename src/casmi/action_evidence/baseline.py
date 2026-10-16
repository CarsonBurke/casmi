"""Exact full-fragment frozen-forward scalar baseline for action residuals.

This module can be loaded by file path under the original frozen FCP PYTHONPATH.
It exports only per-acquisition LL/support and never prepares chemistry or fits.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

CONTROL_SHA = 'f695715c16ffb4f4418a543413d385f737fd64a17d3dcd6786376e6451209dbb'
IDENTITY = ['query_id', 'metric_key', 'smiles', 'molecule_index', 'acquisition_index', 'spectrum_position']
SCHEMA = 'action-full-fragment-baseline-v1'
CHEMISTRY_FILES = {name + '.npy' for name in (
    'atom_feat', 'atom_off', 'bond_feat', 'bond_off', 'bonds', 'formula_mass', 'formula_off',
    'formulas', 'frag_cut_bonds', 'frag_cuts', 'frag_formula', 'frag_hi', 'frag_lo', 'frag_off', 'status')} | {'smiles.parquet'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def expected_rows(packet):
    """Bind occurrence positions separately from physical spectrum IDs."""
    queries = pl.read_parquet(packet / 'queries.parquet')
    candidates = pl.read_parquet(packet / 'candidates.parquet')
    molecules = pl.read_parquet(packet / 'molecules.parquet').with_row_index('molecule_index')
    if (queries['query_id'].n_unique() != len(queries) or molecules['smiles'].n_unique() != len(molecules)
            or candidates.select('query_id', 'metric_key', 'smiles').n_unique() != len(candidates)
):
        raise ValueError('ambiguous population identities')
    qmap = dict(queries.select('query_id', 'spectra').iter_rows())
    if not set(candidates['query_id']) <= set(qmap):
        raise ValueError('candidate query is absent')
    layout = candidates.join(molecules, on='smiles', how='left', validate='m:1')
    if layout['molecule_index'].null_count():
        raise ValueError('candidate exact SMILES is absent from chemistry map')
    rows = []
    for candidate in layout.iter_rows(named=True):
        for occurrence, spectrum in enumerate(qmap[candidate['query_id']]):
            rows.append({**{k: candidate[k] for k in ('query_id', 'metric_key', 'smiles', 'molecule_index')},
                         'acquisition_index': occurrence, 'spectrum_position': spectrum})
    if not rows:
        raise ValueError('empty candidate/acquisition population')
    return pl.DataFrame(rows).sort(IDENTITY), qmap


def verify_packet(packet):
    population = read(packet / 'manifest.json')
    chemistry = read(packet / 'chemistry_manifest.json')
    bindings = {str(packet / name): sha256(packet / name) for name in ('manifest.json', 'chemistry_manifest.json')}
    if chemistry['schema'] != 'action-evidence-cpu-chemistry-v1' or chemistry['population_sha256'] != bindings[str(packet / 'manifest.json')]:
        raise ValueError('chemistry population/schema differs')
    if chemistry['molecules_sha256'] != population['outputs']['molecules.parquet']:
        raise ValueError('chemistry molecule mapping differs')
    for name, expected in population['outputs'].items():
        path = packet / name
        if sha256(path) != expected:
            raise ValueError('population payload changed: ' + name)
        bindings[str(path)] = expected
    if set(chemistry['files']) != CHEMISTRY_FILES:
        raise ValueError('incomplete raw full-fragment chemistry schema')
    for name, expected in chemistry['files'].items():
        path = packet / 'molstore' / name
        if sha256(path) != expected:
            raise ValueError('chemistry payload changed: ' + name)
        bindings[str(path)] = expected
    if (packet / 'molstore/smiles.parquet').read_bytes() != (packet / 'molecules.parquet').read_bytes():
        raise ValueError('raw MolStore mapping is not exact population SMILES order')
    return population, chemistry, bindings


def source_context(packet, fcp_manifest, spectra_path):
    population, chemistry, bindings = verify_packet(packet)
    manifest = read(fcp_manifest)
    frozen = Path(manifest['fcp_source']).resolve()
    import casmi
    if Path(casmi.__file__).resolve() != frozen / 'src/casmi/__init__.py':
        raise ValueError('run under original frozen FCP PYTHONPATH')
    bindings[str(fcp_manifest)] = sha256(fcp_manifest)
    bindings[str(Path(__file__).resolve())] = sha256(__file__)
    for relative, expected in manifest['fcp_source_hashes'].items():
        path = frozen / relative
        if sha256(path) != expected:
            raise ValueError('frozen FCP source changed: ' + relative)
        bindings[str(path)] = expected
    for name, expected in chemistry['producer']['modules'].items():
        if manifest['fcp_source_hashes']['src/casmi/' + name + '.py'] != expected:
            raise ValueError('chemistry producer differs from original forward source: ' + name)
    for package, expected in manifest['runtime_versions'].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError('frozen runtime differs: ' + package)
    if chemistry['producer']['numpy'] != np.__version__:
        raise ValueError('chemistry NumPy runtime differs')
    checkpoint = Path(manifest['inputs']['control_checkpoint']['path'])
    if manifest['inputs']['control_checkpoint']['sha256'] != CONTROL_SHA or sha256(checkpoint) != CONTROL_SHA:
        raise ValueError('exact original control checkpoint required')
    bindings[str(checkpoint)] = CONTROL_SHA
    for name in ('meta.parquet', 'mz.npy', 'intensity.npy', 'peak_off.npy', 'ce.npy', 'adducts.txt'):
        path = spectra_path / name
        expected = [v for p, v in population['sources'].items() if Path(p).parent.name == 'spectra_store' and Path(p).name == name]
        if len(expected) != 1 or sha256(path) != expected[0]:
            raise ValueError('exact measured spectrum source differs: ' + name)
        bindings[str(path)] = expected[0]
    return manifest, checkpoint, bindings


class PackedAcquisitions(IterableDataset):
    """Original full MolStore/collation; explicit destination per acquisition."""
    def __init__(self, store, collator, units, costs):
        from casmi.forward.data import pack_greedy
        ends = pack_greedy(costs, collator.shape.limits())
        self.parts = [units[a:b] for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True)]
        self.store, self.collator = store, collator

    def __iter__(self):
        from casmi.forward.data import MoleculeSource
        from casmi.forward.train import collate_fitting
        info = get_worker_info()
        for index, units in enumerate(self.parts):
            if info is not None and index % info.num_workers != info.id:
                continue
            positions = np.concatenate([u[0] for u in units])
            parts = collate_fitting(self.collator, [(MoleculeSource(self.store, m), specs) for _, m, specs in units])
            for _, batch in parts:
                n = batch['n_spectra']
                batch['destination'] = positions[:n].copy()
                positions = positions[n:]
                yield batch
            if len(positions):
                raise ValueError('collation lost ordered acquisitions')



def validate_acquisitions(spectra, specs):
    from casmi.data.domains import DOMAINS
    from casmi.spectra import LIBS
    adduct = spectra.adduct_id[specs]
    if (np.any(adduct < 0) or np.any(adduct >= len(spectra.adducts))
            or np.any(np.abs(spectra.adducts.charge[adduct]) != 1)):
        raise ValueError('acquisition violates original single-charge/adduct contract')
    if (np.any(spectra.lib_id[specs] < 0) or np.any(spectra.lib_id[specs] >= len(LIBS))
            or np.any(spectra.domain_id[specs] < 0) or np.any(spectra.domain_id[specs] >= len(DOMAINS))
            or not np.isfinite(spectra.precursor_mz[specs]).all() or np.any(spectra.precursor_mz[specs] <= 0)):
        raise ValueError('acquisition violates original forward condition contract')
    # Original Collator never drops a real occurrence. Empty spectra retain its
    # original zero specLL; nonfinite outputs (e.g. invalid intensity) fail closed.


def validate_payload(frame, expected):
    if not frame.select(IDENTITY).equals(expected.select(IDENTITY)):
        raise ValueError('baseline identity/acquisition universe differs')
    valid = frame['supported'].to_numpy()
    ll = frame['spec_ll'].cast(pl.Float64).to_numpy()
    if frame['supported'].null_count() or not np.isfinite(ll[valid]).all() or not np.isnan(ll[~valid]).all():
        raise ValueError('baseline support/finite-value contract differs')


class BaselineScores:
    """Verified detached scalar lookup; exact occurrence slices, never key-only joins."""
    def __init__(self, directory, packet):
        self.directory, self.packet = Path(directory).resolve(), Path(packet).resolve()
        marker_path = self.directory / 'complete.json'
        marker_bytes = marker_path.read_bytes()
        marker_hash = hashlib.sha256(marker_bytes).hexdigest()
        complete = json.loads(marker_bytes)
        if complete.get('schema') != SCHEMA or complete['packet_sha256'] != sha256(self.packet / 'manifest.json'):
            raise ValueError('baseline belongs to another packet/schema')
        verify_packet(self.packet)
        for path, expected in complete['bindings'].items():
            if sha256(path) != expected:
                raise ValueError('baseline dependency changed: ' + path)
        if set(complete['outputs']) != {'per_acquisition.parquet'}:
            raise ValueError('unexpected baseline payload')
        for name, expected in complete['outputs'].items():
            if sha256(self.directory / name) != expected:
                raise ValueError('baseline output changed')
        frame = pl.read_parquet(self.directory / 'per_acquisition.parquet')
        expected, self.queries = expected_rows(self.packet)
        validate_payload(frame, expected)
        self.values = {(r['query_id'], r['metric_key'], r['smiles'], r['acquisition_index']):
                       (r['spec_ll'], r['supported']) for r in frame.iter_rows(named=True)}
        closure = {**complete['bindings'], **{str(self.directory / name): value for name, value in complete['outputs'].items()},
                   str(marker_path): marker_hash}
        if any(sha256(path) != value for path, value in closure.items()):
            raise ValueError('baseline dependency changed while loading')
        self.manifest_path = marker_path
        self.manifest_sha256 = marker_hash

    def lookup(self, query_id, rows, specs, acquisition_start=0):
        if list(specs) != self.queries[query_id][acquisition_start:acquisition_start + len(specs)] or acquisition_start < 0:
            raise ValueError('acquisition occurrence slice differs from exact query order')
        ll, support = np.zeros((len(rows), len(specs)), np.float32), np.zeros((len(rows), len(specs)), bool)
        for i, row in enumerate(rows):
            for j in range(len(specs)):
                value, valid = self.values[(query_id, row['metric_key'], row['smiles'], acquisition_start + j)]
                if valid:
                    ll[i, j], support[i, j] = value, True
        return ll, support



def publish_directory(staging, out):
    # mkdir is exclusive, including empty pre-existing destinations. Payload is
    # durable before completion is linked; interruption cannot certify a partial.
    out.mkdir()
    os.link(staging / 'per_acquisition.parquet', out / 'per_acquisition.parquet')
    descriptor = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
        os.link(staging / 'complete.json', out / 'complete.json')
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    descriptor = os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    (staging / 'per_acquisition.parquet').unlink()
    (staging / 'complete.json').unlink()
    staging.rmdir()


def export(packet, fcp_manifest, spectra_path, out, workers=4, entrypoint=None):
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
    from casmi.forward.data import BatchShape, Collator, item_costs
    from casmi.forward.score import load_model
    from casmi.molstore import MolStore
    from casmi.spectra import SpectrumStore

    packet, fcp_manifest, spectra_path, out = map(lambda p: Path(p).resolve(), (packet, fcp_manifest, spectra_path, out))
    if workers < 1 or out.exists():
        raise ValueError('positive workers and new output directory required')
    started = time.monotonic()
    manifest, checkpoint, bindings = source_context(packet, fcp_manifest, spectra_path)
    if any(out.is_relative_to(parent) for parent in (packet, Path(manifest['fcp_source']).resolve(), fcp_manifest.parent)):
        raise ValueError('baseline output must be outside immutable packets/source')
    if entrypoint is not None:
        bindings[str(Path(entrypoint).resolve())] = sha256(entrypoint)
    expected, _ = expected_rows(packet)
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('native CUDA BF16 required; no CPU fallback')
    store, spectra = MolStore(packet / 'molstore'), SpectrumStore(spectra_path)
    if len(store) != pl.read_parquet(packet / 'molecules.parquet').height:
        raise ValueError('raw full-fragment chemistry count differs')
    specs = expected['spectrum_position'].to_numpy()
    if specs.min() < 0 or specs.max() >= len(spectra.peak_off) - 1:
        raise ValueError('invalid acquisition source position')
    validate_acquisitions(spectra, np.unique(specs))
    model, cfg = load_model(checkpoint, torch.device('cuda'))
    model.requires_grad_(False)
    supported = store.status[expected['molecule_index'].to_numpy()] != 2
    positions = expected.with_row_index('_destination').filter(pl.Series(supported))
    units = []
    for _, group in positions.group_by('query_id', 'metric_key', 'smiles', maintain_order=True):
        for start in range(0, len(group), cfg.spectra_per_mol):
            part = group.slice(start, cfg.spectra_per_mol)
            units.append((part['_destination'].to_numpy(), int(part['molecule_index'][0]), part['spectrum_position'].to_list()))
    if not units:
        raise ValueError('no supported full-fragment candidates')
    costs = item_costs(store, np.diff(spectra.peak_off), [(m, s) for _, m, s in units], cfg.max_peaks)
    shape = BatchShape.fit(costs, cfg.pair_budget, cfg.shape_quantile, cfg.row_len, cfg.chunk_len, cfg.edges_per_peak)
    collator = Collator(spectra, shape, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    loader = DataLoader(PackedAcquisitions(store, collator, units, costs), batch_size=None,
                        num_workers=workers, pin_memory=True, prefetch_factor=4)
    forward = GraphedForward(model, compile_static(model, cfg.compile_mode), StaticBatch(shape, torch.device('cuda')), torch.bfloat16)
    ll, written = np.full(len(expected), np.nan), np.zeros(len(expected), bool)
    for batch in loader:
        destination = np.asarray(batch['destination'])
        if written[destination].any() or len(np.unique(destination)) != len(destination):
            raise ValueError('duplicate exported acquisition occurrence')
        values = forward(batch['buf'])['spec_ll'][:batch['n_spectra']].detach().double().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError('nonfinite full-fragment LL')
        ll[destination], written[destination] = values, True
    if not np.array_equal(written, supported):
        raise ValueError('incomplete supported acquisition export')
    result = expected.with_columns(pl.Series('spec_ll', ll, nan_to_null=True), pl.Series('supported', supported))
    validate_payload(result, expected)
    if any(sha256(path) != value for path, value in bindings.items()):
        raise ValueError('baseline dependency changed during inference')
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.' + out.name + '-', dir=out.parent))
    result.write_parquet(staging / 'per_acquisition.parquet')
    with (staging / 'per_acquisition.parquet').open('rb') as stream:
        os.fsync(stream.fileno())
    complete = {'schema': SCHEMA, 'packet_sha256': sha256(packet / 'manifest.json'), 'bindings': bindings,
                'checkpoint_sha256': CONTROL_SHA, 'fragment_scope': 'all raw MolStore fragments; no action 128-fragment cap',
                'aggregation': 'per ordered acquisition occurrence; caller uses the same arithmetic mean for baseline and residual',
                'shape': shape.__dict__, 'forward_config': model.cfg.__dict__, 'max_peaks': cfg.max_peaks,
                'acquisition_rows': len(result), 'supported_rows': int(supported.sum()),
                'wall_seconds': time.monotonic() - started,
                'outputs': {'per_acquisition.parquet': sha256(staging / 'per_acquisition.parquet')}}
    with (staging / 'complete.json').open('w') as stream:
        json.dump(complete, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    publish_directory(staging, out)
    return complete
