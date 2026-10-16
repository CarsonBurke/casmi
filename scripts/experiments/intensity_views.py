"""CPU-only gate-free views and explicit matched ranker stages; root owns all scheduling.

Each acquisition produces log(mean density), using normalized I^.5 or uniform
weights. Equal-acquisition arithmetic density mean, then log, is a summary rather than a spectral likelihood.
Fresh source-bound and historical conditional input modes never mix or fall back.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

VARIANT = 'uniform_logmean_density_added_to_intensity'
APPROVED_FOLLOWUP_SHA256 = 'c857bd3fc83c198b4c82558b8e6aa757dfb180579280052ae00d8c0d1ff87a48'
FEATURES = ('intensity_density.fwd_score', 'uniform_density.fwd_score')
SYSTEMS = ('intensity_control', 'uniform_add')
RANKER_RECIPE = {'rounds': 600, 'max_neg': 2000, 'hard_neg': 500, 'hard_by': 'joint_mean',
                 'non_np_share': .22, 'num_threads': 4, 'systems': list(SYSTEMS),
                 'outer_folds': 5, 'jitter_index': 0}
PUBLIC = ('dens.npy', 'desc.npy', 'w.npy', 'cands.parquet', 'queries.parquet', 'max_peaks.txt')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    path = Path(path)
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.' + path.name + '.', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def resolve(root, path):
    path = Path(path)
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def queries(path):
    columns = ['qid', 'spectra'] if 'qid' in pl.read_parquet_schema(path) else ['spectra']
    frame = pl.read_parquet(path, columns=columns)
    return frame if 'qid' in frame.columns else frame.with_row_index('qid')


def logmean_density(density, relative_intensity, power):
    """Stable normalized density mixture; zero-intensity p0 peaks still count.

    -inf is genuine zero density. It participates without flooring, a noise gate
    or truth-dependent removal. Entire zero-density rows remain -inf explicitly.
    """
    density = np.asarray(density, dtype=np.float64)
    intensity = np.asarray(relative_intensity, dtype=np.float64)
    if density.ndim != 2 or intensity.shape != (density.shape[1],) or not intensity.size:
        raise ValueError('nonempty candidate x peak block and aligned intensity required')
    if np.isnan(density).any() or np.isposinf(density).any():
        raise ValueError('NaN/+inf density is invalid; only -inf zero support is meaningful')
    if not np.isfinite(intensity).all() or np.any(intensity < 0):
        raise ValueError('finite nonnegative intensities required')
    if power not in (0., .5):
        raise ValueError('only the prospectively fixed p0/p.5 views are allowed')
    weights = np.ones_like(intensity) if power == 0 else np.sqrt(intensity)
    if weights.sum() <= 0:
        raise ValueError('intensity view has no positive peak intensity')
    with np.errstate(divide='ignore', invalid='ignore'):
        values = density + np.log(weights / weights.sum())[None]
        maximum = values.max(axis=1)
        safe = np.where(np.isfinite(maximum), maximum, 0.)
        return safe + np.log(np.exp(values - safe[:, None]).sum(axis=1))


def summarize_acquisitions(density, relative_intensity, counts):
    """Both views use identical acquisition segmentation and equal acquisition mass."""
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1 or not counts.size or np.any(counts <= 0) or counts.sum() != density.shape[1]:
        raise ValueError('positive acquisition counts must cover every retained peak exactly')
    per_view = [[], []]
    start = 0
    for count in counts:
        end = start + count
        for view, power in enumerate((.5, 0.)):
            per_view[view].append(logmean_density(density[:, start:end], relative_intensity[start:end], power))
        start = end
    values, zero_fractions = [], []
    for view in per_view:
        per_acq = np.stack(view, axis=1)
        maximum = per_acq.max(axis=1)
        safe = np.where(np.isfinite(maximum), maximum, 0.)
        with np.errstate(divide='ignore'):
            values.append(safe + np.log(np.exp(per_acq - safe[:, None]).sum(axis=1)) - np.log(len(counts)))
        zero_fractions.append(np.isneginf(per_acq).mean(axis=1))
    values = np.stack(values, axis=1)
    diagnostics = {'zero_acquisition_fraction': np.stack(zero_fractions, axis=1),
                   'matched_peak_fraction': np.isfinite(density).mean(axis=1)}
    return values, np.isfinite(values), diagnostics


def validate_recipe(recipe):
    if (recipe.get('version') != 1 or recipe.get('variant') != VARIANT
            or recipe.get('powers') != [.5, 0.] or recipe.get('acquisition_reduction') != 'log_of_equal_acquisition_mean_density'
            or recipe.get('control_features') != [FEATURES[0]] or recipe.get('variant_adds') != [FEATURES[1]]
            or recipe.get('ranker') != RANKER_RECIPE):
        raise ValueError('recipe differs from the single prospectively fixed contrast')


def validate_layout(shortlist, candidates, query_table, peak_queries, descriptors, density_size, raw_offsets, max_peaks):
    keys = ['qid', 'ik14']
    if shortlist.select(keys).n_unique() != len(shortlist) or candidates.select(keys).n_unique() != len(candidates):
        raise ValueError('duplicate candidate keys')
    if (len(shortlist) != len(candidates)
            or shortlist.select(keys).join(candidates.select(keys), on=keys, how='anti').height):
        raise ValueError('peak candidate rows do not exactly cover the complete shortlist')
    if query_table['qid'].n_unique() != len(query_table) or peak_queries['qid'].n_unique() != len(peak_queries):
        raise ValueError('duplicate query IDs')
    if set(peak_queries['qid']) != set(shortlist['qid']):
        raise ValueError('peak-query IDs differ from candidate-query IDs')
    if not set(shortlist['qid']) <= set(query_table['qid']):
        raise ValueError('shortlist refers to unknown query IDs')
    by_qid = {row['qid']: row for row in query_table.select('qid', 'spectra').iter_rows(named=True)}
    raw_counts = np.diff(raw_offsets)
    segments = {}
    for row in peak_queries.iter_rows(named=True):
        spectra = np.asarray(by_qid[row['qid']]['spectra'], dtype=np.int64)
        if np.any(spectra < 0) or np.any(spectra >= len(raw_counts)):
            raise ValueError('acquisition ID outside exact spectrum store')
        counts = np.minimum(raw_counts[spectra], max_peaks)
        if np.any(counts <= 0) or counts.sum() != row['n_peaks']:
            raise ValueError('query acquisition segmentation does not match exported peaks')
        if row['peak_off'] < 0 or row['peak_off'] + row['n_peaks'] > len(descriptors):
            raise ValueError('query descriptor bounds invalid')
        segments[row['qid']] = counts
    layout = shortlist.with_row_index('_row').join(candidates, on=keys, how='left', validate='1:1').sort('_row')
    for row in layout.select('qid', 'peak_off', 'n_peaks').iter_rows(named=True):
        if (row['peak_off'] is None) != (row['n_peaks'] is None):
            raise ValueError('inconsistent unsupported candidate metadata')
        if row['peak_off'] is not None and (row['peak_off'] < 0 or row['n_peaks'] != segments[row['qid']].sum()
                                           or row['peak_off'] + row['n_peaks'] > density_size):
            raise ValueError('candidate peak span invalid')
    supported = layout.filter(pl.col('peak_off').is_not_null()).sort('peak_off')
    if supported.height:
        counts = supported['n_peaks'].to_numpy()
        expected = np.r_[0, np.cumsum(counts)[:-1]]
        if not np.array_equal(supported['peak_off'].to_numpy(), expected) or counts.sum() != density_size:
            raise ValueError('candidate peak spans overlap, leave gaps or fail to cover the density payload')
    elif density_size:
        raise ValueError('density payload has no supported candidates')
    return layout, segments


def input_paths(recipe, root, mode):
    spec = recipe['input_modes'][mode]
    directory = resolve(root, spec['directory'])
    result = {name: directory / name for name in PUBLIC}
    result.update({name: resolve(root, recipe[name]) for name in ('shortlist', 'queries', 'spectrum_offsets')})
    result['manifest'] = resolve(root, spec['manifest'])
    if mode == 'fresh_bound':
        result.update({name: resolve(root, spec[name]) for name in ('receipt', 'execution')})
        result['complete'] = directory / 'complete.json'
    return result


def verify_lineage(paths, mode):
    manifest = read(paths['manifest'])
    expected_offsets = Path(manifest['fcp_source']) / 'data/corpus/spectra_store/peak_off.npy'
    if paths['spectrum_offsets'].resolve() != expected_offsets.resolve():
        raise ValueError('selected acquisition offsets differ from the frozen source spectrum store')
    for role in ('shortlist', 'queries'):
        item = manifest['inputs'][role]
        if Path(item['path']).resolve() != paths[role] or digest(paths[role]) != item['sha256']:
            raise ValueError('manifest does not bind selected ' + role)
    if mode == 'cached_conditional':
        # Existing full W1 dump binds cached bytes, not historical generating weights.
        for name in ('dens.npy', 'desc.npy', 'w.npy', 'cands.parquet', 'queries.parquet', 'max_peaks.txt'):
            item = manifest['inputs'].get('v2_peak_' + name)
            if item is None or Path(item['path']).resolve() != paths[name] or digest(paths[name]) != item['sha256']:
                raise ValueError('cached manifest does not bind selected peak payload: ' + name)
        return {'decisive_source_binding': False, 'mode': mode,
                'weight_lineage': 'unproven historical cache weights; no generating completion marker'}
    execution = read(paths['execution'])
    runner = execution['runner']
    if runner['sha256'] != APPROVED_FOLLOWUP_SHA256 or digest(runner['path']) != runner['sha256']:
        raise ValueError('fresh export requires the reviewed immutable follow-up execution source')
    followup = load(runner['path'], 'intensity_frozen_followup')
    followup.verify(paths['execution'])
    complete = read(paths['complete'])
    receipt = read(paths['receipt'])
    if receipt['stage'] != 'export-v2' or receipt['packet_sha256'] != digest(paths['execution']):
        raise ValueError('fresh export receipt belongs to a different explicit stage/packet')
    execution = read(paths['execution'])
    if execution['manifest']['path'] != str(paths['manifest']) or execution['manifest']['sha256'] != digest(paths['manifest']):
        raise ValueError('fresh export manifest/execution mismatch')
    if not set(PUBLIC) <= set(complete['outputs']):
        raise ValueError('fresh export lacks required public peak payloads')
    for name, expected in complete['outputs'].items():
        path = paths['complete'].parent / name
        if expected != digest(path) or receipt['outputs'].get(str(path)) != expected:
            raise ValueError('fresh public export payload changed: ' + name)
    if receipt['outputs'].get(str(paths['complete'])) != digest(paths['complete']):
        raise ValueError('fresh export completion marker changed')
    for path, expected in complete['inputs'].items():
        if digest(path) != expected:
            raise ValueError('fresh export source/input changed: ' + path)
    required = [manifest['inputs'][name] for name in ('v2_checkpoint', 'shortlist', 'queries')]
    if any(complete['inputs'].get(item['path']) != item['sha256'] for item in required):
        raise ValueError('fresh export lacks exact checkpoint/shortlist/query binding')
    if complete['inputs'].get(str(paths['manifest'])) != digest(paths['manifest']):
        raise ValueError('fresh export did not use selected manifest')
    return {'decisive_source_binding': True, 'mode': mode, 'checkpoint': manifest['inputs']['v2_checkpoint'],
            'semantics': complete['semantics'], 'scope': 'new gate-free feature, no rehabilitation of selected historical gate approximation'}


def freeze(recipe_path, root, mode, out):
    recipe_path, root, out = Path(recipe_path).resolve(), Path(root).resolve(), Path(out).resolve()
    recipe = read(recipe_path)
    validate_recipe(recipe)
    paths = input_paths(recipe, root, mode)
    lineage = verify_lineage(paths, mode)
    if out.exists():
        raise FileExistsError('preserve existing experiment packet: ' + str(out))
    out.mkdir(parents=True)
    shutil.copyfile(__file__, out / 'intensity_views.py')
    write_new(out / 'recipe.json', recipe)
    protocol = {'version': 1, 'status': 'frozen_before_features_or_quality', 'root': str(root),
                'recipe': {'path': str(out / 'recipe.json'), 'sha256': digest(out / 'recipe.json')},
                'source': {'path': str(out / 'intensity_views.py'), 'sha256': digest(out / 'intensity_views.py')},
                'lineage': lineage,
                'inputs': {name: {'path': str(path), 'sha256': digest(path)} for name, path in paths.items()},
                'predictions': {'direction': 'uniform view may recover weak-but-diagnostic fragmentation evidence; PubChem regression is plausible',
                                'magnitude': 'no numerical MRR/LB prediction justified by the selected historical NP result'},
                'quality_execution': 'prepare-fits binds matched nested dependencies before quality; root queues each explicit fit/report stage'}
    write_new(out / 'protocol.json', protocol)
    return protocol


def verify(packet):
    packet = Path(packet).resolve()
    protocol = read(packet)
    for item in [protocol['recipe'], protocol['source'], *protocol['inputs'].values()]:
        if digest(item['path']) != item['sha256']:
            raise ValueError('frozen experiment source/input changed: ' + item['path'])
    if digest(__file__) != protocol['source']['sha256']:
        raise ValueError('builder differs from frozen source')
    recipe = read(protocol['recipe']['path'])
    validate_recipe(recipe)
    paths = {name: Path(item['path']) for name, item in protocol['inputs'].items()}
    if verify_lineage(paths, protocol['lineage']['mode']) != protocol['lineage']:
        raise ValueError('input lineage changed')
    return protocol, recipe, paths


def build(packet):
    started = time.monotonic()
    packet = Path(packet).resolve()
    protocol, recipe, paths = verify(packet)
    out = packet.parent
    final = out / 'features'
    if final.exists():
        completion = read(final / 'complete.json')
        if completion['protocol_sha256'] != digest(packet) or completion['lineage'] != protocol['lineage']:
            raise ValueError('completed features belong to another protocol/source')
        for name, expected in completion['outputs'].items():
            if digest(final / name) != expected:
                raise ValueError('completed feature payload changed: ' + name)
        return read(final / 'coverage.json')
    shortlist = pl.read_parquet(paths['shortlist'])
    q = queries(paths['queries'])
    if len(shortlist) != recipe['expected_candidate_rows'] or len(q) != recipe['expected_queries']:
        raise ValueError('candidate/query denominator differs from frozen protocol')
    candidates, peak_queries = pl.read_parquet(paths['cands.parquet']), pl.read_parquet(paths['queries.parquet'])
    density = np.load(paths['dens.npy'], mmap_mode='r')
    desc = np.load(paths['desc.npy'], mmap_mode='r')
    if desc.ndim != 2 or desc.shape[1] != 4 or int(paths['max_peaks.txt'].read_text()) != recipe['max_peaks']:
        raise ValueError('peak descriptor/cap schema mismatch')
    layout, segments = validate_layout(shortlist, candidates, q, peak_queries, desc, density.size,
                                        np.load(paths['spectrum_offsets'], mmap_mode='r'), recipe['max_peaks'])
    query_map = {r['qid']: r for r in peak_queries.iter_rows(named=True)}
    values = np.full((len(layout), 2), np.nan, np.float64)
    status = np.zeros(len(layout), dtype=np.uint8)
    maximum_cells = 0
    zero_acq = np.full((len(layout), 2), np.nan)
    matched_peaks = np.full(len(layout), np.nan)
    for (qid,), group in layout.group_by('qid', maintain_order=True):
        row = query_map[qid]
        intensity = np.asarray(desc[row['peak_off']:row['peak_off'] + row['n_peaks'], 2], dtype=np.float64)
        supported = group.filter(pl.col('peak_off').is_not_null())
        if supported.is_empty():
            continue
        offsets = supported['peak_off'].to_numpy()
        cells = offsets[:, None] + np.arange(row['n_peaks'])[None]
        maximum_cells = max(maximum_cells, cells.size)
        block = np.asarray(density[cells], dtype=np.float64)
        scores, valid, diagnostics = summarize_acquisitions(block, intensity, segments[qid])
        indices = supported['_row'].to_numpy()
        values[indices] = np.where(valid, scores, np.nan)
        zero_acq[indices] = diagnostics['zero_acquisition_fraction']
        matched_peaks[indices] = diagnostics['matched_peak_fraction']
        status[indices] = np.select([valid.all(axis=1), ~valid.any(axis=1), ~valid[:, 0]],
                                    [1, 2, 3], default=4)
    result = shortlist.select('qid', 'ik14').with_columns(
        *[pl.Series(name, values[:, i], nan_to_null=True) for i, name in enumerate(FEATURES)],
        pl.Series('density_view_status', status).replace_strict(
            {0: 'unsupported_structure', 1: 'supported', 2: 'zero_both_density',
             3: 'zero_intensity_density', 4: 'zero_uniform_density'}, return_dtype=pl.String))
    staging = Path(tempfile.mkdtemp(prefix='.features-', dir=out))
    result.write_parquet(staging / 'features.parquet')
    with (staging / 'features.parquet').open('rb') as stream:
        os.fsync(stream.fileno())
    coverage = {'candidate_rows': len(result), 'evaluation_queries': len(q),
                'shortlist_queries': shortlist['qid'].n_unique(),
                'query_ids_without_shortlist': q.select('qid').join(shortlist.select('qid').unique(), on='qid', how='anti')['qid'].to_list(),
                'statuses': result.group_by('density_view_status').len().sort('density_view_status').to_dicts(),
                'peak_cells': int(density.size), 'maximum_candidate_peak_block': maximum_cells,
                'matched_peak_fraction_mean': float(np.nanmean(matched_peaks)),
                'zero_acquisition_fraction_mean': dict(zip(FEATURES, map(float, np.nanmean(zero_acq, axis=0)), strict=True)),
                'diagnostic_support_fields_are_not_ranker_features': True,
                'input_mode': protocol['lineage']['mode'], 'decisive_source_binding': protocol['lineage']['decisive_source_binding'],
                'no_quality_labels_or_outcomes_used': True, 'wall_seconds': time.monotonic() - started}
    write_new(staging / 'coverage.json', coverage)
    verify(packet)
    write_new(staging / 'complete.json', {'protocol_sha256': digest(packet), 'lineage': protocol['lineage'],
                                        'outputs': {name: digest(staging / name) for name in ('features.parquet', 'coverage.json')},
                                        'scope': 'CPU feature preparation only; no fits, metrics or adoption'})
    publish_directory(staging, final)
    return coverage


def publish_directory(staging, final):
    if final.exists():
        raise FileExistsError('preserve published artifact directory: ' + str(final))
    os.rename(staging, final)
    directory = os.open(final.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_outputs(directory, expected_context):
    marker = read(directory / 'complete.json')
    if marker['context'] != expected_context:
        raise ValueError('published result belongs to another frozen context')
    for name, expected in marker['outputs'].items():
        if digest(directory / name) != expected:
            raise ValueError('published result changed: ' + str(directory / name))
    return marker


def verify_stage_receipt(path, execution):
    receipt = read(path)
    if receipt['packet_sha256'] != digest(execution) or receipt['stage'] != Path(path).stem:
        raise ValueError('FCP prerequisite receipt has another source-bound stage')
    for name, expected in receipt['outputs'].items():
        if digest(name) != expected:
            raise ValueError('FCP prerequisite output changed: ' + name)
    return receipt


def prepare_fits(packet):
    packet = Path(packet).resolve()
    protocol, recipe, paths = verify(packet)
    if not protocol['lineage']['decisive_source_binding']:
        raise ValueError('cached_conditional preparation cannot authorize decisive matched fits')
    out = packet.parent
    features = out / 'features'
    completion = read(features / 'complete.json')
    if completion['protocol_sha256'] != digest(packet) or completion['lineage'] != protocol['lineage']:
        raise ValueError('features do not bind the prospectively frozen input')
    for name, expected in completion['outputs'].items():
        if digest(features / name) != expected:
            raise ValueError('prepared feature payload changed: ' + name)
    manifest = read(paths['manifest'])
    fcp_out = Path(manifest['out'])
    coordinator = load(fcp_out / 'executor/coordinator.py', 'intensity_fit_coordinator')
    coordinator.verify(manifest)
    prerequisites = [fcp_out / 'receipts/readout-v2-predict.json']
    exclusions = [(f,) for f in range(5)] + [(f, g) for f in range(5) for g in range(f + 1, 5)]
    prerequisites += [fcp_out / ('receipts/readout-v2-exclude-' + '-'.join(map(str, ex)) + '.json') for ex in exclusions]
    bound = {str(features / 'complete.json'): digest(features / 'complete.json')}
    for name in completion['outputs']:
        bound[str(features / name)] = digest(features / name)
    for path in prerequisites:
        receipt = verify_stage_receipt(path, paths['execution'])
        bound[str(path)] = digest(path)
        bound.update(receipt['outputs'])
    # The per-outer nested tables, not historical pretrained readouts, provide
    # both train and evaluation scores under the original second-order exclusion.
    required = {str(fcp_out / 'readouts/v2' / f'outer{outer}.parquet') for outer in range(5)}
    if not required <= bound.keys():
        raise ValueError('nested prediction receipt omits complete five-outer readouts')
    fit_protocol = {'version': 1, 'feature_protocol': {'path': str(packet), 'sha256': digest(packet)},
                    'inputs': bound, 'ranker': recipe['ranker'],
                    'source': protocol['source'],
                    'scope': 'one matched deterministic intensity-control versus uniform-added comparison, five fixed outer folds; no jitter sweep',
                    'limitations': ['fresh matched W1 readout differs from exact submitted W1',
                                    'historical upstream stage1/guided-list dependence',
                                    'selected neural checkpoint and historically inspected outer population',
                                    'query bootstrap excludes neural/ranker fitting uncertainty',
                                    'feature_fraction=.8 couples added columns to shared-column sampling; not isolated causal attribution']}
    target = out / 'fit_protocol.json'
    if target.exists():
        if read(target) != json.loads(json.dumps(fit_protocol, allow_nan=False)):
            raise ValueError('existing fit protocol differs; preserve it')
    else:
        write_new(target, fit_protocol)
    return fit_protocol


def verify_fits(fit_packet):
    fit_packet = Path(fit_packet).resolve()
    fit_protocol = read(fit_packet)
    feature = fit_protocol['feature_protocol']
    if digest(feature['path']) != feature['sha256'] or fit_protocol['ranker'] != RANKER_RECIPE:
        raise ValueError('fit recipe/feature protocol differs from prospective contrast')
    protocol, recipe, paths = verify(feature['path'])
    if not protocol['lineage']['decisive_source_binding'] or fit_protocol['source'] != protocol['source']:
        raise ValueError('decisive fits require the exact fresh source-bound feature preparation')
    for name, expected in fit_protocol['inputs'].items():
        if digest(name) != expected:
            raise ValueError('fit dependency changed: ' + name)
    manifest = read(paths['manifest'])
    coordinator = load(Path(manifest['out']) / 'executor/coordinator.py', 'intensity_rank_coordinator')
    coordinator.verify(manifest)
    return fit_protocol, protocol, recipe, paths, manifest


def feature_join(candidates, features, system):
    if system not in SYSTEMS:
        raise ValueError('unknown single-contrast system')
    keys = ['qid', 'ik14']
    selected = FEATURES[:1] if system == 'intensity_control' else FEATURES
    if features.select(keys).n_unique() != len(features) or candidates.select(keys).n_unique() != len(candidates):
        raise ValueError('candidate/feature keys must be unique')
    if len(features) != len(candidates) or candidates.select(keys).join(features.select(keys), on=keys, how='anti').height:
        raise ValueError('feature join must preserve the complete matched candidate universe')
    before = candidates.select(keys)
    joined = candidates.join(features.select(*keys, *selected), on=keys, how='left', validate='1:1', maintain_order='left')
    if not before.equals(joined.select(keys)):
        raise ValueError('feature join changed candidate row order')
    return joined


def frozen_rank_source(manifest):
    import sys
    source = Path(manifest['rank_source']).resolve() / 'src'
    sys.path.insert(0, str(source))
    import casmi
    if Path(casmi.__file__).resolve().parents[1] != source:
        raise ValueError('rank execution imported another casmi source')


def fit(fit_packet, system, outer):
    started = time.monotonic()
    fit_packet = Path(fit_packet).resolve()
    fit_protocol, _, _, paths, manifest = verify_fits(fit_packet)
    if system not in SYSTEMS or outer not in range(5):
        raise ValueError('explicit system and outer0..4 required')
    frozen_rank_source(manifest)
    from casmi import rank
    from casmi.eval.report import truth_popularity
    from casmi.queries import read_queries
    source = Path(manifest['out'])
    worker = load(source / 'executor/transfer_rank.py', 'intensity_frozen_rank_worker')
    context = {'fit_protocol_sha256': digest(fit_packet), 'system': system, 'outer': outer}
    final = fit_packet.parent / 'fits' / system / f'outer{outer}'
    if final.exists():
        return verify_outputs(final, context)
    inputs = manifest['inputs']
    full, short = rank.stage2_shortlist(Path(inputs['pool']['path']), Path(inputs['stage1']['path']), 500)
    rows = np.flatnonzero(short)
    candidates = rank.read_pool(Path(inputs['pool']['path']), rows=rows)
    target = pl.read_parquet(paths['shortlist']).select(rank.KEYS).sort(rank.KEYS)
    if not candidates.select(rank.KEYS).equals(target):
        raise ValueError('actual ranker candidate universe differs from frozen full rows')
    for name in ('inverse', 'library', 'analogs'):
        candidates = rank.aligned(candidates, rank.load_scores(inputs[name]['path'], full.select(rank.KEYS), rows))
    score = pl.read_parquet(manifest['evidence']['v2']['scores']).join(
        pl.read_parquet(source / 'readouts/v2' / f'outer{outer}.parquet'), on=rank.KEYS, how='left')
    candidates = rank.aligned(candidates, rank.named_scores(score, None))
    feature_path = fit_packet.parent / 'features/features.parquet'
    candidates = feature_join(candidates, pl.read_parquet(feature_path), system)
    mapping = pl.read_parquet(source / 'folds.parquet')
    lookup = dict(mapping.select('qid', 'fold').iter_rows())
    fixed = np.array([lookup[int(q)] for q in candidates['qid'].unique().sort()])
    oof, cleared, booster = worker.fit_outer(rank, candidates, read_queries(Path(inputs['queries']['path'])),
        fixed, outer, truth_popularity(full), rounds=RANKER_RECIPE['rounds'], max_neg=RANKER_RECIPE['max_neg'],
        non_np_share=RANKER_RECIPE['non_np_share'], hard_neg=RANKER_RECIPE['hard_neg'],
        hard_by=RANKER_RECIPE['hard_by'], params={'num_threads': RANKER_RECIPE['num_threads']})
    outer_qids = mapping.filter(pl.col('fold') == outer)['qid'].to_list()
    ranked = worker.merge_outer(rank, full, short, oof, cleared, outer_qids)
    default = worker.exact_query_metrics(ranked, 'rank_score', 'default')
    non_np = worker.exact_query_metrics(ranked, 'rank_score_non_np', 'non_np')
    rr = mapping.filter(pl.col('fold') == outer).join(default, on='qid', how='left').join(non_np, on='qid', how='left')
    rr = rr.with_columns(pl.col('rr_default', 'rr_non_np', 'top1_default', 'top1_non_np').fill_null(0.))
    rr = rr.with_columns((.78 * pl.col('rr_default') + .22 * pl.col('rr_non_np')).alias('rr'))
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.outer' + str(outer) + '-', dir=final.parent))
    ranked.select('qid', 'ik14', 'is_true', 'rank_score', 'rank_score_non_np').write_parquet(staging / 'ranked.parquet')
    rr.write_parquet(staging / 'rr.parquet')
    booster.save_model(staging / 'booster.txt')
    verify_fits(fit_packet)
    for name in ('ranked.parquet', 'rr.parquet', 'booster.txt'):
        with (staging / name).open('rb') as stream:
            os.fsync(stream.fileno())
    write_new(staging / 'complete.json', {'context': context, 'wall_seconds': time.monotonic() - started,
        'feature_columns': list(FEATURES[:1] if system == 'intensity_control' else FEATURES),
        'outputs': {name: digest(staging / name) for name in ('ranked.parquet', 'rr.parquet', 'booster.txt')}})
    publish_directory(staging, final)
    return read(final / 'complete.json')


def quality_report(fit_packet):
    fit_packet = Path(fit_packet).resolve()
    _, _, _, _, manifest = verify_fits(fit_packet)
    frozen_rank_source(manifest)
    from casmi.eval.report import query_weights, truth_popularity
    from casmi.queries import read_queries
    frozen = load(Path(manifest['out']) / 'executor/transfer_report.py', 'intensity_frozen_report')
    frozen.SYSTEMS, frozen.CONTRASTS = SYSTEMS, (('uniform_add', 'intensity_control'),)
    inputs = manifest['inputs']
    mapping = pl.read_parquet(Path(manifest['out']) / 'folds.parquet')
    q = read_queries(Path(inputs['queries']['path']))
    truth = (pl.scan_parquet(inputs['pool']['path']).filter(pl.col('is_true'))
             .select('qid', 'is_true', 'pc_literature', 'pc_patents', 'pc_synonyms').collect())
    population = q.select('qid', 'pool', 'cls').join(mapping.select('qid', 'metric_key'), on='qid').join(
        query_weights(q, truth_popularity(truth)), on='qid')
    outer = pl.read_parquet(inputs['outer']['path']).select('qid')
    target = frozen.subset_weights(population, outer)
    columns, payloads = [], {}
    for system in SYSTEMS:
        parts = []
        for fold in range(5):
            directory = fit_packet.parent / 'fits' / system / f'outer{fold}'
            context = {'fit_protocol_sha256': digest(fit_packet), 'system': system, 'outer': fold}
            marker = verify_outputs(directory, context)
            payloads[str(directory / 'complete.json')] = digest(directory / 'complete.json')
            frame = pl.read_parquet(directory / 'rr.parquet')
            expected = mapping.filter(pl.col('fold') == fold)['qid']
            if frame['qid'].n_unique() != len(frame) or set(frame['qid']) != set(expected):
                raise ValueError('RR partition lost full query denominator')
            if not np.isfinite(frame.select('rr', 'rr_default', 'rr_non_np').to_numpy()).all():
                raise ValueError('RR partition is nonfinite')
            parts.append(frame.select('qid', 'rr'))
        columns.append(target.select('qid').join(pl.concat(parts), on='qid').sort('qid')['rr'].to_numpy())
    target = target.sort('qid')
    values = np.stack(columns, axis=1)
    summaries = {'outer': frozen.paired_summary(target, values)}
    for label in ('np', 'pub', 'C1', 'C2', 'C3'):
        selected = target['pool'].to_numpy() == label if label in ('np', 'pub') else target['cls'].to_numpy() == label
        subset = target.filter(pl.Series(selected))
        subset = subset.with_columns(pl.col('w') / pl.col('w').sum())
        summaries[label] = frozen.paired_summary(subset, values[selected])
    result = {'fit_protocol_sha256': digest(fit_packet), 'summaries': summaries, 'partition_markers': payloads,
              'scope': 'one prospective conditional frozen-list matched contrast; not a replication of the historical selected NP gain',
              'uncertainty': 'query bootstrap conditional on one deterministic fit recipe; no neural/ranker fit uncertainty',
              'feature_sampling_caveat': 'frozen feature_fraction=.8 means adding uniform view can alter sampled shared columns; practical engineering contrast, not isolated causal evidence',
              'density_unsupported': 'null added features preserve incumbent ranker evidence; no automatic zeroing of candidate scores',
              'adoption': 'not automatic; inspect Pub/NP and C1/C2/C3 regressions, source scope and complete-system deployment evidence'}
    final = fit_packet.parent / 'quality_report'
    if final.exists():
        marker = verify_outputs(final, {'fit_protocol_sha256': digest(fit_packet)})
        if read(final / 'report.json') != json.loads(json.dumps(result, allow_nan=False)):
            raise ValueError('published quality report differs from deterministic recomputation')
        return marker
    staging = Path(tempfile.mkdtemp(prefix='.quality-report-', dir=final.parent))
    write_new(staging / 'report.json', result)
    verify_fits(fit_packet)
    write_new(staging / 'complete.json', {'context': {'fit_protocol_sha256': digest(fit_packet)},
                                        'outputs': {'report.json': digest(staging / 'report.json')}})
    publish_directory(staging, final)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--recipe', type=Path)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--input-mode', choices=('fresh_bound', 'cached_conditional'), default='fresh_bound')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--build', type=Path, metavar='PROTOCOL_JSON')
    parser.add_argument('--prepare-fits', type=Path, metavar='PROTOCOL_JSON')
    parser.add_argument('--fit', type=Path, metavar='FIT_PROTOCOL_JSON')
    parser.add_argument('--report', type=Path, metavar='FIT_PROTOCOL_JSON')
    parser.add_argument('--system', choices=SYSTEMS)
    parser.add_argument('--outer', type=int, choices=range(5))
    args = parser.parse_args()
    modes = sum(bool(x) for x in (args.freeze, args.build, args.prepare_fits, args.fit, args.report))
    if modes != 1:
        parser.error('choose exactly one freeze/build/prepare-fits/fit/report mode')
    if args.freeze and args.recipe and args.out:
        value = freeze(args.recipe, args.root, args.input_mode, args.out)
    elif args.build:
        value = build(args.build)
    elif args.prepare_fits:
        value = prepare_fits(args.prepare_fits)
    elif args.fit and args.system and args.outer is not None:
        value = fit(args.fit, args.system, args.outer)
    elif args.report:
        value = quality_report(args.report)
    else:
        parser.error('freeze needs --recipe/--out; fit needs --system/--outer; other modes take their protocol path')
    print(json.dumps(value, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
