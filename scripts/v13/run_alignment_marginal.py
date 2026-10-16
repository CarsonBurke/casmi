#!/usr/bin/env python3
"""Source-bound24 C3 marginal edit-union reach; no scheduler or historical job changes."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

ARMS = ('U', 'A', 'F')
BUDGET = {'draws': 128, 'sample_batch': 128, 'beam_width': 32, 'retained': 128,
          'max_len': 162, 'relative_count': 4, 'temperature': 1.0}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def bind(path, root):
    return {'path': path.resolve().relative_to(root.resolve()).as_posix(), 'sha256': digest(path)}


def verify(root, values):
    for binding in values.values():
        if bind(root / binding['path'], root) != binding:
            raise ValueError('changed source: ' + binding['path'])


def module(path, expected, name):
    if digest(path) != expected:
        raise ValueError('bound external helper changed')
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def select_rows(rows, salt, per_pool=12):
    selected = []
    if len({r['metric_key'] for r in rows}) != len(rows):
        raise ValueError('benchmark requires unique metric identities')
    for pool in ('np', 'pub'):
        group = [r for r in rows if r['pool'] == pool and r['cls'] == 'C3']
        group.sort(key=lambda r: (hashlib.sha256((salt + r['metric_key']).encode()).hexdigest(), r['metric_key']))
        if len(group) < per_pool:
            raise ValueError('insufficient complete source population')
        for row in group[:per_pool]:
            selected.append({**row, 'source_qid': row['qid'], 'qid': len(selected),
                             'identity_namespace': 'alignment-marginal-first3-v1'})
    return selected


def acquisition_rows(rows, metadata, cfg):
    """Keep all listed spectra as lineage, select first3 eligible in original order."""
    result = []
    for row in rows:
        ids = row['spectra']
        eligible = []
        for i in ids:
            m = metadata[i]
            if m['mol_id'] != row['mol_id']:
                raise ValueError('spectrum ownership differs from metric identity')
            ok = (m['adduct_id'] is not None and m['adduct_id'] >= 0 and
                  m['n_peaks'] is not None and m['n_peaks'] >= cfg['min_peaks'] and
                  m['ppm'] is not None and math.isfinite(m['ppm']) and abs(m['ppm']) <= cfg['max_abs_ppm'] and
                  (not cfg['high_res_only'] or m['high_res']))
            if ok:
                eligible.append(i)
        result.append({**row, 'all_listed_acquisitions': ids, 'eligible_acquisitions': eligible,
                       'conditioning_acquisitions': eligible[:3], 'omitted_eligible_acquisitions': eligible[3:],
                       'supported': bool(eligible) and bool(row['eligible'])})
    return result


def aggregate(outputs, rows, acquisition_ids):
    import numpy as np

    from casmi.denovo.alignment_selection import _unit

    values = _unit(outputs)
    index = {int(v): i for i, v in enumerate(acquisition_ids)}
    means = {}
    for row in rows:
        if not row['supported']:
            continue
        value = values[[index[i] for i in row['conditioning_acquisitions']]].mean(0)
        norm = np.linalg.norm(value)
        if not norm > 0:
            raise ValueError('undefined acquisition mean')
        means[row['qid']] = value / norm
    return means


def packed_keep(packed, mask_row, selected):
    """Little-bit-order query exclusion lookup without expanding the full bank."""
    return ((packed[mask_row, selected // 8] >> (selected % 8)) & 1) == 0


def masked_shared(condition, embeddings, permitted, packed, mask_rows, helper, *, block=65536):
    """One host-bank traversal, resident-block per-query exact exclusion masks.

    This declares global permitted-block GEMV order, not byte parity with the old
    query-compacted partition. Every arm uses the SAME U-derived selected payload.
    """
    import numpy as np
    import torch

    if condition.device.type != 'cuda':
        raise ValueError('queued CUDA required')
    values = torch.full((len(condition), 4), -torch.inf, device='cuda')
    ids = torch.full((len(condition), 4), -1, device='cuda', dtype=torch.long)
    for start in range(0, len(permitted), block):
        selected = permitted[start:start + block]
        bank = torch.from_numpy(np.array(embeddings[selected], dtype=np.float32)).cuda()
        bank = torch.nn.functional.normalize(bank, dim=-1)
        for q, mask_row in enumerate(mask_rows):
            keep = packed_keep(packed, mask_row, selected)
            if not keep.any():
                continue
            local = torch.from_numpy(np.flatnonzero(keep)).cuda()
            global_rows = torch.as_tensor(selected[keep], device='cuda')
            helper._merge_rowwise(condition[q:q + 1], bank[local], global_rows,
                                  values[q:q + 1], ids[q:q + 1], 4)
    if bool((ids < 0).any()):
        raise ValueError('fewer than four permitted relatives')
    return ids.cpu().numpy(), values.cpu().numpy()


def validate_mask_bindings(benchmark, production, arrays, root, evaluation, benchmark_rows):
    corpus = production['source_roles']['corpus']
    expected_masks = {'bitorder': 'little', 'rows': 'b1.parquet order', 'columns': 'corpus.parquet order'}
    if (benchmark['masks'] != expected_masks or benchmark['n_b1'] != benchmark_rows or
            benchmark['n_corpus'] != arrays['rows'] or
            benchmark['inputs'].get(str(root / corpus['path'])) != corpus['sha256'] or
            benchmark['inputs'].get(str(root / evaluation['path'])) != evaluation['sha256'] or
            arrays['inputs']['corpus.parquet'] != corpus['sha256']):
        raise ValueError('query mask row/bit/corpus-order provenance differs from retrieval bank')
    for role, name in (('tokens', 'tokens.npy'), ('counts', 'counts.npy'), ('keys', 'keys.npy')):
        if arrays['outputs'][name] != production['source_roles'][role]['sha256']:
            raise ValueError('retrieval arrays differ from corpus-bound row order')


def prepare(args):
    import polars as pl

    config = read(args.config)
    root, out = args.source_root, args.out
    if config['budget'] != BUDGET or config['per_pool'] != 12:
        raise ValueError('reviewed24-query128draw/beam32 recipe required')
    verify(root, {k: config[k] for k in ('training_packet', 'inverse', 'io_helper', 'retrieval_helper')})
    packet = read(root / config['training_packet']['path'])
    runtime = root / config['runtime_root']
    for name, expected in packet['runtime_sources'].items():
        if digest(runtime / name) != expected:
            raise ValueError('frozen runtime changed')
    io = module(root / config['io_helper']['path'], config['io_helper']['sha256'], '_marginal_io')
    bench = root / config['benchmark']
    bm, em = read(bench / 'manifest.json'), read(bench / 'baseline.json')
    for name in ('b1.parquet', 'b1_excluded.packbits.npy'):
        if digest(bench / name) != bm['outputs'][name]:
            raise ValueError('historical benchmark changed')
    if em['benchmark_sha256'] != digest(bench / 'manifest.json') or em['products_sha256'] != digest(bench / 'baseline_products.parquet'):
        raise ValueError('historical completed edit source changed')
    if (em['code_sha256'] != packet['runtime_sources']['src/casmi/denovo/bench.py'] or
            em['edits_sha256'] != packet['runtime_sources']['src/casmi/generate/edits.py']):
        raise ValueError('historical edit producer source lineage differs')
    source_rows = pl.read_parquet(bench / 'b1.parquet').to_dicts()
    rows = select_rows(source_rows, config['selection_salt'], config['per_pool'])
    sys.path.insert(0, str(runtime / 'src'))
    from casmi.chem import metric_key
    from casmi.denovo.alignment_packet import verify_loaded_modules
    verify_loaded_modules(runtime, packet['runtime_sources'])
    if any(metric_key(r['smiles']) != r['metric_key'] for r in rows):
        raise ValueError('current frozen metric identity differs from historical benchmark')
    eval_rows = pl.read_parquet(root / config['evaluation_queries']).with_row_index('qid').to_dicts()
    by_eval = {r['qid']: r for r in eval_rows}
    for row in rows:
        source = by_eval[row['source_qid']]
        if any(row[k] != source[k] for k in ('mol_id', 'pool', 'cls', 'key', 'formula', 'spectra')):
            raise ValueError('benchmark identity/acquisition source differs')
    cfg = read(root / config['inverse_config'])
    spectrum = root / 'data/corpus/spectra_store'
    selected_spectra = [i for r in rows for i in r['spectra']]
    metadata = {r['store_index']: r for r in
        pl.read_parquet(spectrum / 'meta.parquet', columns=['mol_id', 'adduct_id', 'n_peaks', 'ppm', 'high_res'])
        .with_row_index('store_index').filter(pl.col('store_index').is_in(selected_spectra)).to_dicts()}
    rows = acquisition_rows(rows, metadata, cfg)
    # Selection is already fixed above; historical E presence does not choose cases.
    products = (pl.scan_parquet(bench / 'baseline_products.parquet')
                .filter(pl.col('qid').is_in([r['source_qid'] for r in rows]))
                .select('qid', 'metric_key').collect())
    old_reach = {r['qid']: r for r in pl.read_parquet(bench / 'baseline_reach.parquet').to_dicts()}
    for row in rows:
        keys = products.filter(pl.col('qid') == row['source_qid'])['metric_key'].drop_nulls().unique().to_list()
        row['edit_truth_present'] = row['metric_key'] in keys
        row['edit_metric_identity_count'] = len(keys)
        if row['edit_truth_present'] != old_reach[row['source_qid']]['generated']:
            raise ValueError('completed edit reach disagrees with bound products')
        row['source_mask_row'] = next(i for i, r in enumerate(source_rows) if r['qid'] == row['source_qid'])
    production = read(runtime / packet['production_contract']['path'])
    if digest(runtime / packet['production_contract']['path']) != packet['production_contract']['sha256']:
        raise ValueError('training production contract changed')
    validate_mask_bindings(bm, production, read(root / production['arrays_manifest']['path']), root,
                           bind(root / config['evaluation_queries'], root), len(source_rows))
    bindings = {k: bind(bench / n, root) for k, n in {
        'benchmark_manifest': 'manifest.json', 'benchmark_queries': 'b1.parquet',
        'edit_metadata': 'baseline.json', 'edit_products': 'baseline_products.parquet',
        'edit_reach': 'baseline_reach.parquet', 'query_masks': 'b1_excluded.packbits.npy'}.items()}
    bindings.update({k: bind(root / config[k], root) for k in ('evaluation_queries', 'checkpoints', 'inverse_config')})
    bindings.update(training_packet=config['training_packet'], inverse=config['inverse'],
                    io_helper=config['io_helper'], config=bind(args.config, root))
    # These are inference inputs; paired training embeddings are producer evidence,
    # not needlessly re-read by every short new benchmark lease.
    for role, value in production['source_roles'].items():
        if role != 'calibration':
            bindings['bank_' + role] = value
    for role in ('generator_checkpoint', 'corpus_vocab', 'arrays_manifest'):
        bindings[role] = production[role]
    historical_path = root / 'data/tmp/v13/baseline_full_v1/bindings.json'
    historical = read(historical_path)['requested']['data']
    bindings['historical_source_bindings'] = bind(historical_path, root)
    for name in ('meta.parquet', 'mz.npy', 'intensity.npy', 'peak_off.npy', 'ce.npy', 'adducts.txt'):
        item = bind(spectrum / name, root)
        if historical.get(str(spectrum / name)) != item['sha256']:
            raise ValueError('spectrum bytes differ from bound historical inverse inputs')
        bindings['spectra_' + name] = item
    checkpoints = read(root / config['checkpoints'])
    if set(checkpoints) != {'A', 'F'} or any(set(pair) != {'best', 'last'} for pair in checkpoints.values()):
        raise ValueError('exact completed A/F best/last bindings required')
    for arm, pair in checkpoints.items():
        for name, value in pair.items():
            bindings[arm + '_' + name] = value
    recipe_binding = packet['data_files']['recipe']
    bindings['training_recipe'] = recipe_binding
    bindings['selection'] = packet['parents']['selection']
    verify(root, bindings)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'source').mkdir(exist_ok=True)
    for path, name in ((Path(__file__), 'run_alignment_marginal.py'),
                       (root / config['retrieval_helper']['path'], 'generation_retrieval.py')):
        target = out / 'source' / name
        if target.exists():
            raise FileExistsError(target)
        with target.open('xb') as stream:
            stream.write(path.read_bytes())
        bindings['runner' if name.startswith('run_') else 'retrieval_helper'] = bind(target, root)
    recipe = {'version': 1, 'config': config, 'inputs': bindings, 'runtime_sources': packet['runtime_sources'],
        'production_contract': production, 'environment': packet['environment'], 'rows': rows, 'selection_sha256': canonical(rows),
        'scope': config['limitations'], 'namespace': 'alignment-marginal-first3-v1',
        'objective': 'E union retained128 truth reach, paired A-U/A-F marginal rescues and acquisition/pool costs; no inserted truths',
        'retrieval': 'shared host bank traversal; per-query packed cap/truth-exclusion mask; global-block per-query FP32 GEMV; frozen U relatives shared by all arms',
        'listed_acquisitions': sum(len(r['all_listed_acquisitions']) for r in rows),
        'conditioning_acquisitions': sum(len(r['conditioning_acquisitions']) for r in rows)}
    io.atomic_json(out / 'protocol.json', recipe)
    return {'status': 'prepared', 'protocol': bind(out / 'protocol.json', root), 'n': len(rows),
            'listed': recipe['listed_acquisitions'], 'conditioning': recipe['conditioning_acquisitions']}


def setup(args):
    recipe = read(args.out / 'protocol.json')
    if recipe['selection_sha256'] != canonical(recipe['rows']) or recipe['config']['budget'] != BUDGET:
        raise ValueError('declared selection/budget differs')
    verify(args.source_root, recipe['inputs'])
    validate_mask_bindings(read(args.source_root / recipe['inputs']['benchmark_manifest']['path']),
        recipe['production_contract'], read(args.source_root / recipe['inputs']['arrays_manifest']['path']),
        args.source_root, recipe['inputs']['evaluation_queries'], 682)
    if recipe['inputs']['runner']['sha256'] != digest(__file__):
        raise ValueError('frozen benchmark runner required')
    import importlib.metadata
    if '.'.join(map(str, sys.version_info[:3])) != recipe['environment']['python']:
        raise ValueError('frozen Python environment differs')
    for package, version in recipe['environment']['packages'].items():
        if importlib.metadata.version(package) != version:
            raise ValueError('frozen package environment differs: ' + package)
    runtime = args.source_root / recipe['config']['runtime_root']
    for path, expected in recipe['runtime_sources'].items():
        if digest(runtime / path) != expected:
            raise ValueError('frozen numerical module changed')
    sys.path.insert(0, str(runtime / 'src'))
    from casmi.denovo.alignment_packet import verify_loaded_modules
    verify_loaded_modules(runtime, recipe['runtime_sources'])
    helper = recipe['inputs']['io_helper']
    io = module(args.source_root / helper['path'], helper['sha256'], '_marginal_io')
    return recipe, runtime, io


def publish_directory(folder, writer):
    folder.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=folder.name + '.partial-', dir=folder.parent))
    writer(staging)
    if folder.exists():
        raise FileExistsError(folder)
    staging.rename(folder)


def export(args):
    import numpy as np
    import polars as pl
    import torch

    recipe, runtime, io = setup(args)
    from casmi.denovo.alignment import AlignmentConfig, MeasuredAlignment
    from casmi.denovo.alignment_context import freeze_context
    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.alignment_production import checkpoint_metadata
    from casmi.denovo.alignment_selection import SelectionContract
    from casmi.denovo.measured import formula_features
    from casmi.denovo.prepare import spectrum_conditions
    from casmi.denovo.train_alignment import paired_recipe
    from casmi.inverse.score import load_inverse
    from casmi.spectra import SpectrumStore

    destination = args.out / 'conditions'
    protocol_sha = digest(args.out / 'protocol.json')
    if destination.exists():
        existing = read(destination / 'receipt.json')
        if existing['protocol_sha256'] != protocol_sha:
            raise ValueError('existing conditions belong to another benchmark')
        verify(args.source_root, existing['outputs'])
        return {'status': 'export_already_complete'}
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('native BF16 queued CUDA required')
    inputs = recipe['inputs']
    inverse, cfg = load_inverse(args.source_root / inputs['inverse']['path'], 'cuda')
    expected_cfg = read(args.source_root / inputs['inverse_config']['path'])
    for k in ('model', 'max_peaks', 'min_peaks', 'max_abs_ppm', 'high_res_only'):
        if cfg[k] != expected_cfg[k]:
            raise ValueError('inverse numerical/eligibility configuration differs')
    rows = recipe['rows']
    acquisition_ids = np.asarray(list(dict.fromkeys(i for r in rows for i in r['eligible_acquisitions'])), dtype=np.int64)
    store = SpectrumStore((args.source_root / inputs['spectra_meta.parquet']['path']).parent)
    raw = spectrum_conditions(inverse, cfg, store, acquisition_ids).astype(np.float32)
    del inverse
    formula = formula_features([r['formula'] for r in rows])
    owner = {i: r['qid'] for r in rows for i in r['eligible_acquisitions']}
    features = formula[[owner[int(i)] for i in acquisition_ids]]
    outputs = {'U': raw}
    contract_binding = inputs['selection']
    contract = SelectionContract(read(args.source_root / contract_binding['path']), contract_binding['sha256'])
    training_recipe = read(args.source_root / inputs['training_recipe']['path'])
    for arm in ('A', 'F'):
        states = {name: torch.load(args.source_root / inputs[arm + '_' + name]['path'], map_location='cuda', weights_only=False)
                  for name in ('best', 'last')}
        cfg, _ = checkpoint_metadata(states['best'], states['last'], arm=arm,
            packet_sha256=recipe['config']['training_packet']['sha256'], contract=contract,
            recipe=paired_recipe(training_recipe, arm))
        model = MeasuredAlignment(AlignmentConfig(**cfg)).cuda().eval()
        model.load_state_dict(states['best']['model'])
        vectors, formulas = torch.from_numpy(raw).cuda(), torch.from_numpy(features).cuda()
        @torch.compile(fullgraph=True, dynamic=False)
        def adapt(ids, adapter=model, v=vectors, f=formulas):
            return adapter(v[ids], f[ids])
        indices = np.resize(np.arange(len(raw)), 512)
        with torch.no_grad():
            outputs[arm] = adapt(torch.from_numpy(indices).cuda())[:len(raw)].cpu().numpy()
        del adapt, model, states
    means = {arm: aggregate(values, rows, acquisition_ids) for arm, values in outputs.items()}
    supported = [r for r in rows if r['supported']]
    keys = np.load(args.source_root / inputs['bank_keys']['path'], mmap_mode='r')
    embeddings = np.load(args.source_root / inputs['bank_embeddings']['path'], mmap_mode='r')
    tokens = np.load(args.source_root / inputs['bank_tokens']['path'], mmap_mode='r')
    heavy = np.load(args.source_root / inputs['bank_counts']['path'], mmap_mode='r')[:, :-1]
    excluded = pl.read_parquet(args.source_root / inputs['bank_corpus']['path'], columns=['excluded'])['excluded'].to_numpy()
    packed = np.load(args.source_root / inputs['query_masks']['path'], mmap_mode='r')
    if packed.shape != (682, (len(keys) + 7) // 8) or len(embeddings) != len(keys):
        raise ValueError('original query masks and bank row alignment differ')
    permitted = np.flatnonzero(~excluded & (keys != (b'' if keys.dtype.kind == 'S' else '')))
    h = inputs['retrieval_helper']
    helper = module(args.source_root / h['path'], h['sha256'], '_marginal_retrieval')
    u = np.stack([means['U'][r['qid']] for r in supported]).astype(np.float32)
    relatives, scores = masked_shared(torch.from_numpy(u).cuda(), embeddings, permitted, packed,
        [r['source_mask_row'] for r in supported], helper)
    contexts = []
    for i, row in enumerate(supported):
        candidates = relatives[i]
        mask = packed_keep(packed, row['source_mask_row'], candidates)
        if not mask.all():
            raise ValueError('relative violates original query cap/truth exclusion')
        contexts.append({'qid': row['qid'], **freeze_context(metric_key=row['metric_key'],
            unadapted=means['U'][row['qid']], rows=candidates, scores=scores[i], keys=keys, tokens=tokens,
            embeddings=embeddings, heavy=heavy, permitted=candidates, relative_count=4)})
    verify(args.source_root, inputs)
    verify_loaded_modules(runtime, recipe['runtime_sources'])
    if digest(args.out / 'protocol.json') != protocol_sha:
        raise ValueError('protocol changed during condition export')
    def write(staging):
        np.savez(staging / 'acquisitions.npz', ids=acquisition_ids, **outputs)
        np.savez(staging / 'conditions.npz', qid=np.asarray([r['qid'] for r in supported]),
                 **{arm: np.stack([means[arm][r['qid']] for r in supported]).astype(np.float32) for arm in ARMS})
        (staging / 'contexts.json').write_text(json.dumps(contexts) + '\n')
        receipt = {'protocol_sha256': protocol_sha,
            'outputs': {p.name: {'path': (destination / p.name).relative_to(args.source_root).as_posix(),
                                 'sha256': digest(p)} for p in staging.iterdir()},
            'scope': 'new benchmark acquisition conditions and common U relatives; no decoded evidence'}
        io.atomic_json(staging / 'receipt.json', receipt)
    publish_directory(destination, write)
    return {'status': 'conditions_exported', 'supported': len(supported)}


def validate_export(recipe, conditions, contexts):
    import numpy as np

    from casmi.denovo.alignment_selection import _unit

    supported = [r for r in recipe['rows'] if r['supported']]
    qids = [r['qid'] for r in supported]
    if conditions['qid'].tolist() != qids or set(contexts) != set(qids):
        raise ValueError('new benchmark acquisition/relative population differs')
    for arm in ARMS:
        values = _unit(conditions[arm])
        if values.shape != (len(qids), 512):
            raise ValueError('new benchmark condition dimensions differ')
    for i, row in enumerate(supported):
        context = contexts[row['qid']]
        if (context['metric_key'] != row['metric_key'] or
                not np.allclose(context['unadapted'], conditions['U'][i], atol=1e-7, rtol=1e-7)):
            raise ValueError('shared relatives belong to another identity/U aggregate')


def marginal_summary(rows, outcomes):
    if set(outcomes) != {(r['qid'], a) for r in rows for a in ARMS}:
        raise ValueError('complete matched identities and all three arms required')
    for row in rows:
        for arm in ARMS:
            value = outcomes[row['qid'], arm]
            if (value['qid'] != row['qid'] or value['metric_key'] != row['metric_key'] or value['arm'] != arm or
                    type(value['truth_reach128']) is not bool or value['status'] not in ('ok', 'unsupported') or
                    ((value['status'] == 'unsupported') != (not row['supported'])) or
                    (value['status'] == 'unsupported' and value['truth_reach128'])):
                raise ValueError('new benchmark identity/arm/support readout differs')
    report = {}
    for pool in ('all', 'np', 'pub'):
        group = [r for r in rows if pool == 'all' or r['pool'] == pool]
        if not group:
            continue
        result = {'n': len(group), 'edit_hits': sum(r['edit_truth_present'] for r in group), 'arms': {}}
        for arm in ARMS:
            values = [outcomes[r['qid'], arm] for r in group]
            hits = [bool(v['truth_reach128']) for v in values]
            result['arms'][arm] = {'generated_hits': sum(hits),
                'union_hits': sum(r['edit_truth_present'] or h for r, h in zip(group, hits, strict=True)),
                'marginal_rescues': [r['metric_key'] for r, h in zip(group, hits, strict=True) if h and not r['edit_truth_present']],
                'seconds': sum(v['elapsed_seconds'] for v in values)}
        result['paired_marginal'] = {}
        for other in ('U', 'F'):
            rescues, losses = [], []
            for r in group:
                a, b = outcomes[r['qid'], 'A']['truth_reach128'], outcomes[r['qid'], other]['truth_reach128']
                if not r['edit_truth_present'] and a != b:
                    (rescues if a else losses).append(r['metric_key'])
            result['paired_marginal']['A-' + other] = {'rescues': rescues, 'losses': losses, 'net': len(rescues) - len(losses)}
        report[pool] = result
    return report


def decode(args):
    import numpy as np
    import polars as pl
    import torch

    recipe, runtime, io = setup(args)
    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.alignment_production import generator_condition
    from casmi.denovo.condition_factorial import (
        account,
        certify_caches,
        initialize_cuda,
        proposal_readout,
        selected,
    )
    from casmi.denovo.dev_generation import sampling_seed
    from casmi.denovo.evaluate import load_generator
    from casmi.denovo.sample import beam_decode, sample_decode

    started = time.monotonic()
    binding = digest(args.out / 'protocol.json')
    condition_receipt_sha = digest(args.out / 'conditions/receipt.json')
    receipt = read(args.out / 'conditions/receipt.json')
    if receipt['protocol_sha256'] != binding:
        raise ValueError('conditions belong to another new benchmark')
    verify(args.source_root, receipt['outputs'])
    with np.load(args.out / 'conditions/conditions.npz') as cache:
        conditions = dict(cache)
    contexts = {r['qid']: r for r in read(args.out / 'conditions/contexts.json')}
    validate_export(recipe, conditions, contexts)
    index = {int(q): i for i, q in enumerate(conditions['qid'])}
    outcomes, pending = {}, []
    for row in recipe['rows']:
        for arm in ARMS:
            result = io.verify_shard(args.out / 'shards' / f"{row['qid']:06d}" / arm, binding)
            if result is None:
                pending.append((row, arm))
            else:
                outcomes[row['qid'], arm] = result
    if pending:
        initialize_cuda()
        model, vocab, _ = load_generator(args.source_root / recipe['inputs']['generator_checkpoint']['path'],
            (args.source_root / recipe['inputs']['corpus_vocab']['path']).parent)
        if asdict(model.config) != recipe['production_contract']['generator_config']:
            raise ValueError('decoder configuration differs')
        for row, arm in pending:
            if time.monotonic() - started > args.session_minutes * 60:
                verify(args.source_root, recipe['inputs'])
                verify(args.source_root, receipt['outputs'])
                verify_loaded_modules(runtime, recipe['runtime_sources'])
                if (digest(args.out / 'protocol.json') != binding or
                        digest(args.out / 'conditions/receipt.json') != condition_receipt_sha):
                    raise ValueError('new benchmark protocol/conditions changed during session')
                return {'status': 'session_checkpoint', 'completed_arms': len(outcomes), 'required': len(recipe['rows']) * 3}
            start = time.monotonic()
            if not row['supported']:
                result = {'qid': row['qid'], 'metric_key': row['metric_key'], 'arm': arm,
                    'status': 'unsupported', 'truth_reach128': False, 'elapsed_seconds': 0.0}
                raw = products = None
            else:
                condition = generator_condition(embedding=conditions[arm][index[row['qid']]],
                    context=contexts[row['qid']], formula=row['formula'])
                rng = torch.Generator(device='cuda').manual_seed(sampling_seed(row['metric_key']))
                sampled = sample_decode(model, vocab, condition, row['formula'], draws=128, batch_size=128,
                    max_len=162, temperature=1.0, rng=rng)
                beamed = beam_decode(model, vocab, condition, row['formula'], width=32, max_len=162)
                if len(sampled.sequences) != 128 or any(len(ids) != 162 for d in (sampled, beamed) for ids in d.sequences):
                    raise ValueError('complete declared new benchmark budget required')
                raw = pl.concat([account(sampled, vocab, row['formula']), account(beamed, vocab, row['formula'])])
                for d in (sampled, beamed):
                    if d.select(vocab, row['formula'], 128) != selected(raw, d.method, 128):
                        raise ValueError('raw/retained selection differs')
                certify_caches(model)
                products, result = proposal_readout(raw, row['metric_key'], retained=128)
                result.update(qid=row['qid'], metric_key=row['metric_key'], arm=arm, status='ok',
                    truth_reach128=result['truth_union_rank'] is not None, elapsed_seconds=time.monotonic() - start)
            verify_loaded_modules(runtime, recipe['runtime_sources'])
            if recipe['inputs']['runner']['sha256'] != digest(__file__):
                raise ValueError('new benchmark runner changed')
            io.publish_shard(args.out / 'shards' / f"{row['qid']:06d}" / arm, binding, result, raw, products)
            outcomes[row['qid'], arm] = result
            print(json.dumps({'identity': row['metric_key'], 'arm': arm, 'completed': len(outcomes)}), flush=True)
    verify(args.source_root, recipe['inputs'])
    verify(args.source_root, receipt['outputs'])
    verify_loaded_modules(runtime, recipe['runtime_sources'])
    if (digest(args.out / 'protocol.json') != binding or
            digest(args.out / 'conditions/receipt.json') != condition_receipt_sha):
        raise ValueError('protocol changed during new benchmark decode')
    summary = {'scope': recipe['scope'], 'protocol_sha256': binding,
               'results': marginal_summary(recipe['rows'], outcomes)}
    path = args.out / 'complete.json'
    if path.exists():
        if read(path) != summary:
            raise ValueError('immutable new benchmark summary differs')
    else:
        io.atomic_json(path, summary)
    return {'status': 'complete', 'receipt': str(path), 'results': summary['results']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', type=Path)
    p.add_argument('--stage', choices=('prepare', 'export', 'decode'), required=True)
    p.add_argument('--session-minutes', type=float, default=3)
    args = p.parse_args()
    if not sys.dont_write_bytecode:
        p.error('invoke with python -B')
    if not 0 < args.session_minutes <= 4:
        p.error('finite new benchmark sessions must be at most4minutes')
    args.source_root, args.out = args.source_root.resolve(), args.out.resolve()
    args.out.relative_to(args.source_root)
    if args.stage == 'prepare':
        if args.config is None:
            p.error('prepare requires reviewed config')
        args.config = args.config.resolve()
        result = prepare(args)
    else:
        result = export(args) if args.stage == 'export' else decode(args)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
