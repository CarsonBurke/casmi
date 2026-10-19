#!/usr/bin/env python3
"""Pure CPU, source-bound plan for a frozen-decoder spectral connector trial.

No inverse embeddings are loaded. This planner neither fits nor runs a model.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SCHEMA = 'spectral-connector-plan-v1'
NAMESPACE = 'casmi-spectral-connector-c1-20261019-v1'
COUNTS = {'train': 1024, 'development': 128, 'selection': 128, 'evaluation': 128}
RUNTIME = 'data/tmp/alignment_cpu_readiness_20261015/packet_v3'
PREPARED = 'data/tmp/intellectual_execution_20261012/measured_alignment_v1/prepared'
RETAINED = 'data/tmp/holistic_directions_20261015/spelling/pruning/observed_max_v1'
PARENT = 'data/tmp/serialization_oracle_readiness_20261017_v1/request.json'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def order(label, *values):
    return digest([NAMESPACE, label, *values])


def role_for(key, original_development):
    if original_development:
        return 'evaluation'
    bucket = int(order('role', key), 16) % 10
    return 'train' if bucket < 8 else 'development' if bucket == 8 else 'selection'


def collision_energy_class(values):
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (6,) or np.isinf(values).any() or not np.isfinite(values).any():
        raise ValueError('six CE slots with at least one finite value required')
    # Preserve finite values, order, and missingness exactly; no coarse CE bins.
    return [float(v) if np.isfinite(v) else None for v in values]


def retained_peaks(mz, intensity, max_peaks=128):
    """Exact frozen SpectrumStore.peaks + spectrum_peaks(drop=None) arithmetic."""
    mz, intensity = np.asarray(mz), np.asarray(intensity)
    if (mz.ndim != 1 or intensity.shape != mz.shape or not np.isfinite(mz).all()
            or not np.isfinite(intensity).all() or np.any(intensity < 0)
            or not len(mz) or intensity.max() <= 0):
        raise ValueError('finite nonnegative nonempty peaks with positive base peak required')
    if len(mz) > max_peaks:
        keep = np.sort(np.argpartition(-intensity, max_peaks)[:max_peaks])
        mz, intensity = mz[keep], intensity[keep]
    return np.asarray(mz, np.float64), np.sqrt(intensity / intensity.max()).astype(np.float32)


def acquisition_class(row):
    return [row[name] for name in ('lib', 'adduct', 'mode', 'domain', 'high_res')] + [
        row['ce_class'], row['actual_peak_count']]


def compact_sequence(sequence, helper):
    return {name: copy.deepcopy(sequence[name]) for name in ('tokens', 'tokens_sha256', 'active_predictions')} | {
        'contract_sha256': helper.digest(sequence)}


def expand_sequence(graph, spelling_index, vocabulary, helper, max_len=162):
    """Reconstruct and verify one full frozen contract, without retaining padded schedules."""
    compact = graph['sequences'][spelling_index]['sequence']
    if set(compact) != {'tokens', 'tokens_sha256', 'active_predictions', 'contract_sha256'}:
        raise ValueError('exact compact sequence fields required')
    sequence = helper.sequence_contract(compact['tokens'], vocabulary, graph['heavy'], max_len=max_len)
    if (helper.digest(sequence) != compact['contract_sha256']
            or sequence['tokens_sha256'] != compact['tokens_sha256']
            or sequence['active_predictions'] != compact['active_predictions']
            or sequence['tokens'] != compact['tokens']):
        raise ValueError('compact sequence differs from frozen token/heavy/EOS contract')
    return sequence


def protocol():
    return {'schema': SCHEMA, 'namespace': NAMESPACE, 'counts': COUNTS,
        'execution_authorized': False, 'epochs': 12,
        'held_views': ['U', 'direct_genuine', 'direct_swap', 'pooled_genuine', 'pooled_swap'],
        'training': {'loss': 'unconstrained token-mean cross-entropy, frozen decoder', 'batch': 64,
            'optimizer': 'fused AdamW', 'learning_rate': 0.0003, 'weight_decay': 0.01,
            'steps_per_arm': 192, 'input_normalizers': 'none learned',
            'selection': 'After each epoch1..12 compute mean_over128identities(mean_over4aliases(-sum raw tokenLL through firstEOS / active_predictions)); choose minimum, ties earliest. Unconstrained and token-normalized; distinct from finite-support constrained-sumLL margin.',
            'batch_order': 'Plan training role qids in fixed order,64 perbatch, variable token width=maxactivepredictions in batch; no epoch reshuffle',
            'development': 'end-only diagnostics, never choose weights'},
        'prospective_forecast': {'scope': 'Subjective conditional forecast, finalized before GPU after CPU qualification',
            'direct_genuine_minus_pooled_genuine_mean_evaluation_finite_margin_ge': 1.0,
            'direct_genuine_minus_pooled_genuine_positive_queries_ge': 72,
            'direct_genuine_minus_direct_swap_mean_evaluation_finite_margin_ge': 1.0, 'gate': 'ALL',
            'margin': 'K4logmeanexp of first-EOS constrained sumLL truth minus maximum declared wrong identity K4logmeanexp; no length normalization',
            'pooled_control': 'genuine/swap exact feature invariance expected; report numerical score differences'},
        'budget': {'aggregate_seconds': 1800, 'CPU_preparation_seconds': 300, 'GPU_study_seconds': 1500,
            'GPU_external_group_guard_seconds': 1490, 'max_attempts_each': 1, 'priority': 0,
            'max_parallel_runs': 1, 'startup_failures_count': True, 'retry_or_budget_reset': False},
        'role_assignment': 'OriginaldevelopmentTrue reserved entirely for evaluation. OriginalFalse SHA(namespace,role,key) modulo10:0..7 train,8 development,9 selection.',
        'selection': 'One acquisition per identity, SHA order before model features/scores; lazy graphK4 source eligibility before targets/pairs, memoized rejections. Held roles use64 mutual same-formula wrong-identity pairs per128queries; donors within role. No replacements/downsize after outcomes.',
        'pair_order': 'SHA(namespace,pair_group,role,class_digest) group order; SHA(namespace,pair_member,role,class_digest,key) member order; take first unused graph-qualified members in mutual pairs; each identity uses SHA-first acquisition in its matching class.',
        'matching': 'Exact library/adduct/mode/domain/high_res/finiteCEvector-and-missingness/actual top128peakcount; CE has >=1finite slot.',
        'decoder_exposure': 'No selected target metric key occurs in ANY decoder-gradient-eligible corpus row: ~(corpus.excluded|bench.train_excluded)&nonemptykey. This is eligibility absence, not sampled-history evidence.',
        'inverse_exposure': 'Conditional C1: frozen inverse-pretrained permitted pool; no claim of clean upstream-unseen identities.',
        'rivals': 'Truth once, mutual donor once, up to7 lexicographically smallest other graphK4-qualified full-formula peers from full clean retained pool, each once. At most8wrong; variable counts. Graph-prior-only support selection, no model scores. Peers may cross target roles and are never training targets by virtue of rival membership.',
        'serialized_contract': 'Persequence tokens,tokenSHA,active_predictions,fullcontractSHA only; expand using frozen helper.sequence_contract(tokens,vocabulary,graphheavy,max_len162) and verify fullcontractSHA before consumption. Never cache full padded schedules for entire support.',
        'serialization': 'Canonical+3 fixed unique legal graph spellings, K4 for truth/every rival, frozen vocabulary/heavy schedule/max162; training cycles (SHA(namespace,spelling_phase,key)+epoch) modulo4 across12completeepochs, each spelling3visits.',
        'scope': 'Identity-disjoint target roles; held targets absent decoder eligibility and validation900; previous24 inspected truths excluded everywhere. This is a local conditional feasibility trial, not competition/C3 or upstream generalization.'}


def choose_rows(identities, acquisitions, forbidden_keys, validation_keys, inspected_keys, counts=None, is_graph_eligible=None):
    """Select deterministic target acquisitions and within-role mutual donors, before features."""
    counts = COUNTS if counts is None else counts
    if is_graph_eligible is None:
        def is_graph_eligible(_key):
            return True
    keys = [row['metric_key'] for row in identities]
    if len(keys) != len(set(keys)):
        raise ValueError('one original identity row per metric key required')
    clean = {r['metric_key']: copy.deepcopy(r) for r in identities
             if r['metric_key'] not in forbidden_keys and r['metric_key'] not in inspected_keys
             and r['metric_key'] not in validation_keys}
    for key, row in clean.items():
        row['role'] = role_for(key, row['original_development'])
    by_role = defaultdict(list)
    seen_acquisitions = set()
    for acquisition in acquisitions:
        sid = acquisition['spectrum_id']
        if sid in seen_acquisitions:
            raise ValueError('unique retained acquisition rows required')
        seen_acquisitions.add(sid)
        identity = clean.get(acquisition['metric_key'])
        if identity is None:
            continue
        if identity['mol_id'] != acquisition['mol_id']:
            raise ValueError('original prepared owner / spectrum mol_id mismatch')
        role = identity['role']
        if role != 'train' and identity['metric_key'] in validation_keys:
            continue
        if (acquisition['actual_peak_count'] < 1 or acquisition['actual_peak_count'] > 128
                or len(acquisition['ce_class']) != 6 or not any(v is not None for v in acquisition['ce_class'])
                or any(v is not None and not math.isfinite(v) for v in acquisition['ce_class'])):
            raise ValueError('actual peakcount and finite CE-class required')
        by_role[role].append((identity, acquisition))
    selected = {}
    for role, count in counts.items():
        rows = by_role[role]
        if role == 'train':
            rows.sort(key=lambda pair: order('acquisition', pair[0]['metric_key'], pair[1]['spectrum_id']))
            chosen = {}
            for identity, acquisition in rows:
                key = identity['metric_key']
                if key not in chosen and is_graph_eligible(key):
                    chosen[key] = (identity, acquisition, None)
                    if len(chosen) == count:
                        break
            selected[role] = list(chosen.values())
        else:
            if count % 2:
                raise ValueError('even held target count required for mutual donors')
            groups = defaultdict(list)
            for identity, acquisition in rows:
                group = digest([identity['formula'], acquisition_class(acquisition)])
                groups[group].append((identity, acquisition))
            # Group and member order is frozen independently of scores. Only inspect graph
            # eligibility while advancing toward the required64 pairs; no full-pool K4 pass.
            chosen, used = [], set()
            for group, members in sorted(groups.items(), key=lambda item: order('pair_group', role, item[0])):
                representatives = {}
                for identity, acquisition in sorted(members, key=lambda p: order('acquisition', p[0]['metric_key'], p[1]['spectrum_id'])):
                    representatives.setdefault(identity['metric_key'], (identity, acquisition))
                ordered = sorted(representatives.values(), key=lambda p: order('pair_member', role, group, p[0]['metric_key']))
                pending = None
                for identity, acquisition in ordered:
                    key = identity['metric_key']
                    if key in used or not is_graph_eligible(key):
                        continue
                    if pending is None:
                        pending = (identity, acquisition)
                        continue
                    other, other_acquisition = pending
                    used.update((key, other['metric_key']))
                    chosen.extend([(other, other_acquisition, key), (identity, acquisition, other['metric_key'])])
                    pending = None
                    if len(chosen) == count:
                        break
                if len(chosen) == count:
                    break
            selected[role] = chosen
        if len(selected[role]) != count:
            raise ValueError(f'CPU population blocker: {role} needs{count}, deterministic matching yields{len(selected[role])}; no downsize')
    return clean, selected


def build_plan(identities, acquisitions, forbidden_keys, validation_keys, inspected_keys, encode_graph, sources, counts=None):
    by_key = {identity['metric_key']: identity for identity in identities}
    graph_cache, graph_failures = {}, {}
    def eligible(key):
        if key in graph_failures:
            return False
        if key not in graph_cache:
            try:
                graph_cache[key] = encode_graph(by_key[key])
            except ValueError as error:
                graph_failures[key] = str(error)
                return False
        return True
    clean, selected = choose_rows(identities, acquisitions, forbidden_keys, validation_keys,
                                  inspected_keys, counts, eligible)
    peers = defaultdict(list)
    for identity in clean.values():
        peers[identity['formula']].append(identity['metric_key'])
    for keys in peers.values():
        keys.sort()
    def graph(key):
        if not eligible(key):
            raise ValueError('selected target/donor is graph-ineligible: ' + key)
        return copy.deepcopy(graph_cache[key])
    rows, roles = [], {}
    for role, chosen in selected.items():
        roles[role] = []
        for identity, acquisition, donor in chosen:
            qid = len(rows)
            keys = [identity['metric_key']]
            if donor is not None:
                keys.append(donor)
                for key in peers[identity['formula']]:
                    if key not in keys and eligible(key):
                        keys.append(key)
                        if len(keys) == 9:
                            break
            row = {'qid': qid, 'role': role, 'metric_key': identity['metric_key'], 'mol_id': identity['mol_id'],
                'original_prepared_owner': identity['original_prepared_owner'],
                'original_development': identity['original_development'], 'formula': identity['formula'],
                'spectrum_id': acquisition['spectrum_id'], 'acquisition': copy.deepcopy(acquisition),
                'donor_metric_key': donor,
                'training_spelling_indices': [(int(order('spelling_phase', identity['metric_key']), 16) + epoch) % 4 for epoch in range(12)] if role == 'train' else None,
                'graph': graph(identity['metric_key']),
                'identities': [{'metric_key': key, 'role': 'truth' if i == 0 else 'wrong', 'graph': graph(key)}
                               for i, key in enumerate(keys)]}
            rows.append(row)
            roles[role].append(qid)
    by_key = {r['metric_key']: r['qid'] for r in rows}
    for row in rows:
        row['donor_qid'] = None if row['donor_metric_key'] is None else by_key[row['donor_metric_key']]
    cases = evaluation_cases(rows)
    reason_counts = defaultdict(int)
    for reason in graph_failures.values():
        reason_counts[reason] += 1
    plan = {'schema': SCHEMA, 'graph_qualification': {'checked_unique_keys': len(graph_cache) + len(graph_failures),
        'rejected_unique_keys': len(graph_failures), 'rejection_reason_counts': dict(sorted(reason_counts.items())),
        'mutual_pairs_by_held_role': {role: len(qids) // 2 for role, qids in roles.items() if role != 'train'}}, 'protocol': protocol(), 'sources': sources, 'roles': roles, 'queries': rows, 'evaluation_cases': cases, 'execution_accounting': execution_accounting(rows),
        'coverage': {'targets': len(rows), 'held_queries': sum(r['role'] != 'train' for r in rows),
            'held_identity_records': sum(len(r['identities']) for r in rows if r['role'] != 'train'),
            'held_strings': sum(len(r['identities']) * 4 for r in rows if r['role'] != 'train'),
            'held_full_scores': len(cases) * 5,
            'held_full_active_predictions': sum(s['sequence']['active_predictions'] for r in rows if r['role'] != 'train' for i in r['identities'] for s in i['graph']['sequences']) * 5},
        'exposure': {'decoder_target_gradient': 'eligible-key-ABSENT', 'inverse': 'conditional-C1-inverse-pretrained'}}
    plan['plan_sha256'] = digest(plan)
    validate_plan(plan, forbidden_keys, validation_keys, inspected_keys, counts)
    return plan


def execution_accounting(rows):
    train = [r for r in rows if r['role'] == 'train']
    selection = [r for r in rows if r['role'] == 'selection']
    training_active = 3 * sum(s['sequence']['active_predictions'] for row in train for s in row['graph']['sequences'])
    padded = 0
    for epoch in range(12):
        lengths = [r['graph']['sequences'][r['training_spelling_indices'][epoch]]['sequence']['active_predictions'] for r in train]
        padded += sum(len(lengths[start:start + 64]) * max(lengths[start:start + 64]) for start in range(0, len(lengths), 64))
    selector_active = 12 * sum(s['sequence']['active_predictions'] for row in selection for s in row['graph']['sequences'])
    return {'training_sequences_per_arm': len(train) * 12, 'training_sequences_both_arms': len(train) * 24,
        'training_updates_per_arm': ((len(train) + 63) // 64) * 12,
        'training_updates_both_arms': ((len(train) + 63) // 64) * 24,
        'training_active_predictions_per_arm': training_active, 'training_active_predictions_both_arms': training_active * 2,
        'training_padded_predictions_per_arm': padded, 'training_padded_predictions_both_arms': padded * 2,
        'selection_sequences_per_arm': len(selection) * 4 * 12,
        'selection_sequences_both_arms': len(selection) * 4 * 24,
        'selection_active_predictions_per_arm': selector_active, 'selection_active_predictions_both_arms': selector_active * 2,
        'inverse_export_unique_acquisitions': len(rows), 'inverse_export_batches64': (len(rows) + 63) // 64}


def evaluation_cases(rows):
    cases = []
    for row in rows:
        if row['role'] == 'train':
            continue
        for identity in row['identities']:
            for i, sequence in enumerate(identity['graph']['sequences']):
                case = {'qid': row['qid'], 'metric_key': row['metric_key'], 'identity_key': identity['metric_key'],
                    'spelling_index': i, 'tokens_sha256': sequence['sequence']['tokens_sha256']}
                cases.append({**case, 'case_id': digest(case)})
    return cases


def validate_plan(plan, forbidden_keys, validation_keys, inspected_keys, counts=None):
    counts = COUNTS if counts is None else counts
    if digest({k: v for k, v in plan.items() if k != 'plan_sha256'}) != plan['plan_sha256']:
        raise ValueError('plan digest differs')
    rows = plan['queries']
    if (plan['schema'] != SCHEMA or plan['protocol'] != protocol() or len(rows) != sum(counts.values())
            or [r['qid'] for r in rows] != list(range(len(rows)))
            or len({r['metric_key'] for r in rows}) != len(rows)
            or len({r['spectrum_id'] for r in rows}) != len(rows)):
        raise ValueError('full identity-disjoint target grid required')
    for role, count in counts.items():
        if plan['roles'].get(role) != [r['qid'] for r in rows if r['role'] == role] or len(plan['roles'][role]) != count:
            raise ValueError('exact target role grid required')
    for row in rows:
        key = row['metric_key']
        if key in forbidden_keys or key in inspected_keys or key in validation_keys:
            raise ValueError('target exposure/inspected/validation exclusion differs')
        if role_for(key, row['original_development']) != row['role']:
            raise ValueError('original development reservation or SHA role differs')
        if (row['acquisition']['metric_key'] != key or row['acquisition']['mol_id'] != row['mol_id']
                or row['acquisition']['spectrum_id'] != row['spectrum_id']):
            raise ValueError('query acquisition ownership differs')
        identities = row['identities']
        keys = [i['metric_key'] for i in identities]
        if (not keys or keys[0] != key or len(keys) != len(set(keys)) or identities[0]['role'] != 'truth'
                or any(i['role'] != 'wrong' for i in identities[1:]) or len(keys) > 9):
            raise ValueError('truth once and unique fixed rivals required')
        for identity in identities:
            if set(identity) != {'metric_key', 'role', 'graph'}:
                raise ValueError('identity weights or selected origins forbidden')
            if identity['metric_key'] in validation_keys or identity['metric_key'] in forbidden_keys or identity['metric_key'] in inspected_keys:
                raise ValueError('rival key violates clean source exclusions')
            g = identity['graph']
            if (g['metric_key'] != identity['metric_key'] or g['formula'] != row['formula']
                    or len(g['spellings']) != 4 or len(set(g['spellings'])) != 4 or g['spellings'][0] != g['canonical']
                    or len(g['sequences']) != 4 or len({tuple(s['sequence']['tokens']) for s in g['sequences']}) != 4):
                raise ValueError('exact same-formula K4 graph/identity/serialization required')
            for item in g['sequences']:
                sequence = item['sequence']
                if (set(sequence) != {'tokens', 'tokens_sha256', 'active_predictions', 'contract_sha256'}
                        or sequence['tokens_sha256'] != digest(sequence['tokens'])
                        or sequence['active_predictions'] != len(sequence['tokens']) - 1
                        or not 1 <= sequence['active_predictions'] <= 161
                        or any(type(token) is not int or token < 0 for token in sequence['tokens'])
                        or not isinstance(sequence['contract_sha256'], str) or len(sequence['contract_sha256']) != 64):
                    raise ValueError('exact compact token/active/fullcontract digest fields required')
        if row['graph'] != identities[0]['graph']:
            raise ValueError('truth graph differs from rival panel')
        if row['role'] == 'train':
            expected_schedule = [(int(order('spelling_phase', key), 16) + epoch) % 4 for epoch in range(12)]
            if row['training_spelling_indices'] != expected_schedule:
                raise ValueError('exact12epoch phase-hash K4 training schedule required')
            if row['donor_qid'] is not None or row['donor_metric_key'] is not None or len(keys) != 1:
                raise ValueError('training has no held donor/rival panel')
        else:
            if row['training_spelling_indices'] is not None:
                raise ValueError('held queries cannot have training schedules')
            donor = rows[row['donor_qid']]
            if (donor['qid'] == row['qid'] or donor['role'] != row['role'] or donor['donor_qid'] != row['qid']
                    or donor['metric_key'] != row['donor_metric_key'] or donor['formula'] != row['formula']
                    or donor['metric_key'] not in keys or acquisition_class(donor['acquisition']) != acquisition_class(row['acquisition'])):
                raise ValueError('mutual wrong-identity same-role/formula/acquisition-class donors required')
    expected = {'targets': len(rows), 'held_queries': sum(r['role'] != 'train' for r in rows),
        'held_identity_records': sum(len(r['identities']) for r in rows if r['role'] != 'train'),
        'held_strings': sum(len(r['identities']) * 4 for r in rows if r['role'] != 'train'),
        'held_full_scores': len(evaluation_cases(rows)) * 5,
        'held_full_active_predictions': sum(s['sequence']['active_predictions'] for r in rows if r['role'] != 'train' for i in r['identities'] for s in i['graph']['sequences']) * 5}
    if plan['evaluation_cases'] != evaluation_cases(rows):
        raise ValueError('complete held identity/spelling evaluation grid differs')
    if plan['execution_accounting'] != execution_accounting(rows):
        raise ValueError('exact training/selector/export execution accounting differs')
    if plan['coverage'] != expected:
        raise ValueError('complete coverage differs')


def load_module(root, ref, name):
    path = root / ref['path']
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != ref['sha256']:
        raise ValueError('changed source ' + str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def source_paths(specificity):
    return {'prepared_structures': PREPARED + '/structures.parquet', 'prepared_manifest': PREPARED + '/manifest.json',
        'original_ownership': PREPARED + '/ownership.npz',
        'compact_retained_structures': RUNTIME + '/retained_structures.parquet',
        'remapped_ownership': RUNTIME + '/remapped_ownership.npz', 'retained': RETAINED + '/identity_retention.parquet',
        'retained_ownership': RETAINED + '/retained_ownership.npz', 'pruning_report': RETAINED + '/report.json',
        'corpus': 'data/denovo/corpus/corpus.parquet', 'corpus_manifest': 'data/denovo/corpus/manifest.json',
        'arrays_keys': 'data/tmp/v13/execution_root_v4/arrays/keys.npy',
        'arrays_manifest': 'data/tmp/v13/execution_root_v4/arrays/manifest.json',
        'train_excluded': 'data/tmp/v13/execution_root_v4/bench/train_excluded.npy',
        'bench_manifest': 'data/tmp/v13/execution_root_v4/bench/manifest.json',
        'validation': 'data/tmp/v13/execution_root_v4/conditions/validation.parquet',
        'validation_development': 'data/tmp/v13/execution_root_v4/conditions/development.npy',
        'conditions_manifest': 'data/tmp/v13/execution_root_v4/conditions/manifest.json',
        'meta': 'data/corpus/spectra_store/meta.parquet', 'ce': 'data/corpus/spectra_store/ce.npy',
        'peak_off': 'data/corpus/spectra_store/peak_off.npy', 'mz': 'data/corpus/spectra_store/mz.npy',
        'intensity': 'data/corpus/spectra_store/intensity.npy', 'adducts': 'data/corpus/spectra_store/adducts.txt',
        'parent': PARENT, 'specificity': specificity,
        'specificity_bundle': 'data/tmp/condition_specificity_execution_20261019_v1/scores/scored_bundle.json',
        'oracle': 'data/tmp/serialization_oracle_readiness_20261017_v1/source/serialization_oracle_panel.py',
        'spectra_source': RUNTIME + '/src/casmi/spectra.py', 'inverse_data_source': RUNTIME + '/src/casmi/inverse/data.py',
        'chem_source': RUNTIME + '/src/casmi/chem.py', 'inverse_checkpoint': 'runs/inverse/v3_frag/best.pt',
        'generator_checkpoint': 'data/tmp/v13/execution_root_v4/development_generation_best_12288/checkpoint.pt',
        'generator_recipe': 'data/tmp/v13/execution_root_v4/development_generation_best_12288/recipe.json'}


def verify_sources(root, sources):
    for ref in sources.values():
        if sha(root / ref['path']) != ref['sha256']:
            raise ValueError('changed bound input: ' + ref['path'])


def gather(root, sources):
    """Metadata and raw peak census only; never loads embedding arrays or neural libraries."""
    import polars as pl
    verify_sources(root, sources)
    def get(name):
        return root / sources[name]['path']
    parent = read(get('parent'))
    if (sources['parent']['sha256'] != '72a3fe662980102a83925d4b5f956eef00081cf5252c7e1eeb2a4f9ab467dafb'
            or sources['specificity']['sha256'] != 'cb6840ee09455699d38f3b83e902809c924788b4782b3579dbfc9e7f45e50f4c'
            or sources['inverse_checkpoint']['sha256'] != parent['sources']['freshly_verified']['runs/inverse/v3_frag/best.pt']
            or sources['generator_checkpoint'] != parent['sources']['model']['checkpoint']):
        raise ValueError('exact completed U/C,D lineage and checkpoints required')
    for name, expected in parent['sources']['model']['runtime_sources'].items():
        if sources.get('runtime:' + name) != {'path': str(Path(RUNTIME) / name), 'sha256': expected}:
            raise ValueError('exact frozen neural runtime bindings required')
    if sources['specificity_bundle']['sha256'] != '07cc772e807029d3ff2aac4321e941b3cb121fb23b5060e3ca88b4b3580f5a38':
        raise ValueError('exact completed specificity bundle required')
    arrays_manifest = read(get('arrays_manifest'))
    if arrays_manifest['inputs']['corpus.parquet'] != sources['corpus']['sha256']:
        raise ValueError('corpus mask differs from exact frozen arrays lineage')
    anchors = {
        'prepared_manifest': '046e870e71ba98166ec87c50df06bac91eef98e1b60429461c736ece17307dd4',
        'retained': '6ddb0cdf94d8ddfa022f014d18617395def345c1459a1cd51ccf8ccb73520df1',
        'retained_ownership': 'a642502a0cd8121bc6f026e0c74192ffbf3fcf52a5b2d847e9d5b215c3d67760'}
    if any(sources[role]['sha256'] != expected for role, expected in anchors.items()):
        raise ValueError('historically anchored original preparation/retention artifacts differ')
    prepared_manifest = read(get('prepared_manifest'))
    for ref in sources.values():
        original_expected = prepared_manifest['inputs'].get(str(root / ref['path']))
        if original_expected is not None and ref['sha256'] != original_expected:
            raise ValueError('original preparation bound input differs: ' + ref['path'])
    for role in ('prepared_structures', 'original_ownership'):
        if sources[role]['sha256'] != prepared_manifest['outputs'][str(get(role))]:
            raise ValueError('original measured preparation output differs')
    for role in ('arrays_keys', 'arrays_manifest', 'train_excluded', 'bench_manifest', 'inverse_checkpoint'):
        if sources[role]['sha256'] != prepared_manifest['inputs'][str(get(role))]:
            raise ValueError('original measured preparation input differs')
    specificity = read(get('specificity'))
    if specificity['sources']['parent'] != sources['parent']:
        raise ValueError('specificity parent binding differs')
    original = pl.read_parquet(get('prepared_structures'))
    retention = pl.read_parquet(get('retained'))
    pruning = read(get('pruning_report'))
    for role in ('retained', 'retained_ownership'):
        if pruning['outputs_sha256'][Path(sources[role]['path']).name] != sources[role]['sha256']:
            raise ValueError('retention source differs from original pruning outputs')
    if (len(original) != 260145 or len(retention) != len(original)
            or original['metric_key'].to_list() != retention['metric_key'].to_list()
            or original['mol_id'].to_list() != retention['mol_id'].to_list()
            or original['development'].to_list() != retention['development'].to_list()
            or int(retention['retained'].sum()) != 251978):
        raise ValueError('original260145 and retained251978 identity indexing differs')
    compact = pl.read_parquet(get('compact_retained_structures'))
    if not compact.equals(original.filter(retention['retained'])):
        raise ValueError('compact retained table differs from original prepared-row retention')
    inspected = {q['metric_key'] for q in parent['queries']}
    validation = pl.read_parquet(get('validation'))
    validation_keys = set(validation['key'].to_list())
    if len(validation_keys) != 900 or len(inspected) != 24:
        raise ValueError('exact original validation900 and inspected24 required')
    keys = np.load(get('arrays_keys'), mmap_mode='r', allow_pickle=False)
    excluded = np.load(get('train_excluded'), mmap_mode='r', allow_pickle=False)
    base = pl.read_parquet(get('corpus'), columns=['excluded'])['excluded'].to_numpy()
    if len(keys) != len(base) or len(excluded) != len(base):
        raise ValueError('decoder corpus/array/exclusion row alignment differs')
    eligible = keys[~(excluded | base) & (keys != b'')]
    prepared_keys = original['metric_key'].to_numpy().astype(keys.dtype)
    forbidden = set(original['metric_key'].filter(pl.Series(np.isin(prepared_keys, eligible))).to_list())
    identities = []
    for i, row in enumerate(original.iter_rows(named=True)):
        if retention['retained'][i]:
            identities.append({'original_prepared_owner': i, 'metric_key': row['metric_key'], 'mol_id': row['mol_id'],
                'original_development': row['development'], 'smiles': row['smiles'], 'formula': row['formula'], 'mass': row['mass']})
    meta = pl.read_parquet(get('meta'))
    ce = np.load(get('ce'), mmap_mode='r', allow_pickle=False)
    offsets = np.load(get('peak_off'), mmap_mode='r', allow_pickle=False)
    mz = np.load(get('mz'), mmap_mode='r', allow_pickle=False)
    intensity = np.load(get('intensity'), mmap_mode='r', allow_pickle=False)
    if len(offsets) != len(meta) + 1 or len(ce) != len(meta):
        raise ValueError('spectrum store metadata/offset alignment differs')
    owners = np.load(get('retained_ownership'), allow_pickle=False)
    original_owners = np.load(get('original_ownership'), allow_pickle=False)
    rowids = owners['original_acquisition_row']
    if (not np.array_equal(original_owners['owner'][rowids], owners['original_prepared_owner'])
            or not np.array_equal(original_owners['spectra'][rowids], owners['store_spectrum_indices'])
            or not np.all(retention['retained'].to_numpy()[owners['original_prepared_owner']])):
        raise ValueError('retained owner must index ORIGINAL prepared table, never compacted table')
    remapped = np.load(get('remapped_ownership'), allow_pickle=False)
    original_to_compact = np.full(len(original), -1, dtype=np.int64)
    original_to_compact[np.flatnonzero(retention['retained'].to_numpy())] = np.arange(len(compact))
    if (not np.array_equal(remapped['original_acquisition_row'], rowids)
            or not np.array_equal(remapped['original_prepared_owner'], owners['original_prepared_owner'])
            or not np.array_equal(remapped['spectra'], owners['store_spectrum_indices'])
            or not np.array_equal(remapped['owner'], original_to_compact[owners['original_prepared_owner']])):
        raise ValueError('compact remapped ownership differs from original owner-index witness')
    acquisitions = []
    for owner, sid in zip(owners['original_prepared_owner'], owners['store_spectrum_indices'], strict=True):
        row = original.row(int(owner), named=True)
        key = row['metric_key']
        if key in forbidden or key in inspected:
            continue
        if role_for(key, row['development']) != 'train' and key in validation_keys:
            continue
        if not np.isfinite(ce[sid]).any():
            continue
        metadata = meta.row(int(sid), named=True)
        if metadata['lib'] not in prepared_manifest['allowed_measured_libraries']:
            raise ValueError('acquisition library outside original allowed preparation')
        if metadata['mol_id'] != row['mol_id']:
            raise ValueError('original owner spectrum mol_id differs')
        sl = slice(offsets[sid], offsets[sid + 1])
        masses, intensities = retained_peaks(mz[sl], intensity[sl])
        acquisitions.append({'spectrum_id': int(sid), 'store_spec_id': metadata['spec_id'],
            'metric_key': key, 'mol_id': row['mol_id'], 'original_prepared_owner': int(owner),
            **{k: metadata[k] for k in ('lib', 'adduct', 'mode', 'domain', 'high_res', 'precursor_mz', 'adduct_id', 'lib_id', 'domain_id')},
            'ce_class': collision_energy_class(ce[sid]), 'actual_peak_count': len(masses), 'metadata_n_peaks': metadata['n_peaks'],
            'peaks_sha256': hashlib.sha256(masses.astype('<f8').tobytes() + intensities.astype('<f4').tobytes()).hexdigest()})
    oracle = load_module(root, sources['oracle'], '_connector_oracle')
    _, _, helper, _, _ = oracle.preflight(root, get('parent'), sources['parent']['sha256'])
    # AST literals recover the exact frozen chemistry constants without importing its package.
    chemistry = ast.parse(get('chem_source').read_text())
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in chemistry.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in ('ELEMENTS', 'MONOISOTOPIC')}
    elements = [e for e in constants['ELEMENTS'] if e != 'H']
    def encode(identity):
        formula = identity['formula']
        pieces = re.findall(r'([A-Z][a-z]?)(\d*)', formula)
        if ''.join(e + n for e, n in pieces) != formula:
            raise ValueError('neutral supported full molecular formula required')
        counts = {e: int(n or 1) for e, n in pieces}
        if len(counts) != len(pieces) or any(e not in constants['MONOISOTOPIC'] for e in counts):
            raise ValueError('supported exact formula required')
        heavy = [counts.get(e, 0) for e in elements]
        canonical, sequences, _ = oracle.graph_spellings(identity['smiles'], formula, identity['metric_key'],
            parent['vocabulary'], heavy, helper)
        return {'metric_key': identity['metric_key'], 'canonical': canonical, 'formula': formula, 'heavy': heavy,
            'hydrogen': counts.get('H', 0), 'mass': sum(constants['MONOISOTOPIC'][e] * n for e, n in counts.items()),
            'spellings': [s['spelling'] for s in sequences],
            'sequences': [{**s, 'sequence': compact_sequence(s['sequence'], helper)} for s in sequences]}
    return identities, acquisitions, forbidden, validation_keys, inspected, encode


def prepare(root, out, specificity):
    if out.exists():
        raise ValueError('fresh output required')
    out.mkdir(parents=True)
    source = out / 'source'
    source.mkdir()
    consumer = source / Path(__file__).name
    consumer.write_bytes(Path(__file__).read_bytes())
    paths = source_paths(specificity)
    paths['consumer'] = str(consumer.relative_to(root))
    parent = read(root / PARENT)
    for name in parent['sources']['model']['runtime_sources']:
        paths['runtime:' + name] = str(Path(RUNTIME) / name)
    sources = {k: {'path': p, 'sha256': sha(root / p)} for k, p in paths.items()}
    print(json.dumps({'phase': 'CPU_source_bound_census_start', 'source_files': len(sources)}), flush=True)
    values = gather(root, sources)
    print(json.dumps({'phase': 'CPU_census_complete', 'retained_identities': len(values[0]), 'eligible_finiteCE_acquisitions': len(values[1]), 'decoder_eligible_prepared_keys': len(values[2])}), flush=True)
    plan = build_plan(*values, sources)
    verify_sources(root, sources)
    with (out / 'plan.json').open('x') as stream:
        json.dump(plan, stream, sort_keys=True, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'CPU_plan_prepared', 'plan_file_sha256': sha(out / 'plan.json'), 'coverage': plan['coverage'], 'model_calls': 0}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('prepare', 'validate'))
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--parent-specificity-request')
    p.add_argument('--plan', type=Path)
    p.add_argument('--plan-sha256')
    args = p.parse_args()
    root = args.source_root.resolve()
    if not sys.dont_write_bytecode:
        p.error('python -B required')
    if args.mode == 'prepare':
        if not args.parent_specificity_request:
            p.error('exact parent specificity request required')
        prepare(root, args.out.resolve(), args.parent_specificity_request)
    else:
        if sha(args.plan) != args.plan_sha256:
            raise ValueError('exact plan file SHA required')
        plan = read(args.plan)
        values = gather(root, plan['sources'])
        if build_plan(*values, plan['sources']) != plan:
            raise ValueError('plan differs from original source reconstruction')
        print(json.dumps({'status': 'CPU_plan_reconstructed', 'coverage': plan['coverage'], 'model_calls': 0}))
    if any(name in sys.modules for name in ('torch', 'jax', 'tensorflow')):
        raise ValueError('CPU planner imported forbidden neural library')


if __name__ == '__main__':
    main()
