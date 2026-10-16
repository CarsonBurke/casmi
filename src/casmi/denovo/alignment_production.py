"""Future queued CUDA export of A/F conditions and one common U-relative context.

No jobs are submitted. This stops before retrieval if the fixed latent gate fails.
Successful context export supplies decoder inputs, not a decoder CUDA certificate
or authorization to decode. Historical first-acquisition cells are never reused.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from casmi.denovo.alignment_context import (
    aggregate_conditions,
    freeze_context,
    load_context_payload,
    retrieval_universe,
    write_common_context,
)
from casmi.denovo.alignment_selection import file_digest, verify_sources
from casmi.denovo.train_alignment import CalibrationSelection, paired_recipe


def checkpoint_metadata(best, last, *, arm, packet_sha256, contract, recipe):
    """Reject incomplete fits, mismatched recipes and gate-selected checkpoints.

    best captures its selected epoch's history prefix; last must establish the
    completed twelve-epoch minimum. File bytes are independently hash-bound by
    the caller before torch deserialization.
    """
    binding = last['binding']
    selector = CalibrationSelection(contract, last['selection_history'])
    expected_config = {'embedding_dim': 512, 'formula_features': 13,
                       'hidden_dim': recipe.hidden_dim, 'arm': arm}
    if (len(selector.history) != 12 or binding != best['binding'] or
            binding['packet_sha256'] != packet_sha256 or binding['recipe'] != asdict(recipe) or
            binding['model_config'] != expected_config or binding['selection_sha256'] != contract.sha256 or
            binding['selection'] != 'calibration-all-acquisition-equal-identity-EMA' or
            binding['sampling']['epochs'] != 12 or last['step'] != binding['sampling']['total_steps'] or
            binding['sampling']['total_steps'] != 12 * binding['sampling']['steps_per_epoch'] or
            best['selected_epoch'] != selector.best[0] or
            best['step'] != best['selected_epoch'] * binding['sampling']['steps_per_epoch'] or
            best['selection_history'] != selector.history[:best['selected_epoch']]):
        raise ValueError('complete calibration-selected source-bound A/F checkpoint required')
    return expected_config, selector.best


def gate_conditions(contract, acquisition_outputs):
    """Fixed full gate statuses and supported vectors; no unsupported imputation."""
    means = aggregate_conditions(contract, acquisition_outputs)
    supported, statuses, vectors = [], [], []
    for row in contract.gate:
        available = bool(row['eligible_acquisition_count'])
        statuses.append({'qid': row['qid'], 'metric_key': row['metric_key'],
                         'validation_row': row['validation_row'],
                         'status': 'supported' if available else 'unsupported'})
        if available:
            supported.append(row['qid'])
            vectors.append(means[row['metric_key']])
    return statuses, np.asarray(supported, dtype=np.int64), np.asarray(vectors, dtype=np.float32)


def generator_condition(*, embedding, context, formula, device='cuda'):
    """Build the frozen decoder's exact condition from verified exported payload.

    This low-level constructor assumes the caller verified the production receipt
    and common-context hashes. It performs no retrieval or arm-dependent edits.
    """
    if device != 'cuda':
        raise ValueError('production conditions require queued CUDA')
    import torch
    from casmi.denovo.sample import GeneratorCondition
    from casmi.denovo.tokens import heavy_counts

    from casmi.chem import formula_mass, parse_formula

    counts = parse_formula(formula)
    return GeneratorCondition(
        torch.as_tensor(np.asarray(embedding, dtype=np.float32)[None], device=device),
        torch.as_tensor(heavy_counts(formula)[None], device=device),
        torch.tensor([counts.get('H', 0)], device=device),
        torch.tensor([formula_mass(counts)], device=device),
        relative_tokens=torch.as_tensor(np.asarray(context['tokens'], dtype=np.int64)[None], device=device),
        relative_embeddings=torch.as_tensor(np.asarray(context['embeddings'], dtype=np.float32)[None], device=device),
        relative_scores=torch.as_tensor(np.asarray(context['scores'], dtype=np.float32)[None], device=device),
        relative_heavy=torch.as_tensor(np.asarray(context['heavy'], dtype=np.float32)[None], device=device))


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def export(args):
    from casmi.denovo.alignment_packet import verify_loaded_modules, verify_training_packet

    packet = verify_training_packet(args.packet, expected_sha256=args.packet_sha256,
                                    source_root=args.source_root, runtime_root=args.runtime_root)
    sources = packet['runtime_sources']
    production = packet['_production_contract']
    # Verify all actual corpus/array/config/checkpoint/vocab bytes at execution;
    # CPU preparation deliberately retained declarations for large inputs.
    inputs = list(production['source_roles'].values()) + [production[k] for k in
             ('arrays_manifest', 'generator_checkpoint', 'corpus_vocab')]
    inputs += list(production['parents'].values())
    verify_sources(args.source_root, {b['path']: b['sha256'] for b in inputs})
    verify_sources(args.source_root, {args.checkpoints.resolve().relative_to(args.source_root.resolve()).as_posix(): args.checkpoints_sha256})
    checkpoints = json.loads(args.checkpoints.read_text())
    if set(checkpoints) != {'A', 'F'} or any(set(checkpoints[a]) != {'best', 'last'} for a in checkpoints):
        raise ValueError('exact A/F best and completed-last checkpoint bindings required')
    checkpoint_sources = {b['path']: b['sha256'] for pair in checkpoints.values() for b in pair.values()}
    verify_sources(args.source_root, checkpoint_sources)
    if args.out.exists():
        raise ValueError('new immutable production export directory required')
    recipe_path = args.source_root / packet['data_files']['recipe']['path']
    recipe_document = json.loads(recipe_path.read_text())
    contract = packet['_selection_contract']
    payload = load_context_payload(args.source_root, production['source_roles'], contract)
    with np.load(args.source_root / packet['data_files']['calibration']['path'], allow_pickle=False) as cache:
        targets, owner = cache['molecule'].copy(), cache['owner'].copy()
    formulas = np.load(args.source_root / packet['data_files']['calibration_formula']['path'], allow_pickle=False)
    raw = payload['unadapted_outputs']
    if (raw.shape != (len(owner), 512) or targets.shape != (len(contract.gate + contract.calibration), 512) or
            formulas.shape != (len(targets), 13) or formulas.dtype != np.float32 or not np.isfinite(formulas).all()):
        raise ValueError('source-bound calibration feature shape differs')

    import torch
    from casmi.denovo.data import retrieve

    from casmi.denovo.alignment import AlignmentConfig, MeasuredAlignment

    verify_loaded_modules(args.runtime_root, sources)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('queued native BF16 CUDA required')
    outputs, selections = {'U': raw}, {}
    raw_gpu, formula_gpu = torch.from_numpy(raw).cuda(), torch.from_numpy(formulas[owner]).cuda()
    for arm in ('A', 'F'):
        states = {name: torch.load(args.source_root / binding['path'], map_location='cuda', weights_only=False)
                  for name, binding in checkpoints[arm].items()}
        config, selected = checkpoint_metadata(states['best'], states['last'], arm=arm,
            packet_sha256=args.packet_sha256, contract=contract, recipe=paired_recipe(recipe_document, arm))
        model = MeasuredAlignment(AlignmentConfig(**config)).cuda().eval()
        model.load_state_dict(states['best']['model'])
        batch = 512
        @torch.compile(fullgraph=True, dynamic=False)
        def adapt(ids, adapter=model):
            return adapter(raw_gpu[ids], formula_gpu[ids])
        prediction = np.empty_like(raw)
        with torch.no_grad():
            for start in range(0, len(raw), batch):
                chunk = np.arange(start, min(start + batch, len(raw)))
                ids = np.resize(chunk, batch)
                prediction[chunk] = adapt(torch.from_numpy(ids).cuda())[:len(chunk)].cpu().numpy()
        recomputed = contract.calibration_loss(prediction, targets)
        outputs[arm], selections[arm] = prediction, {'epoch': selected[0],
            'saved_calibration_angular': selected[1], 'exported_calibration_angular': recomputed,
            'export_minus_saved_calibration_angular': recomputed - selected[1]}
        del adapt, model, states
    latent = contract.latent_gate(outputs['U'], outputs['A'], outputs['F'], targets)
    conditions, statuses, supported = {}, None, None
    for arm, output in outputs.items():
        arm_status, qids, conditions[arm] = gate_conditions(contract, output)
        if statuses is not None and (arm_status != statuses or not np.array_equal(qids, supported)):
            raise ValueError('arm gate populations differ')
        statuses, supported = arm_status, qids
    if len(statuses) != 436 or len(supported) != 428:
        raise ValueError('historical fixed gate coverage differs')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=args.out.name + '.partial-', dir=args.out.parent))
    try:
        np.savez(staging / 'conditions.npz', qid=supported, **conditions)
        np.savez(staging / 'acquisition_outputs.npz', **outputs)
        (staging / 'statuses.json').write_text(json.dumps(statuses) + '\n')
        (staging / 'latent_gate.json').write_text(json.dumps(latent, default=_json) + '\n')
        context_digest = None
        if latent['pass']:
            if production['generator_config']['relatives'] != 4 or production['generator_config']['max_len'] != 162:
                raise ValueError('decoder12288 production shape differs')
            permitted = retrieval_universe(payload['keys'], payload['excluded'],
                [r['metric_key'] for r in contract.gate + contract.calibration])
            if len(permitted) < 4:
                raise ValueError('four permitted production relatives required')
            # One exact production retrieval from U; all arms share its payload.
            rows, scores = retrieve(torch.from_numpy(conditions['U']).cuda(), payload['embeddings'], permitted, k=4)
            supported_rows = [r for r in contract.gate if r['eligible_acquisition_count']]
            original_u = aggregate_conditions(contract, raw)
            contexts = [freeze_context(metric_key=r['metric_key'], unadapted=original_u[r['metric_key']],
                rows=rows[i], scores=scores[i], keys=payload['keys'], tokens=payload['tokens'],
                embeddings=payload['embeddings'], heavy=payload['heavy'], permitted=permitted, relative_count=4)
                for i, r in enumerate(supported_rows)]
            context_digest = write_common_context(staging / 'common_context.json', packet_sha256=args.packet_sha256,
                contract=contract, source_root=args.source_root, source_bindings=production['source_roles'],
                contexts=contexts, relative_count=4)
        verify_sources(args.source_root, {args.checkpoints.resolve().relative_to(args.source_root.resolve()).as_posix(): args.checkpoints_sha256})
        verify_sources(args.source_root, checkpoint_sources)
        verify_sources(args.runtime_root, sources)
        verify_loaded_modules(args.runtime_root, sources)
        verify_sources(args.source_root, {b['path']: b['sha256'] for b in inputs})
        verify_training_packet(args.packet, expected_sha256=args.packet_sha256,
                               source_root=args.source_root, runtime_root=args.runtime_root)
        receipt = {'version': 1, 'packet_sha256': args.packet_sha256, 'selection_sha256': contract.sha256,
            'production_contract': packet['production_contract'], 'checkpoints': checkpoints, 'selections': selections,
            'runtime_sources': sources, 'coverage': {'all': 436, 'supported': 428, 'unsupported': 8},
            'status': 'conditions_and_common_context_ready' if latent['pass'] else 'stopped_latent_gate_failed',
            'common_context_sha256': context_digest,
            'outputs': {p.name: file_digest(p) for p in staging.iterdir()},
            'scope': 'adapter conditions/common context only; no decoded outcomes or CUDA decoder correctness certificate'}
        (staging / 'receipt.json').write_text(json.dumps(receipt, sort_keys=True) + '\n')
        if args.out.exists():
            raise ValueError('immutable production destination appeared during execution')
        staging.rename(args.out)
    except BaseException:
        shutil.rmtree(staging)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'source-root', 'runtime-root', 'checkpoints', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--packet-sha256', required=True)
    parser.add_argument('--checkpoints-sha256', required=True)
    export(parser.parse_args())


if __name__ == '__main__':
    main()
