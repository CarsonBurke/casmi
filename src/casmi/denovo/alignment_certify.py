"""Future bounded CUDA correctness certificate for the NEW U/A/F conditions.

Exactly one predetermined supported gate identity is exercised at the full frozen
4096-draw/beam512/max162/four-relative shape. This never decodes the remaining
population, performs a futility decision, or submits jobs. Actual execution needs
separate compute authority; CPU tests do not create a runtime certificate.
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
    BUDGET,
    load_common_context,
    validate_production_evidence,
)
from casmi.denovo.alignment_production import gate_conditions, generator_condition
from casmi.denovo.alignment_selection import canonical_digest, file_digest, verify_sources

PRODUCTION_OUTPUTS = {'conditions.npz', 'acquisition_outputs.npz', 'statuses.json',
                      'latent_gate.json', 'common_context.json'}


def validate_conditions(contract, statuses, conditions, acquisition_outputs):
    """Reconstruct every arm and unsupported status from bound acquisition outputs."""
    if set(conditions) != {'qid', 'U', 'A', 'F'} or set(acquisition_outputs) != {'U', 'A', 'F'}:
        raise ValueError('complete exact U/A/F condition arrays required')
    expected_status = None
    for arm in ('U', 'A', 'F'):
        expected_status, qids, values = gate_conditions(contract, acquisition_outputs[arm])
        if (statuses != expected_status or not np.array_equal(conditions['qid'], qids) or
                not np.array_equal(conditions[arm], values)):
            raise ValueError('production acquisition/aggregate/status population differs')
    if not len(conditions['qid']):
        raise ValueError('supported condition required for correctness exercise')
    # This is validation-row/gate order, never chosen using truth reach or labels.
    return expected_status, int(conditions['qid'][0])


def load_production_export(path, *, expected_sha256, packet_sha256, packet, source_root):
    """Verify receipt, all arrays and common payload before importing model code."""
    verify_sources(path.parent, {path.name: expected_sha256})
    receipt = json.loads(path.read_text())
    contract = packet['_selection_contract']
    production = packet['_production_contract']
    if (receipt.get('packet_sha256') != packet_sha256 or receipt.get('selection_sha256') != contract.sha256 or
            receipt.get('production_contract') != packet['production_contract'] or
            receipt.get('runtime_sources') != packet['runtime_sources'] or
            receipt.get('coverage') != {'all': 436, 'supported': 428, 'unsupported': 8} or
            receipt.get('status') != 'conditions_and_common_context_ready' or
            set(receipt.get('outputs', {})) != PRODUCTION_OUTPUTS):
        raise ValueError('new source-bound passed production export required')
    verify_sources(path.parent, receipt['outputs'])
    checkpoint_sources = {b['path']: b['sha256'] for pair in receipt['checkpoints'].values() for b in pair.values()}
    verify_sources(source_root, checkpoint_sources)
    with np.load(path.parent / 'conditions.npz', allow_pickle=False) as data:
        conditions = dict(data)
    with np.load(path.parent / 'acquisition_outputs.npz', allow_pickle=False) as data:
        outputs = dict(data)
    statuses = json.loads((path.parent / 'statuses.json').read_text())
    _, qid = validate_conditions(contract, statuses, conditions, outputs)
    if len(statuses) != 436 or len(conditions['qid']) != 428:
        raise ValueError('full 436/428 gate coverage required')
    with np.load(source_root / packet['data_files']['calibration']['path'], allow_pickle=False) as cache:
        if not np.array_equal(cache['spectrum'], outputs['U']):
            raise ValueError('U acquisition outputs differ from bound raw spectrum cache')
        latent = contract.latent_gate(outputs['U'], outputs['A'], outputs['F'], cache['molecule'])
    saved_latent = json.loads((path.parent / 'latent_gate.json').read_text())
    actual = {k: value.tolist() if isinstance(value, np.ndarray) else value for k, value in latent.items()}
    if not latent['pass'] or canonical_digest(actual) != canonical_digest(saved_latent):
        raise ValueError('fixed complete latent gate must pass and reproduce')
    context = load_common_context(path.parent / 'common_context.json',
        expected_sha256=receipt['common_context_sha256'], packet_sha256=packet_sha256,
        contract=contract, source_root=source_root, expected_sources=production['source_roles'], relative_count=4)
    return receipt, conditions, context, qid


def certify(args):
    from casmi.denovo.alignment_packet import verify_loaded_modules, verify_training_packet

    packet = verify_training_packet(args.packet, expected_sha256=args.packet_sha256,
                                    source_root=args.source_root, runtime_root=args.runtime_root)
    production = packet['_production_contract']
    inputs = list(production['source_roles'].values()) + [production[k] for k in
        ('arrays_manifest', 'generator_checkpoint', 'corpus_vocab')] + list(production['parents'].values())
    verify_sources(args.source_root, {b['path']: b['sha256'] for b in inputs})
    receipt, conditions, common, qid = load_production_export(args.production_receipt,
        expected_sha256=args.production_receipt_sha256, packet_sha256=args.packet_sha256,
        packet=packet, source_root=args.source_root)
    if args.out.exists():
        raise ValueError('new immutable correctness certificate directory required')
    contract = packet['_selection_contract']
    row = next(r for r in contract.gate if r['qid'] == qid)
    context = next(r for r in common['contexts'] if r['metric_key'] == row['metric_key'])
    index = int(np.flatnonzero(conditions['qid'] == qid)[0])
    g2 = json.loads((args.source_root / production['parents']['g2_recipe']['path']).read_text())
    if g2['sample_batch'] != 4096:
        raise ValueError('frozen full4096 sampling batch required')

    import polars as pl
    import torch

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

    verify_loaded_modules(args.runtime_root, packet['runtime_sources'])
    initialize_cuda()
    model, vocab, _ = load_generator(args.source_root / production['generator_checkpoint']['path'],
                                    (args.source_root / production['corpus_vocab']['path']).parent)
    if asdict(model.config) != production['generator_config']:
        raise ValueError('exact selected decoder12288 configuration required')
    verify_loaded_modules(args.runtime_root, packet['runtime_sources'])
    validation = pl.read_parquet(args.source_root / packet['data_files']['validation']['path'])
    formula = validation['formula'][row['validation_row']]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=args.out.name + '.partial-', dir=args.out.parent))
    try:
        evidence = {'packet_sha256': args.packet_sha256, 'common_context_sha256': receipt['common_context_sha256'],
            'selection_sha256': contract.sha256, 'budget': BUDGET,
            'runtime': 'compiled-native-bf16-cuda', 'arms': {},
            'qid': qid, 'metric_key': row['metric_key'], 'production_receipt_sha256': args.production_receipt_sha256,
            'production_contract': packet['production_contract'], 'runtime_sources': packet['runtime_sources'],
            'scope': 'one deterministic supported identity, full production shape and raw-selection parity; no population utility or continuation decision'}
        for arm in ('U', 'A', 'F'):
            condition = generator_condition(embedding=conditions[arm][index], context=context, formula=formula)
            rng = torch.Generator(device='cuda').manual_seed(sampling_seed(row['metric_key']))
            sampled = sample_decode(model, vocab, condition, formula, draws=4096, batch_size=4096,
                                    temperature=1., max_len=162, rng=rng)
            beamed = beam_decode(model, vocab, condition, formula, width=512, max_len=162)
            if len(sampled.sequences) != 4096 or any(len(ids) != 162
                    for result in (sampled, beamed) for ids in result.sequences):
                raise ValueError('full production draw/position shape not exercised')
            raw = pl.concat([account(sampled, vocab, formula), account(beamed, vocab, formula)])
            for result in (sampled, beamed):
                if result.select(vocab, formula, 512) != selected(raw, result.method, 512):
                    raise ValueError('new-context raw accounting differs from selected candidates')
            certify_caches(model)
            products, readout = proposal_readout(raw, row['metric_key'])
            readout.update(qid=qid, arm=arm, metric_key=row['metric_key'], n_relatives=4,
                           scope='correctness exercise only')
            folder = staging / arm
            folder.mkdir()
            tables = {'raw': raw, 'products': products, 'readout': pl.DataFrame([readout])}
            for name, table in tables.items():
                table.write_parquet(folder / (name + '.parquet'))
            evidence['arms'][arm] = {'sample_draws': 4096, 'sample_batch': 4096, 'beam_width': 512,
                'max_len': 162, 'relative_count': 4, 'raw_selection_parity': True, 'cache_dtype': 'bfloat16',
                'outputs': {name: file_digest(folder / (name + '.parquet')) for name in tables}}
        validate_production_evidence(evidence, packet_sha256=args.packet_sha256,
            context_sha256=receipt['common_context_sha256'], selection_sha256=contract.sha256,
            relative_count=4, max_len=162)
        verify_sources(args.runtime_root, packet['runtime_sources'])
        verify_loaded_modules(args.runtime_root, packet['runtime_sources'])
        verify_sources(args.source_root, {b['path']: b['sha256'] for b in inputs})
        load_production_export(args.production_receipt, expected_sha256=args.production_receipt_sha256,
            packet_sha256=args.packet_sha256, packet=packet, source_root=args.source_root)
        verify_training_packet(args.packet, expected_sha256=args.packet_sha256,
                               source_root=args.source_root, runtime_root=args.runtime_root)
        (staging / 'certificate.json').write_text(json.dumps(evidence, sort_keys=True) + '\n')
        if args.out.exists():
            raise ValueError('immutable correctness destination appeared during execution')
        staging.rename(args.out)
    except BaseException:
        shutil.rmtree(staging)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'source-root', 'runtime-root', 'production-receipt', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--packet-sha256', required=True)
    parser.add_argument('--production-receipt-sha256', required=True)
    certify(parser.parse_args())


if __name__ == '__main__':
    main()
