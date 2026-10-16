#!/usr/bin/env python3
"""Prepare source-bound U first-three inputs; no retrieval/model/CUDA execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.denovo.alignment_context import BUDGET, aggregate_conditions
from casmi.denovo.alignment_packet import PARENTS, verify_loaded_modules
from casmi.denovo.alignment_selection import file_digest, load_contract


def prepare(source_root, packet, packet_sha256, out):
    if file_digest(packet) != packet_sha256:
        raise ValueError('new packet digest differs')
    manifest = json.loads(packet.read_text())
    verify_loaded_modules(packet.parent, manifest['runtime_sources'])
    if manifest['parents']['selection'] != dict(zip(('path', 'sha256'), PARENTS['selection'], strict=True)):
        raise ValueError('new packet parent selection differs')
    selection_path, selection_sha = PARENTS['selection']
    contract = load_contract(source_root / selection_path, expected_sha256=selection_sha, source_root=source_root)
    sources = contract.document['source_files']
    def source(suffix):
        found = [p for p in sources if p.endswith(suffix)]
        if len(found) != 1:
            raise ValueError('ambiguous bound cache source')
        return source_root / found[0]
    validation = pl.read_parquet(source('/validation.parquet'))
    with np.load(source('/calibration.npz'), allow_pickle=False) as cache:
        dev = np.load(source('/development.npy'), allow_pickle=False)
        contract.validate_cache(owner=cache['owner'], spectra=cache['spectra'],
                                metric_keys=validation['key'].to_numpy(),
                                mol_ids=validation['mol_id'].to_numpy(), development=dev)
        u = aggregate_conditions(contract, cache['spectrum'])
    rows = contract.gate
    supported = [r for r in rows if r['eligible_acquisition_count']]
    # Immutable publication: a failed build remains incomplete, never silently reused.
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / 'unadapted.npz', qid=np.array([r['qid'] for r in supported]),
             metric_key=np.array([r['metric_key'] for r in supported]),
             condition=np.stack([u[r['metric_key']] for r in supported]).astype(np.float32))
    receipt = {'status': 'u_inputs_prepared_relatives_and_cuda_certificate_pending',
               'packet_sha256': packet_sha256, 'selection_sha256': selection_sha,
               'source_files': sources, 'script_sha256': file_digest(Path(__file__)),
               'operator_sha256': manifest['runtime_sources']['src/casmi/denovo/alignment_context.py'],
               'unadapted_sha256': file_digest(out / 'unadapted.npz'),
               'gate_denominator': len(rows), 'supported': len(supported),
               'unsupported_qids': [r['qid'] for r in rows if not r['eligible_acquisition_count']],
               'relative_policy': 'production retrieve once from U; full global-eligible corpus minus all validation900; freeze exact ordered payload across U/A/F',
               'budget': BUDGET, 'models_executed': 0, 'quality_claim': None}
    # Verify every cache source again before publishing completion.
    load_contract(source_root / selection_path, expected_sha256=selection_sha, source_root=source_root)
    if file_digest(packet) != packet_sha256:
        raise ValueError('packet changed during preparation')
    verify_loaded_modules(packet.parent, manifest['runtime_sources'])
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'packet', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--packet-sha256', required=True)
    args = p.parse_args()
    print(json.dumps(prepare(args.source_root, args.packet, args.packet_sha256, args.out)))


if __name__ == '__main__':
    main()
