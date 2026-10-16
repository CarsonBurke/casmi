"""Export exact paired alignment caches, only under separate queued CUDA authority.

This wrapper does not submit work. A CPU assembly receipt pins the complete frozen
inverse tree, the reviewed overlay, original structure order and retained spectrum
ownership. Outputs are new immutable files; historical caches are never replaced.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.denovo.alignment_selection import file_digest

INVERSE = {'path': 'runs/inverse/v3_frag/best.pt',
           'sha256': '844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7'}


def output_binding(path, source_root):
    resolved = path.resolve()
    root = source_root.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError('export must stay inside source root for packet-relative bindings')
    return {'path': resolved.relative_to(root).as_posix(), 'sha256': file_digest(path)}


def export(args):
    from casmi.denovo.alignment_packet import verify_export_packet, verify_loaded_modules
    packet = verify_export_packet(args.packet, expected_sha256=args.packet_sha256,
                                  source_root=args.source_root, runtime_root=args.runtime_root)
    if not args.out.resolve().is_relative_to(args.source_root.resolve()):
        raise ValueError('new export directory must be within source root')
    if args.out.exists():
        raise ValueError('immutable export destination already exists')
    files = packet['data_files']
    def data(role):
        return args.source_root / files[role]['path']

    import polars as pl
    import torch
    from casmi.denovo.measured import formula_features
    from casmi.denovo.prepare import molecules, spectrum_conditions

    from casmi.inverse.score import load_inverse
    from casmi.spectra import SpectrumStore
    verify_loaded_modules(args.runtime_root, packet['runtime_sources'])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('queued native BF16 CUDA required')
    structures = pl.read_parquet(data('structures'))
    validation = pl.read_parquet(data('validation'))
    with np.load(data('ownership'), allow_pickle=False) as ownership:
        owner = ownership['original_prepared_owner'].copy()
        spectra = ownership['store_spectrum_indices'].copy()
    model, cfg = load_inverse(args.source_root / INVERSE['path'], 'cuda')
    gm = molecules(model, structures['smiles']).astype(np.float32)
    fs = spectrum_conditions(model, cfg, SpectrumStore(data('spectrum_metadata').parent), spectra).astype(np.float32)
    formula = formula_features(structures['formula'].to_list())
    calibration_formula = formula_features(validation['formula'].to_list())
    # No second normalization or tolerance relaxation: preserve the exact tower
    # bytes and require the same unit contract used by the future trainer.
    from casmi.denovo.train_alignment import validate_embeddings
    verify_loaded_modules(args.runtime_root, packet['runtime_sources'])
    validate_embeddings({'molecule': gm, 'spectrum': fs, 'formula': formula, 'owner': owner, 'spectra': spectra},
                        structures, {'original_prepared_owner': owner, 'store_spectrum_indices': spectra})
    # Recheck immutable input and executing source bytes after all tower calls.
    verify_export_packet(args.packet, expected_sha256=args.packet_sha256,
                         source_root=args.source_root, runtime_root=args.runtime_root)
    args.out.mkdir(parents=True, exist_ok=False)
    embeddings = args.out / 'training_embeddings.npz'
    features = args.out / 'calibration_formula.npy'
    np.savez(embeddings, molecule=gm, spectrum=fs, formula=formula, owner=owner, spectra=spectra)
    np.save(features, calibration_formula)
    data_files = {k: files[k] for k in ('structures', 'ownership', 'calibration')}
    data_files.update(training_embeddings=output_binding(embeddings, args.source_root),
                      calibration_formula=output_binding(features, args.source_root))
    certificate = {'runtime_sources': packet['runtime_sources'], 'data_files': data_files,
                   'inverse_checkpoint': INVERSE,
                   'scope': 'exact original structure targets; retained per-acquisition spectra; no quality claim'}
    path = args.out / 'embedding_provenance.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(certificate, indent=2) + '\n')
    temporary.replace(path)
    print(json.dumps({'embedding_provenance': output_binding(path, args.source_root)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'source-root', 'runtime-root', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--packet-sha256', required=True)
    export(parser.parse_args())


if __name__ == '__main__':
    main()
