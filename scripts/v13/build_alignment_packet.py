#!/usr/bin/env python3
"""Assemble a new, blocked CPU source packet; never export embeddings or train."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--overlay-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, required=True,
                        help='new directory; existing destinations are rejected')
    parser.add_argument('--recipe', type=Path, help='reviewed recipe under source-root; no model run')
    parser.add_argument('--finalize-preparation', type=Path)
    parser.add_argument('--expected-preparation-sha256')
    parser.add_argument('--certificate', type=Path)
    parser.add_argument('--runtime-root', type=Path)
    args = parser.parse_args()
    # Bootstrap only the two reviewed, model-free modules. The publication branch
    # intentionally does not pretend its absent historical denovo tree is main.
    for package in ('casmi', 'casmi.denovo'):
        module = types.ModuleType(package)
        module.__path__ = []
        sys.modules[package] = module
    for name in ('alignment_selection', 'alignment_packet'):
        full = 'casmi.denovo.' + name
        path = args.overlay_root / 'src/casmi/denovo' / (name + '.py')
        spec = importlib.util.spec_from_file_location(full, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
    packet = sys.modules['casmi.denovo.alignment_packet']
    if args.finalize_preparation:
        if not all((args.expected_preparation_sha256, args.certificate, args.runtime_root, args.recipe)):
            parser.error('finalization requires expected preparation SHA256, certificate, runtime root and recipe')
        manifest = packet.finalize_packet(args.finalize_preparation, args.expected_preparation_sha256,
            source_root=args.source_root, runtime_root=args.runtime_root, certificate=args.certificate,
            recipe=args.recipe, output=args.output)
        output = args.output
    else:
        manifest = packet.assemble_packet(args.source_root.resolve(), args.overlay_root.resolve(),
                                          args.output.resolve(), recipe=args.recipe)
        output = args.output / 'packet.json'
    print(json.dumps({'packet': str(output),
                      'sha256': packet.file_digest(output),
                      'status': manifest['status'], 'missing_roles': manifest['missing_roles'],
                      'verified_source_files': len(manifest['runtime_sources']),
                      'large_historical_inputs_rehashed': False}, indent=2))


if __name__ == '__main__':
    main()
