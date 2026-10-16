"""Load the bound scalar exporter under the original frozen FCP source."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'fcp-manifest', 'spectra', 'out', 'implementation'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--implementation-sha256', required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if hashlib.sha256(args.implementation.read_bytes()).hexdigest() != args.implementation_sha256:
        raise ValueError('scalar exporter differs from explicitly reviewed source')
    manifest = json.loads(args.fcp_manifest.read_text())
    sys.path.insert(0, str(Path(manifest['fcp_source']) / 'src'))
    spec = importlib.util.spec_from_file_location('action_scalar_baseline', args.implementation)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(json.dumps(module.export(args.packet, args.fcp_manifest, args.spectra, args.out, args.workers, entrypoint=Path(__file__)), indent=2))


if __name__ == '__main__':
    main()
