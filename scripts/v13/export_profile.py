"""Publish retained profiling observations to TensorBoard without running models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--profiles', nargs='+', required=True, metavar='NAME=REPORT_JSON')
    args = parser.parse_args()
    from torch.utils.tensorboard import SummaryWriter

    args.out.mkdir(parents=True, exist_ok=True)
    marker = args.out / 'exported.json'
    seen = json.loads(marker.read_text()) if marker.exists() else {}
    with SummaryWriter(str(args.out / 'tb')) as writer:
        for spec in args.profiles:
            name, path = spec.split('=', 1)
            raw = Path(path).read_bytes()
            checksum = hashlib.sha256(raw).hexdigest()
            if seen.get(name) == checksum:
                continue
            report = json.loads(raw)
            prefix = f'profile/{name}'
            writer.add_text(f'{prefix}/scope', json.dumps({
                key: report.get(key) for key in ('status', 'scope', 'budgets', 'inputs',
                                                'profiler_overhead_included')}, sort_keys=True), 0)
            writer.add_scalar(f'{prefix}/complete', report['status'] == 'complete', 0)
            keys = ['setup_seconds', 'wall_seconds']
            if 'cuda_activity_groups' in report:
                keys += ['cuda_kernel_sum_ms_may_overlap', 'cuda_kernel_count',
                         'cuda_nonannotation_work_sum_ms_may_overlap']
            for key in keys:
                if key in report:
                    writer.add_scalar(f'{prefix}/{key}', report[key], 0)
            for query in report['queries']:
                for phase, values in query['phases'].items():
                    for key, value in values.items():
                        if isinstance(value, (int, float)):
                            writer.add_scalar(f'{prefix}/{phase}/{key}', value, query['query_index'])
            seen[name] = checksum
    temporary = marker.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(seen, indent=2) + '\n')
    temporary.replace(marker)


if __name__ == '__main__':
    main()
