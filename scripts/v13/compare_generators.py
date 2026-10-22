"""Import method-neutral raw SMILES and compare frozen generator predictions.

No inference, baseline generation, checkpoint download or truth insertion occurs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
from torch.utils.tensorboard import SummaryWriter

from casmi.denovo.comparison import RunSpec, evaluate, import_samples, paired_interval, paired_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    ingest = commands.add_parser('import')
    ingest.add_argument('--spec', type=Path, required=True)
    ingest.add_argument('--queries', type=Path, required=True)
    ingest.add_argument('--outcomes', type=Path, required=True)
    ingest.add_argument('--samples', type=Path, required=True, help='JSON object: qid -> raw ordered SMILES list')
    ingest.add_argument('--output', type=Path, required=True)
    compare = commands.add_parser('compare')
    compare.add_argument('--left', type=Path, required=True)
    compare.add_argument('--right', type=Path, required=True)
    compare.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == 'import':
        spec = RunSpec(**json.loads(args.spec.read_text()))
        samples = import_samples(json.loads(args.samples.read_text()), spec)
        readout = evaluate(pl.read_parquet(args.queries), samples, pl.read_parquet(args.outcomes), spec)
        samples.write_parquet(args.output / 'samples.parquet')
        readout.write_parquet(args.output / 'queries.parquet')
        with SummaryWriter(args.output / 'tb') as writer:
            for cell, frame in [('all', readout), *[(key[0], frame) for key, frame in
                                                  readout.partition_by('cell', as_dict=True).items()]]:
                for metric in ('recall', 'top1', 'top10', 'mrr', 'wall_seconds'):
                    writer.add_scalar(f'{cell}/{metric}', frame[metric].mean(), 0)
                for status in ('ok', 'failed', 'unsupported'):
                    writer.add_scalar(f'{cell}/{status}_count', (frame['status'] == status).sum(), 0)
    else:
        paired = paired_metrics(pl.read_parquet(args.left), pl.read_parquet(args.right))
        paired.write_parquet(args.output / 'paired.parquet')
        with SummaryWriter(args.output / 'tb') as writer:
            for metric in ('recall', 'top1', 'top10', 'mrr', 'wall_seconds'):
                mean, lo, hi = paired_interval(paired, metric + '_delta')
                for suffix, value in [('delta', mean), ('delta_lo', lo), ('delta_hi', hi)]:
                    writer.add_scalar(f'paired/{metric}/{suffix}', value, 0)
            for event in ('rescue', 'loss'):
                writer.add_scalar(f'paired/{event}_count', paired[event].sum(), 0)


if __name__ == '__main__':
    main()
