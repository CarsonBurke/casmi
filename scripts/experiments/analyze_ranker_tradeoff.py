"""Audit a saved two-ranker report without fitting, tuning or loading a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze(report):
    if report['status'] != 'complete_exploratory_increment':
        raise ValueError('completed incremental report required')
    cells = report['metrics'][report['primary']]
    baseline, treatment = 'baseline', 'control_added'
    if cells['np']['queries'] + cells['pub']['queries'] != cells['all']['queries']:
        raise ValueError('NP/Pub must partition the primary population')
    if cells['all']['queries'] != report['primary_queries']:
        raise ValueError('primary denominator differs')
    values = {pool: cells[pool]['rr25'] for pool in ('np', 'pub', 'all')}
    if any(not math.isfinite(v) or not 0 <= v <= 1
           for row in values.values() for v in row.values()):
        raise ValueError('finite reciprocal ranks in [0,1] required')
    # The report stores normalized NP and Pub summaries. Recover the mass only
    # when the baseline identifies it, then independently verify the treatment.
    separation = values['np'][baseline] - values['pub'][baseline]
    if abs(separation) < 1e-12:
        raise ValueError('NP mass is not identifiable from aggregate baseline')
    mass = (values['all'][baseline] - values['pub'][baseline]) / separation
    if not 0 <= mass <= 1:
        raise ValueError('headline is not an NP/Pub convex mixture')
    rebuilt = mass * values['np'][treatment] + (1 - mass) * values['pub'][treatment]
    if not math.isclose(rebuilt, values['all'][treatment], rel_tol=0, abs_tol=1e-12):
        raise ValueError('arms do not share the same mixture mass')
    delta = {p: values[p][treatment] - values[p][baseline] for p in values}
    slope = delta['np'] - delta['pub']
    crossing = -delta['pub'] / slope if slope else None
    crossing = crossing if crossing is not None and 0 <= crossing <= 1 else None
    return {
        'scope': 'aggregate mixture stress test; fixed within-pool weights, not refitting or model selection',
        'primary': report['primary'], 'queries': report['primary_queries'],
        'inferred_primary_np_weight': mass,
        'measured_rr25_delta': delta,
        'headline_contributions': {'np': mass * delta['np'], 'pub': (1 - mass) * delta['pub']},
        'np_weight_at_zero_delta': crossing,
        'mixture_scenarios': [
            {'np_weight': w, 'rr25_delta': w * delta['np'] + (1 - w) * delta['pub']}
            for w in (0., .1, .2, .25, .5, 1.)],
        'cells': {k: {'queries': v['queries'],
                      'rr25_delta': v['rr25'][treatment] - v['rr25'][baseline]}
                  for k, v in cells.items() if '/' in k},
        'limitations': [
            'NP weight is inferred from saved aggregates, not a hidden-test composition estimate.',
            'Changing pool mass holds each pool/class/coverage distribution fixed.',
            'No query-level uncertainty, fit uncertainty, new fold or new scientific validation is estimated.',
            report['protocol']['limitations']],
    }


def run(source: Path, out: Path):
    source, out = source.resolve(), out.resolve()
    if out.exists() or source == out:
        raise FileExistsError('a new external output is required')
    before = digest(source)
    result = analyze(json.loads(source.read_text()))
    result['sources'] = {str(source): before, str(Path(__file__).resolve()): digest(__file__)}
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=out.parent, delete=False) as stream:
            pending = Path(stream.name)
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        if digest(source) != before:
            raise ValueError('source changed during analysis')
        os.link(pending, out)  # Exclusive atomic publication; never replace evidence.
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.report, args.out)
