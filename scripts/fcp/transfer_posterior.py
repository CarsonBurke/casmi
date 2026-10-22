"""Freeze the historical 14-observation joint composition/obscurity posterior.

CPU work through mlq; targets never enter the likelihood. The stars-and-bars
simplex contains the same points as the archived Cartesian enumerator.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

OBSERVATIONS = dict(prior=.119, np_prior=.169, np_last=.010, e7=.325, v2base=.318,
                    k_np22=.346, e7fix_k=.351, joint_x2_hn=.380, v3_frag_s2=.466,
                    v3_jepa_s2=.450, s2_readout=.458, npv_s2=.442, pnov=.074, g_bag8=.484)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    import casmi
    import casmi.queries as query_module
    from casmi.eval import report as weighting
    from casmi.queries import read_queries
    from casmi.studies import lb_calibration as calibration
    source = (args.source / 'src').resolve()
    if Path(casmi.__file__).resolve().parents[1] != source:
        raise ValueError('posterior worker imported a different casmi source')
    for module in (calibration, weighting, query_module):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise ValueError('posterior worker mixed incompatible archived/live APIs')
    root = args.root.resolve()
    paths = [root / 'data/eval_v2/studies/query_rr.parquet',
             root / 'data/eval_v2/studies/e7_clr.parquet', root / 'data/eval_v2/studies/v2base_clr.parquet',
             root / 'data/tmp/v10_eval/query_rr_npv.parquet', root / 'data/tmp/v10_redteam/probe_rr.parquet']
    queries_path = root / 'data/splits/queries.parquet'
    df = calibration.load(paths[0], paths[1:], ['e7fix_k_clr=k_np0_clr'])
    queries = read_queries(queries_path)
    counts = np.array([np.diff((-1, *bars, 26)) - 1 for bars in itertools.combinations(range(26), 6)], np.uint8)
    grid = counts.astype(np.float64) / 20
    if grid.shape != (230230, 7) or not np.all(counts.sum(1) == 20):
        raise ValueError('historical .05 simplex mismatch')
    names = list(OBSERVATIONS)
    observed = np.array(list(OBSERVATIONS.values()))
    logl, means = [], []
    for obscurity in calibration.OBSCURITY:
        values = calibration.component_values(df, queries, names, obscurity)
        mean, second = calibration.component_moments(values, len(names))
        likelihood = np.empty(len(grid))
        for start in range(0, len(grid), 8192):
            stop = min(start + 8192, len(grid))
            g = grid[start:stop]
            mu = g @ mean
            cov = (np.einsum('gk,kst->gst', g, second) - np.einsum('gs,gt->gst', mu, mu)) / 133
            cov += .02 ** 2 * np.eye(len(names))
            residual = observed - mu
            sign, logdet = np.linalg.slogdet(cov)
            if not (sign > 0).all():
                raise ValueError('nonpositive historical likelihood covariance')
            mahalanobis = np.einsum('gs,gst,gt->g', residual, np.linalg.inv(cov), residual)
            likelihood[start:stop] = -.5 * (mahalanobis + logdet)
        means.append(mean)
        logl.append(likelihood)
        print(f'obscurity {obscurity} complete', flush=True)
    logl = np.array(logl)
    weights = np.exp(logl - logl.max())
    weights /= weights.sum()
    composition = weights.sum(0) @ grid
    obscurity_mean = weights.sum(1) @ np.array(calibration.OBSCURITY)
    expected = [.131, .009, .275, .098, .055, .136, .296, .890]
    if not np.array_equal(np.round(np.r_[composition, obscurity_mean], 3), expected):
        raise ValueError(f'historical judge_check.log reproduction differs: {composition}, {obscurity_mean}')
    args.out.mkdir(parents=True, exist_ok=True)
    posterior = args.out / 'posterior_14lb.npz'
    np.savez_compressed(posterior, grid_counts=counts, denominator=np.array(20), weights=weights,
                        obscurity=np.array(calibration.OBSCURITY), components=np.array(calibration.COMPONENTS),
                        observed_component_means=np.array(means))
    metadata = dict(observations=OBSERVATIONS, model_sd=.02, n_public=133, step=.05,
                    prior='uniform simplex points and obscurity grid', c1_pools=['np', 'pub'],
                    components=list(calibration.COMPONENTS), obscurity=list(calibration.OBSCURITY),
                    composition_mean=composition.tolist(), obscurity_mean=float(obscurity_mean),
                    new_target_conditioning=False, reproduces='data/tmp/v12/judge_check.log rounded posterior means',
                    posterior_sha256=digest(posterior), input_sha256={str(p): digest(p) for p in [*paths, queries_path]},
                    implementation_sha256={str(p): digest(p) for p in [Path(__file__), Path(calibration.__file__),
                                                                     Path(weighting.__file__), Path(query_module.__file__)]},
                    source=str(args.source.resolve()))
    (args.out / 'posterior_14lb.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
