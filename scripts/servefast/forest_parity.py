"""casmi.forest against lightgbm on the served rankers' own fold models, on rows built to hit every split edge.

Each feature's values come from its split thresholds across the model's trees (each threshold, its float32 and float64
neighbours either side), the zero and missing cases (0, -0, +-1e-38, NaN) and, for a categorical feature, every
category the bitsets name, one past them, negatives and fractions. Rows draw each feature independently from its pool,
in float32 (what rank.features gives) and float64. The check is exact equality of the raw scores per fold and of the
fold mean, `rank.predict`'s output.

    forest_parity.py MODEL_DIR... [--rows 20000] [--numpy-rows 5000] [--gpu]
"""

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from casmi import forest


def pools(forests: list[forest.Forest]) -> list[np.ndarray]:
    names = forests[0].names
    out = []
    for j in range(len(names)):
        vals, cats = [], []
        for f in forests:
            at = (f.feature == j) & ~((f.left == -1) & (f.right == -1))  # padding nodes have both children -1
            num = at & ((f.decision & forest.CATEGORICAL) == 0)
            vals.append(f.threshold[num])
            for ci in f.threshold[at & ((f.decision & forest.CATEGORICAL) != 0)].astype(np.int64):
                words = f.cat_bits[f.cat_bounds[ci] : f.cat_bounds[ci + 1]]
                bits = np.unpackbits(words.view(np.uint8), bitorder="little")
                cats.append(np.flatnonzero(bits))
        t = np.concatenate(vals) if vals else np.zeros(0)
        with np.errstate(over="ignore"):
            t32 = t.astype(np.float32)
            pool = [t, t32, np.nextafter(t, np.inf), np.nextafter(t, -np.inf),
                    np.nextafter(t32, np.float32(np.inf)), np.nextafter(t32, np.float32(-np.inf)),
                    [0.0, -0.0, 1e-38, -1e-38, 1e-30, np.nan, np.nan, 1.0, -1.0]]
        if cats:
            c = np.unique(np.concatenate(cats))
            pool += [c, c + 1, c + 0.5, -c - 0.5, [-1, -2, c.max() + 40, 31, 32, 33, 63, 64]]
        out.append(np.unique(np.concatenate([np.asarray(p, np.float64) for p in pool])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--numpy-rows", type=int, default=5000, help="rows the (slow) numpy reference walks")
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    for d in args.models:
        paths = sorted(d.glob("fold*.txt"))
        forests = [forest.load(p) for p in paths]
        boosters = [lgb.Booster(model_file=str(p)) for p in paths]
        ps = pools(forests)
        x64 = np.stack([rng.choice(p, args.rows) for p in ps], 1)
        ncat = int(sum(((f.decision & forest.CATEGORICAL) != 0).sum() for f in forests))
        with np.errstate(over="ignore"):
            x32 = x64.astype(np.float32)
        for x in (x32, x64):
            t0 = time.perf_counter()
            want = np.stack([b.predict(x, raw_score=True, num_threads=2) for b in boosters])
            t_lgb = time.perf_counter() - t0
            t0 = time.perf_counter()
            n = min(len(x), args.numpy_rows)
            got = np.stack([forest.predict_numpy(f, x[:n]) for f in forests])
            t_np = time.perf_counter() - t0
            line = (f"{d.name} {x.dtype} rows {len(x)} folds {len(paths)} cat nodes {ncat}: numpy ({n} rows) "
                    f"{'EQUAL' if np.array_equal(got, want[:, :n]) else 'DIFFER %d' % (got != want[:, :n]).sum()}, mean "
                    f"{'EQUAL' if np.array_equal(got.mean(0), np.mean(list(want[:, :n]), 0)) else 'DIFFER'}"
                    f" (lgb {t_lgb:.2f}s, numpy {t_np:.2f}s)")
            if args.gpu:
                import torch
                forest.predict_folds(paths, x[:1000])  # compile
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                g = forest.predict_folds(paths, x)
                t_gpu = time.perf_counter() - t0
                line += f"; gpu {'EQUAL' if np.array_equal(g, want) else 'DIFFER %d' % (g != want).sum()} ({t_gpu:.2f}s)"
            print(line, flush=True)
            assert np.array_equal(got, want[:, :n]) and (not args.gpu or np.array_equal(g, want))


if __name__ == "__main__":
    main()
