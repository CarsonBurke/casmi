"""Walk five deployed boosters and recover the archived held fold by native parity."""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from casmi import forest, rank, usage

from .v13_domain_data import MODELS, ROOT, check, publish, sha
from .v13_domain_features import ARMS, models

FOLD = "1d8f07608aeb969679be702e50456874db16534f403efb024c5c241288d363d1"


def walk(x, dev, dep, validate):
    width = len(dev[0].forest.names)
    assert x.shape[1] == width + (len(ARMS) - 1) * len(dep)
    z = torch.as_tensor(x, device="cuda")
    block = z[:, :width].contiguous()
    scores = []
    for i in range(len(ARMS)):
        if i:
            block[:, dep] = z[:, width + (i - 1) * len(dep) : width + i * len(dep)]
        scores.append(torch.stack([d.predict(block) for d in dev]))
    out = torch.stack(scores).cpu().numpy()
    if validate:
        probe = x[::512, :width].copy()
        for j, path in enumerate(sorted((MODELS / "ranker").glob("fold*.txt"))):
            cpu = lgb.Booster(model_file=str(path)).predict(probe, num_threads=2)
            np.testing.assert_array_equal(out[0, j, ::512], cpu)
    return out


def process(mode):
    receipt = ROOT / f"features-{mode}.json"
    cfg = json.loads(receipt.read_text())
    assert list(ARMS) == cfg["arms"]
    ms = models()
    assert all(m.names == cfg["names"] and m.raw_output for m in ms)
    dev = [forest.DeviceForest(m, torch.device("cuda")) for m in ms]
    fold = pl.scan_parquet(ROOT / "fold.parquet")
    check(ROOT / "fold.json", FOLD)
    stats = []
    for group in cfg["results"]:
        tic = time.monotonic()
        start = group["offset"]
        keys = pl.read_parquet(
            check(ROOT / f"domain-{start:03d}.parquet", group["domain"]), columns=rank.KEYS
        )
        native = rank.aligned(
            keys, fold.filter(pl.col("qid").is_between(keys["qid"][0], keys["qid"][-1])).collect()
        )
        assert native.height == keys.height and not native["rank_score"].null_count()
        archive = native["rank_score"].to_numpy()
        offset = 0
        outputs = []
        errors = {}
        for part in group["files"]:
            x = np.load(check(ROOT / part["file"], part["sha"]))
            stop = offset + len(x)
            y = walk(x, dev, group["dep"], mode == "profile")
            n = np.arange(len(x))
            qids = keys["qid"].to_numpy()[offset:stop]
            edges = np.r_[0, np.flatnonzero(np.diff(qids)) + 1, len(x)]
            residual = np.abs(y[0] - archive[offset:stop])
            per_fold = np.maximum.reduceat(residual, edges[:-1], axis=1)
            best = np.argmin(per_fold, axis=0)
            if (per_fold == 0).sum(axis=0).min() != 1:
                print(
                    "fold maximum errors",
                    per_fold.min(axis=0),
                    "exact fractions",
                    np.maximum.reduce((residual == 0).mean(axis=1)),
                    flush=True,
                )
            assert np.all((per_fold == 0).sum(axis=0) == 1)
            ids = best.repeat(np.diff(edges))
            held = y[:, ids, n]
            for i, k in enumerate(edges[:-1]):
                errors[int(qids[k])] = int(best[i])
            out = {"held_" + arm: held[j] for j, arm in enumerate(ARMS)}
            out.update({"all_" + arm: y[j].mean(axis=0) for j, arm in enumerate(ARMS)})
            outputs.append(pl.DataFrame(out))
            offset = stop
        assert offset == len(keys)
        result = keys.hstack(pl.concat(outputs))
        path = ROOT / f"rank-{start:03d}.parquet"
        result.write_parquet(path)
        stats.append(
            dict(offset=start, rows=len(keys), sha=sha(path), folds=errors, seconds=time.monotonic() - tic)
        )
        print(start, len(keys), stats[-1]["seconds"], flush=True)
    return dict(
        features=sha(receipt),
        code=sha(__file__),
        results=stats,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["profile", "full"])
    mode = p.parse_args().mode
    with usage.Scope() as scope:
        report = process(mode)
    publish(ROOT / f"rank-{mode}.json", scope, **report)
