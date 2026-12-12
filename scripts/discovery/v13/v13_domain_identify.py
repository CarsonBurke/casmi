"""Determine how native prediction parity identifies each held fold, before full walking."""

import json

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import usage

from .v13_domain_data import MODELS, ROOT, check, publish, sha
from .v13_domain_grade import INPUTS

FEATURE = {
    "profile": "b36c8a39494add0221c4ac6d11e1a79beb4214ce532a708b20bb0876f7d6d7a1",
    "full": "ef7e63f3bbd2ae7367e3024f7a0e074e2afa02ee6e75f942cfc464c9c54509d7",
}


def identify():
    native = pl.scan_parquet(ROOT / "fold.parquet")
    features = []
    refs = []
    for kind, pin in FEATURE.items():
        cfg = json.loads(check(ROOT / f"features-{kind}.json", pin).read_text())
        outputs = json.loads(check(ROOT / f"{kind}.json", INPUTS[kind]).read_text())
        for item, out in zip(cfg["results"], outputs["results"], strict=True):
            assert item["domain"] == out["sha"]
            path = ROOT / f"domain-{item['offset']:03d}.parquet"
            df = pl.read_parquet(path, columns=["qid", "ik14"])
            offset = 0
            for f in item["files"]:
                x = np.load(ROOT / f["file"], mmap_mode="r")
                q = df["qid"].to_numpy()[offset : offset + len(x)]
                edges = np.r_[0, np.flatnonzero(np.diff(q)) + 1, len(q)]
                loc = np.concatenate(
                    [np.linspace(a, b - 1, 16, dtype=int) for a, b in zip(edges[:-1], edges[1:], strict=True)]
                )
                features.append(x[loc, :118])
                refs.append(df[loc + offset])
                offset += len(x)
            assert offset == len(df)
    keys = pl.concat(refs)
    assert len(keys) == 337 * 16
    y = keys.join(native.collect(), on=["qid", "ik14"], how="left", maintain_order="left")[
        "rank_score"
    ].to_numpy()
    x = np.ascontiguousarray(np.concatenate(features))
    preds = np.stack(
        [
            lgb.Booster(model_file=str(p)).predict(x, num_threads=2)
            for p in sorted((MODELS / "ranker").glob("fold*.txt"))
        ]
    )
    error = np.abs(preds - y).reshape(5, -1, 16)
    detail = error.max(axis=2)
    hist = np.bincount((detail == 0).sum(axis=0))
    best = detail.min(axis=0)
    return dict(
        code=sha(__file__),
        exact=hist.tolist(),
        best_error=np.quantile(best, [0, 0.5, 0.95, 1]).tolist(),
        matched=np.bincount(detail.argmin(axis=0)).tolist(),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        out = identify()
        print(out)
    publish(ROOT / "identify.json", scope, **out)
