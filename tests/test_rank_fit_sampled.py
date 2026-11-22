"""The sampled ranker's concurrent folds train the boosters a sequential fit would."""

import json

import lightgbm as lgb
import numpy as np

from casmi import rank
from casmi.ranker_artifact import RankerArtifact
from casmi.receipt import file_digest


def test_concurrent_sampled_folds_equal_sequential_fits(tmp_path):
    rng = np.random.default_rng(0)
    folds, features = 3, ["a", "b", "c"]
    params = {"objective": "lambdarank", "num_leaves": 7, "min_data_in_leaf": 5, "learning_rate": 0.1,
              "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8, "deterministic": True,
              "num_threads": 1, "seed": 0, "verbosity": -1}
    artifact = RankerArtifact(tmp_path / "model", {"config": {"rounds": 20}}, folds, features)
    samples = tmp_path / "samples"
    samples.mkdir()
    meta = {}
    for name, queries, offset in (("original", 60, 0), ("cleared", 20, 10_000)):
        qid = np.repeat(np.arange(queries) + offset, 12).astype(np.int64)
        x = rng.normal(size=(len(qid), len(features))).astype(np.float32)
        meta[name] = {"label": (x[:, 0] + rng.normal(size=len(qid)) > 1).astype(np.float64), "qid": qid,
                      "weight": rng.uniform(.5, 1.5, len(qid)), "fold": (qid % folds).astype(np.int64)}
        np.save(samples / f"{name}.npy", x)
        np.savez(samples / f"{name}-rows.npz", **meta[name])
    (samples / "manifest.json").write_text(json.dumps({
        "contract": file_digest(artifact.path / "contract.json"), "rounds": 20, "params": params,
        "outputs": {p.name: file_digest(p) for p in samples.iterdir()}}))

    rank.fit_sampled(samples, artifact)

    x = np.concatenate([np.load(samples / f"{n}.npy") for n in ("original", "cleared")])
    rows = {k: np.concatenate([meta[n][k] for n in ("original", "cleared")]) for k in ("label", "qid", "weight", "fold")}
    for fold in range(folds):
        train = rows["fold"] != fold
        dataset = rank._dataset(x[train], features, rows["label"][train], rows["qid"][train], rows["weight"][train],
                                params)
        alone = lgb.train(params, dataset, num_boost_round=20)
        assert artifact.load_fold(fold).model_to_string() == alone.model_to_string()
