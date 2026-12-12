"""Fit and freeze a component-disjoint scan classifier, then issue signed margins.

Run fit first. Issue requires its fit.json SHA-256. Neither step reads ion
co-detection labels or baseline predictions. Grading is a separate command.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.v33 import response_judge as judge
from scripts.v33 import response_tree_features as features

PAIR_PATH = Path("data/tmp/v33_ion_pairs_20261211/pairs.parquet")
OUT = Path("data/tmp/v34_response_tree_20261211")
ROUNDS = 260
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 23,
    "max_depth": 7,
    "min_data_in_leaf": 100,
    "lambda_l2": 4.0,
    "max_bin": 63,
    "feature_fraction": 0.75,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "device_type": "cpu",
}


def digest(path):
    return file_digest(path)["sha256"]


def publish(path, data):
    with path.open("x") as out:
        out.write(json.dumps(data, allow_nan=False, indent=2) + "\n")
    return digest(path)


def sources():
    return {
        "code": {p.name: digest(p) for p in (Path(__file__), Path(features.__file__))},
        "projection": judge.PROJECTION,
        "pairs": judge.PAIRS,
    }


def split(pairs):
    require(not any(pairs.null_count().row(0)), "missing roster value")
    held = pairs["fold"].to_numpy() == 0
    for key in ("formula", "component"):
        require(set(pairs[key].filter(held)).isdisjoint(pairs[key].filter(~held)), f"{key} leakage")
    return held


def inputs(issue):
    keys = ["fold", "formula", "component"]
    if issue:
        keys += list(judge.KEYS)
    pairs = pl.read_parquet(checked(PAIR_PATH, judge.PAIRS), columns=keys)
    held = split(pairs)
    require(len(held) == 16850 and held.sum() == 3204, "changed component split")
    table = json.loads(checked(judge.INPUT / "receipt.json", judge.PROJECTION).read_bytes())
    require(table["pairs"] == judge.PAIRS, "wrong data projection")

    def read(key):
        return np.load(checked(judge.INPUT / key, table["files"][key]), mmap_mode="r", allow_pickle=False)

    off = read("off.npy")
    choose = np.repeat(held if issue else ~held, 2)
    scans = np.flatnonzero(choose & (np.diff(off) > 0))
    require(len(scans) == (6408 if issue else 27287), "unexpected empty scans")
    roster = None
    if issue:
        roster = judge.roster_sha256(pairs.filter(held))
        require(roster == judge.ROSTER, "wrong held pair order")
    data = features.design(read("x.npy"), read("q.npy"), off, scans)
    return data, scans, roster


def augment(data, x_wins):
    require(x_wins.shape == (len(data.values),) and x_wins.dtype == bool, "expected one side per scan")
    return np.vstack((data.values, data.swapped())), np.concatenate((x_wins, ~x_wins)).astype(np.uint8)


def margin(model, data):
    def logits(a):
        return model.predict(a, raw_score=True, num_threads=grant())

    return (logits(data.values) - logits(data.swapped())) * 0.5


def fit():
    import lightgbm as lgb

    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "model.txt"
    require(not path.exists() and not (OUT / "fit.json").exists(), "fit already exists")
    bound = sources()
    data, scans, _ = inputs(False)
    # The first member is the acquiring structure only on s. No ordering
    # information is passed to features, including after training augmentation.
    x, y = augment(data, scans % 2 == 0)
    print("training design", x.shape, process(), flush=True)
    params = dict(PARAMS, num_threads=grant())
    model = lgb.train(params, lgb.Dataset(x, label=y, feature_name=list(data.names)), num_boost_round=ROUNDS)
    require(model.current_iteration() == ROUNDS and sources() == bound, "incomplete or changed fit")
    with path.open("x") as f:
        f.write(model.model_to_string())
    result = dict(
        **bound,
        params=params,
        lightgbm=lgb.__version__,
        iterations=ROUNDS,
        train_scans=len(scans),
        features=data.names,
        parity=data.parity.astype(int).tolist(),
        model=digest(path),
        usage=process(),
    )
    print("fit", publish(OUT / "fit.json", result), result["usage"])


def issue(frozen):
    import lightgbm as lgb

    path = OUT / "margins.npy"
    require(not path.exists() and not (OUT / "receipt.json").exists(), "already issued")
    spec = json.loads(checked(OUT / "fit.json", frozen).read_bytes())
    require(all(spec[k] == v for k, v in sources().items()), "fit inputs or code changed")
    require(spec["lightgbm"] == lgb.__version__, "changed scorer version")
    model = lgb.Booster(model_file=str(checked(OUT / "model.txt", spec["model"])))
    data, _, roster = inputs(True)
    require(
        spec["features"] == list(data.names) == model.feature_name()
        and spec["parity"] == data.parity.tolist(),
        "changed feature layout",
    )
    values = margin(model, data).reshape(-1, 2).astype("<f4")
    require(values.shape == (3204, 2) and np.isfinite(values).all(), "wrong margins")
    with path.open("xb") as f:
        np.save(f, values, allow_pickle=False)
    result = dict(fit=frozen, roster=roster, margins=digest(path), usage=process())
    print("receipt", publish(OUT / "receipt.json", result), result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("fit")
    commands.add_parser("issue").add_argument("--frozen", required=True)
    args = parser.parse_args()
    if args.cmd == "fit":
        fit()
    else:
        issue(args.frozen)


if __name__ == "__main__":
    main()
