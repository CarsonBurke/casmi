"""The frozen W1 tree's `casmi.rank` (unchanged; run with PYTHONPATH = W1 tree), made resumable across time-limited
jobs: each fold booster is saved to FOLDS_DIR the moment it finishes training, and a rerun with the same arguments
loads the saved folds instead of training them. W1's rank has no resume, and a full guided-pool stage 1 runs past one
15-minute mlq job.

Exactness: `fit_oof` builds every fold's dataset as before (features are unchanged), and only `lgb.train` is
wrapped. A booster's text dump round-trips its leaf values exactly, so a loaded fold scores as the in-memory one
would. A receipt (arguments and input file sizes/mtimes) beside the saved folds refuses to resume a different fit.

    rank_resumable.py FOLDS_DIR -- <casmi.rank args>
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb

import casmi.rank as R


def main():
    i = sys.argv.index("--")
    folds_dir, args = Path(sys.argv[1]), sys.argv[i + 1:]
    inputs = sorted({a for a in args if Path(a).is_file()})
    receipt = {"args": args, "inputs": {a: [Path(a).stat().st_size, Path(a).stat().st_mtime_ns] for a in inputs}}
    folds_dir.mkdir(parents=True, exist_ok=True)
    rpath = folds_dir / "receipt.json"
    if rpath.exists():
        assert json.loads(rpath.read_text()) == receipt, f"{folds_dir} holds folds of a different fit"
    else:
        rpath.write_text(json.dumps(receipt, indent=1))

    made = iter(range(1 << 30))
    dataset = R._dataset

    def tagged(*a, **kw):  # fit_oof builds the fold datasets in fold order
        d = dataset(*a, **kw)
        d.ws_fold = next(made)
        return d

    def train(params, d, num_boost_round):
        path = folds_dir / f"fold{d.ws_fold}.txt"
        if path.exists():
            print(f"fold {d.ws_fold}: loaded {path}", flush=True)
            return lgb.Booster(model_file=str(path))
        b = lgb.train(params, d, num_boost_round=num_boost_round)
        tmp = path.with_name("." + path.name)
        b.save_model(tmp)
        tmp.replace(path)
        print(f"fold {d.ws_fold}: trained and saved", flush=True)
        return b

    R._dataset = tagged
    R.lgb = type("lgb_resumable", (), {"train": staticmethod(train), "Dataset": lgb.Dataset, "Booster": lgb.Booster})
    sys.argv = ["casmi.rank", *args]
    R.main()


if __name__ == "__main__":
    main()
