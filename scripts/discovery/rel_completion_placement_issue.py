"""Nested conditional placement likelihood on authorized, isolated FIT folds."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_placement_model as law
from casmi.inverse import observed_search_model
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_placement_targets as raw
from scripts.discovery.refit_model_data import require

DATA = "2644cc1ae9f28c1fa63197281360bd02d7d150769fce5537add00995781e9899"
ROOT = raw.ROOT.parent / "conditioned"
FAMILIES = ("exchange", "changing")


def binding():
    return dict(
        producer=grammar.digest(__file__),
        input=DATA,
        ancestry=raw.binding(),
        arms=list(law.ARMS),
        families=list(FAMILIES),
        law=grammar.digest(law.__file__),
        gram=grammar.digest(observed_search_model.__file__),
        population="fit",
        allow_evaluation=False,
        allow_promotion=False,
    )


def read(tag, pin):
    meta = json.loads(checked(ROOT / tag / "receipt.json", pin).read_bytes())
    require(meta["binding"] == binding() and meta["stage"] == tag, "unrecognized placement issue")
    return meta


def output(meta, index):
    key = str(index)
    path = ROOT / meta["stage"] / f"{key}.npz"
    with np.load(checked(path, meta["issues"][key]["sha"]), allow_pickle=False) as f:
        return dict(f)


def timing():
    torch.cuda.synchronize()
    return perf_counter()


def upload(x):
    return torch.from_numpy(x).to("cuda", non_blocking=True)


@dataclass(slots=True)
class Design:
    index: int
    metadata: dict
    ptr: np.ndarray
    x: torch.Tensor
    native: torch.Tensor

    @classmethod
    def open(cls, index):
        meta = raw.load(DATA, index, "x")
        obs = upload(meta.pop("features"))
        ptr = np.r_[0, meta["counts"].cumsum()]
        require(ptr[-1] == len(obs), "misaligned placement features")
        lists = law.Lists.of(upload(meta["counts"].astype(np.int64)), len(obs))
        return cls(index, meta, ptr, law.design(obs, lists), obs[:, 0].clone())

    def positions(self, questions):
        return upload(raw.addresses(self.ptr, questions))


def eligible(train, held, labels, exchange):
    """Only the held formula and parent set enter the extrapolation stress."""
    keep = (train["counts"] > 1) & (labels["target"] >= 0) & ((train["rule"] < 0) == exchange)
    away = (~np.isin(train["group"], held["group"])) & (~np.isin(train["parent"], held["parent"]))
    return {"base": keep, "away": keep & away, "synthetic": keep & labels["indexed"]}


def weights(owners):
    return (1.0 / np.bincount(owners)[owners]).astype(np.float32)


def solve(train, held, labels, exchange):
    subsets = eligible(train.metadata, held.metadata, labels, exchange)
    coefficients = train.x.new_zeros((len(law.ARMS) - 1, 64), dtype=torch.float64)
    stats = {}
    for code, keep in subsets.items():
        require(keep.any(), "empty training roster")
        choice = train.positions(keep)
        meas = train.x.index_select(0, choice)
        counts = train.metadata["counts"][keep]
        truth = labels["target"][keep]
        require((truth < counts).all(), "unreachable target")
        lists = law.Lists.of(upload(counts.astype(np.int64)), len(choice))
        context = law.Label.of(lists, upload(truth), upload(weights(train.metadata["owner"][keep])))
        for j, arm in enumerate(law.ARMS[1:]):
            if (arm if arm in subsets else "base") != code:
                continue
            col = law.COLS[arm]
            x = meas[:, col].contiguous()
            coeff, report = law.solve(x, context)
            coefficients[j, col] = coeff
            stats[arm] = dict(choices=len(choice), questions=len(truth), **report)
    return coefficients, stats


def train_one(train, held, dst):
    require(
        (train.index ^ held.index) == 1
        and not np.intersect1d(train.metadata["family"], held.metadata["family"]).size
        and not np.intersect1d(train.metadata["owner"], held.metadata["owner"]).size,
        "family overlap",
    )
    t = timing()
    labels = raw.load(DATA, train.index, "y")
    out = {}
    coefficients = []
    for name in FAMILIES:
        c, report = solve(train, held, labels, name == "exchange")
        coefficients.append(c)
        out[name] = report
    solved = timing()
    scores = torch.full((len(held.native), len(law.ARMS)), torch.nan, device="cuda")
    scores[:, 0] = held.native
    for j, name in enumerate(FAMILIES):
        rows = held.positions((held.metadata["rule"] < 0) == (name == "exchange"))
        x = held.x.index_select(0, rows)
        scores[rows, 1:] = law.apply(x, coefficients[j])
    require(bool(torch.isfinite(scores).all()), "incomplete held prediction")
    result = scores.cpu().numpy()
    done = timing()
    f = dst / f"{held.index}.npz"
    np.savez(f, scores=result, coefficients=torch.stack(coefficients).cpu().numpy())
    return dict(
        fit=train.index,
        predict=held.index,
        solve_s=solved - t,
        predict_s=done - solved,
        rows=len(result),
        sha=grammar.digest(f),
        reports=out,
    )


@torch.inference_mode()
def run(previous):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    stage = "remaining" if previous else "profile"
    ROOT.mkdir(exist_ok=True)
    require(not (ROOT / stage).exists(), "already issued")
    if previous:
        old = read("profile", previous)
        require(set(old["issues"]) == {"0"}, "wrong held pilot")
    with TemporaryDirectory(dir=ROOT) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        results = {}
        with usage.Scope() as scope:
            start = timing()
            for i in range(0, len(raw.BLOCKS) if previous else 2, 2):
                halves = [Design.open(i), Design.open(i + 1)]
                for j in range(2):
                    index = i + j
                    if (index > 0) != bool(previous):
                        continue
                    stats = train_one(halves[j ^ 1], halves[j], dst)
                    results[str(index)] = stats
                    print(index, stats["rows"], stats["solve_s"], stats["predict_s"], flush=True)
                del halves
            cost = dict(
                elapsed_s=timing() - start,
                allocated=torch.cuda.max_memory_allocated() / 2**30,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        grammar.stamp(
            dst / "receipt.json",
            dict(
                binding=binding(),
                stage=stage,
                previous=previous,
                issues=results,
                cost=cost,
                scope=scope.report(),
                usage=usage.process(),
            ),
        )
        dst.rename(ROOT / stage)
    print(cost, usage.process(), scope.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous")
    run(parser.parse_args().previous)
