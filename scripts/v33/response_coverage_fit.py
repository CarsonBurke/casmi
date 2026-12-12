"""Compare the 48-peak calibration with eligible or full-scan support on fixed fit components."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_fit as fit
from scripts.v33 import physical_correction_judge as judge
from scripts.v33 import response_coverage as coverage

INVENTORY_SHA = "98303850c09a34280f62fc576e8a68c64d7a22be86880b720730c44a6af3701e"
MODEL = coverage.ROOT / "frozen.json"
REFITS = ("eligible", "packed", "nested")


@dataclass(frozen=True)
class Projection:
    baseline: np.ndarray
    g: np.ndarray
    off: np.ndarray
    extra: np.ndarray
    full: np.ndarray
    code: np.ndarray

    def check(self):
        require(
            self.full.dtype == self.off.dtype == np.int64
            and self.full.shape == self.off.shape
            and self.full[0] == 0
            and self.full[-1] == len(self.code)
            and (np.diff(self.full) >= 0).all(),
            "wrong packed axis",
        )
        require(
            self.code.shape == (self.full[-1],) and self.code.dtype == np.uint8 and (self.code <= 2).all(),
            "wrong partition codes",
        )
        require(
            np.array_equal(np.r_[0, np.cumsum(self.code == 0)][self.full], self.off),
            "selected rows shifted across scans",
        )
        require(
            self.extra.shape == (len(self.code) - len(self.baseline), 2, 14)
            and self.extra.dtype == np.float32,
            "wrong appended columns",
        )

    def take(self, ids):
        """Restore original position order, including interleaved selected and excluded peaks."""

        def rows(off):
            lengths = off[ids + 1] - off[ids]
            bounds = np.r_[0, np.cumsum(lengths)]
            positions = np.repeat(off[ids] - bounds[:-1], lengths) + np.arange(bounds[-1])
            return positions, bounds

        require(
            ids.ndim == 1 and len(ids) and ids.min() >= 0 and ids.max() < len(self.g), "invalid scan index"
        )
        full, bounds = rows(self.full)
        old, old_bounds = rows(self.off)
        added, _ = rows(self.full - self.off)
        code, g = self.code[full], self.g[ids]
        obs = np.empty((len(full), 2, 16), np.float32)
        obs[code == 0] = self.baseline[old]
        obs[code != 0, :, :14] = self.extra[added]
        obs[code != 0, :, 14:] = np.repeat(g[:, :, 1::-1], np.diff(bounds - old_bounds), axis=0)
        return obs, g, bounds, code


def read(extension_sha):
    root = coverage.EXT
    ext = json.loads(checked(root / "receipt.json", extension_sha).read_bytes())
    inventory = json.loads(checked(coverage.INVENTORY, INVENTORY_SHA).read_bytes())
    require(
        ext["schema"] == "casmi.v33.response_coverage.v1"
        and ext["binding"] == inventory["binding"]
        and ext["binding"]["base"] == fit.RECEIPT
        and tuple(ext["channels"]) == pc.OBS[:14],
        "wrong source lineage",
    )

    def load(key):
        return np.load(checked(root / key, ext["files"][key]), mmap_mode="r", allow_pickle=False)

    pairs, obs, g, off = fit.read()
    data = Projection(obs, g, off, load("extra.npy"), load("off.npy"), load("code.npy"))
    data.check()
    require(np.bincount(data.code).tolist() == inventory["sizes"], "partition prevalence changed")
    return pairs, data


def bindings(extension_sha):
    return dict(
        extension=extension_sha,
        inventory=INVENTORY_SHA,
        base_model=judge.MODEL_SHA,
        baseline=fit.bindings(),
        fit=fit.digest(Path(__file__)),
    )


def baseline_model():
    model = json.loads(checked(fit.MODEL, judge.MODEL_SHA).read_bytes())
    require(model["bindings"] == fit.bindings() and model["fit_pairs"] == 13646, "baseline drift")
    return model


def subsets(obs, g, bounds, code):
    """Global Forward channels stay fixed even when no local rows qualify."""
    for name, last in (("base", 0), ("eligible", 1), ("packed", 2)):
        if last == 2:
            yield name, (obs, g, bounds)
        else:
            keep = code <= last
            yield name, (obs[keep], g, np.r_[0, np.cumsum(keep)][bounds])


def nested(names, base, eligible):
    """Keep the exact 48 coordinates and learn an additional signed correction for the change."""
    local = pc.arm_indices(names, "conditional")
    local[:4] = False
    require(np.array_equal(base[:, :4], eligible[:, :4]), "changed global scores")
    added = tuple("conditional.change." + k for k, yes in zip(names, local, strict=True) if yes)
    return names + added, np.column_stack([base, eligible[:, local] - base[:, local]])


def extract(data, ids, block=768):
    """Only reduce selected scans. Check swap and single-scan invariance on each block."""
    chunks = {}
    counts = {}
    swaps = 0
    for start in range(0, len(ids), block):
        args = data.take(ids[start : start + block])
        for name, (obs, g, bounds) in subsets(*args):
            names, x, tally = pc.features(obs, g, bounds)
            take = min(len(g), 4)
            n, z, _ = pc.features(obs[: bounds[take], ::-1], g[:take, ::-1], bounds[: take + 1])
            require(n == names and np.array_equal(z, -x[:take]), "swap or cross-scan contamination")
            swaps += take
            chunks.setdefault(name, []).append(x)
            for key, v in tally.items():
                counts.setdefault(name, {}).setdefault(key, []).append(v)
    x = {a: np.concatenate(v) for a, v in chunks.items()}
    tally = {a: {k: np.concatenate(v) for k, v in row.items()} for a, row in counts.items()}
    unchanged = tally["eligible"]["selected"][:, 0] == tally["base"]["selected"][:, 0]
    require(np.array_equal(x["base"][unchanged], x["eligible"][unchanged]), "unaffected input drift")
    for key, a, b in (("tail", "eligible", "base"), ("outside", "packed", "eligible")):
        tally[key] = {k: v - tally[b][k] for k, v in tally[a].items()}
        require(all((v >= 0).all() for v in tally[key].values()), "ion count not additive")
    arms = {k: (names, v) for k, v in x.items()}
    arms["nested"] = nested(names, x["base"], x["eligible"])
    return arms, tally, swaps


def train(extension_sha):
    require(not MODEL.exists(), "fit already frozen")
    base = baseline_model()
    pairs, data = read(extension_sha)
    p, ids = fit.split(pairs, False)
    require(len(p) == 13646 and not (p["fold"] == 0).any(), "held pairs in fit")
    arms, tally, swaps = extract(data, ids)
    names, x = arms["base"]
    require(list(names) == base["columns"], "baseline feature order")
    rms = np.sqrt(np.mean(x * x, axis=0))
    require(
        np.allclose(np.where(rms > 1e-8, rms, 1.0), base["scale"], rtol=1e-12, atol=1e-12),
        "changed fit baseline",
    )
    near = p["similarity"].to_numpy() >= 0.5
    y = np.where(ids % 2 == 0, 1.0, -1.0)
    weights = np.repeat(np.where(near, 4.0, 1.0), 2)
    models = {k: pc.train(*arms[k], y, weights) for k in REFITS}
    artifact = dict(
        models=models,
        swaps=swaps,
        pairs=len(p),
        bindings=bindings(extension_sha),
        near={k: fit.incidence(row, near) for k, row in tally.items()},
    )
    with MODEL.open("x") as out:
        json.dump(artifact, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")
    return dict(
        model_sha=fit.digest(MODEL),
        swaps=swaps,
        pairs=len(p),
        iters={k: m["arms"]["conditional"]["iterations"] for k, m in models.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension_sha")
    args = parser.parse_args()
    with Scope() as scope:
        report = train(args.extension_sha)
    print(json.dumps(dict(report, usage=process(), scope=scope.report()), allow_nan=False))
