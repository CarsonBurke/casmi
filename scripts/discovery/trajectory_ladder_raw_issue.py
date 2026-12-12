"""Apply the frozen 39158 likelihood to each position before any ordering."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from numba import njit

from casmi import usage
from scripts.discovery import catalogue_trial, event_fit, refit_model, rel_issue, rel_reader_data
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_ladder_issue as model
from scripts.discovery import trajectory_ladder_raw_archive as arc
from scripts.discovery.refit_model_data import require

ROOT = arc.source.ROOT / "issue"
FIT = "8794252ff4c5ce46ad54566c1f24ea81a781ed2a5e30d3442a83c19d53bd6ec3"
ARMS = model.NAMES


def binding(pin):
    return dict(
        schema="casmi.discovery.raw-ladder-issue.v1",
        fit=FIT,
        arms=list(ARMS),
        input=pin,
        source=arc.binding(),
        support=arc.source.ROLES,
        training=model.trainer.contract(),
        code={m.__name__: data.digest(m.__file__) for m in (model, model.pack, catalogue_trial)},
        producer=data.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def reserve(shard):
    # Resident index, physical row map, single-precision results, plus
    # ragged workspaces measured per cut and observed mark.
    c, h = shard["cap"]
    return shard["bytes"] + 16 * shard["files"]["hit_count"][0] + 4200 * c + 1550 * h


def publish(path, x):
    require(x.dtype == torch.float32 and x.shape[0] == len(ARMS), "wrong physical outputs")
    digest = hashlib.sha256()
    with path.open("xb") as f:
        for row in x:
            for host in catalogue_trial._blocks(row):
                require(np.isfinite(host).all(), "unscored physical output")
                span = memoryview(host)
                digest.update(span)
                f.write(span)
    path.chmod(0o444)
    return arc.seal(path, x.shape[1], digest.hexdigest())


@torch.inference_mode()
def run(mode, pin, scope):
    proof = binding(pin)
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    refit_model.configure()
    start = perf_counter()
    doc, values = arc.load(pin)
    ions = rel_reader_data.upload(values)
    models = event_fit.models(model.trainer, FIT)
    require(tuple(models) == model.trainer.ARMS, "wrong physical readers")
    profile = mode == "profile"
    heaviest = max(range(len(doc["shards"])), key=lambda i: reserve(doc["shards"][i]))
    order = [heaviest] if profile else list(range(len(doc["shards"])))
    load_s = perf_counter() - start
    print("headers", load_s, "shard_estimates", [int(reserve(s) / 2**20) for s in doc["shards"]], flush=True)
    stats = []
    files = []
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        for i in order:
            stamp = perf_counter()
            storage, ids, active, cap = arc.shard(doc, i)
            storage = arc.local(storage)
            store = model.pack.Store(storage, arc.BLOCK)
            upload = perf_counter() - stamp
            values, perf = model.sweep(models, ions, storage, store, ids, active, cap, profile=profile)
            ready = perf_counter()
            if not profile:
                files.append(publish(stage / f"{i}.f32", values))
            record = dict(
                shard=i,
                upload_s=upload,
                **perf,
                write_s=perf_counter() - ready,
                allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
            print("part", record, flush=True)
            stats.append(record)
            del storage, ids, active, store, values
            if i != order[-1]:
                # Captures for the previous ragged shape have been destroyed.
                # Return their heterogeneous buffer sizes to the shared card.
                torch.cuda.empty_cache()
        report = dict(
            load_s=load_s,
            elapsed_s=perf_counter() - start,
            stats=stats,
            scope=scope.report(),
            process=usage.process(),
        )
        if profile:
            print(json.dumps(report, allow_nan=False))
            return
        require(
            binding(pin) == proof and sum(x[0] for x in files) == arc.source.POSITIONS,
            "different issuer or physical coverage",
        )
        report.update(files=files, binding=proof)
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        receipt.chmod(0o444)
        stage.rename(ROOT)
        print(
            "frozen",
            data.digest(ROOT / "receipt.json"),
            report["elapsed_s"],
            report["process"],
            report["scope"],
        )


@njit(cache=True, nogil=True)
def scatter(rows, src, dst):
    start = 0
    for entry in rows:
        n = entry[2]
        q = entry[3]
        for j in range(len(src)):
            for k in range(n):
                dst[j, q + k] = src[j, start + k]
        start += n
    if start != src.shape[1]:
        raise ValueError("physical output gap")


def read(pin, source):
    require(ROOT.resolve() == ROOT.absolute(), "unexpected issue root")
    proof = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 1 << 20))
    doc, _ = arc.load(source)
    require(
        proof["binding"] == binding(source) and len(proof["files"]) == len(doc["shards"]),
        "different issue projection",
    )
    values = np.empty((len(ARMS), arc.source.POSITIONS), np.float32)
    for i, meta in enumerate(proof["files"]):
        path = ROOT / f"{i}.f32"
        count = meta[0]
        fields = arc.arrays(arc.ROOT / str(i), doc["shards"][i]["files"])
        require(
            not path.is_symlink()
            and count == len(fields["hit_count"])
            and path.stat().st_size == count * len(ARMS) * 4
            and data.digest(path) == meta[-1],
            "different physical scores",
        )
        payload = np.memmap(path, np.float32, "r", shape=(len(ARMS), count))
        scatter(fields["entry"], payload, values)
        del fields, payload
    values.setflags(write=False)
    result = {}
    start = 0
    for role, n in arc.source.ROLES.items():
        result[role] = values[:, start : start + n]
        start += n
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("profile", "issue"))
    p.add_argument("--input", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        run(args.mode, args.input, scope)
