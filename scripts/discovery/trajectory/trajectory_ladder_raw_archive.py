"""Seal a reusable raw physical index. An independent scorer needs only one shard at once."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import cleavage_fit, rel_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_ladder_inputs as inputs
from scripts.discovery import trajectory_ladder_plan as schedule
from scripts.discovery import trajectory_ladder_raw_build as source
from scripts.discovery.refit_model_data import require

ROOT = source.ROOT / "inputs"
FIELDS = inputs.FIELDS["receiver"]
BOUND = 5_700_000_000
MAX_SLOTS = 81_000_000
BLOCK = schedule.BLOCK
BATCH = schedule.BATCH


def binding():
    return dict(
        schema="casmi.discovery.raw-physical-index.v1",
        source=source.binding(),
        producer=data.digest(__file__),
        planner=data.digest(schedule.__file__),
        schedule=data.digest(cleavage_fit.__file__),
        block=BLOCK,
        batch=BATCH,
        bound=BOUND,
        limit=MAX_SLOTS,
        allow_evaluation=False,
        allow_promotion=False,
    )


def seal(path, n, digest):
    path.chmod(0o444)
    s = path.stat()
    return [n, s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns, digest]


def arrays(root, files, verify=False):
    payload = {}
    require(root.resolve() == root.absolute() and set(files) == set(FIELDS), "noncanonical projection")
    for key, (dtype, tail) in FIELDS.items():
        path = root / key
        n, *identity, expected = files[key]
        require(path.is_file() and not path.is_symlink(), "missing physical projection")
        with path.open("rb") as stream:
            s = os.fstat(stream.fileno())
            require(
                s.st_nlink == 1
                and not s.st_mode & 0o222
                and identity == [s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns]
                and int(np.prod((n, *tail))) * np.dtype(dtype).itemsize == s.st_size,
                "changed physical projection",
            )
            if verify:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "bad physical digest")
            payload[key] = np.memmap(stream, dtype, "r", shape=(n, *tail))
    return payload


def validate(rows, n):
    require(
        rows.ndim == 2
        and rows.shape[1] == 5
        and rows.dtype == np.int32
        and len(rows) > 0
        and np.all(rows[:, :4] >= 0)
        and np.all(rows[:, 2] > 0),
        "malformed physical entries",
    )
    start = rows[:, 3].astype(np.int64)
    width = rows[:, 2].astype(np.int64)
    order = np.argsort(start)
    require(
        width.sum() == n < 2**31 and np.array_equal(start[order], width[order].cumsum() - width[order]),
        "missing or duplicated physical output",
    )


def local(storage):
    """Rewrite only the output offsets for a single compact scoring shard."""
    entry = storage["entry"].copy()
    entry[:, 3] = entry[:, 2].cumsum(dtype=np.int32) - entry[:, 2]
    return dict(storage, entry=entry)


def costs(fields, totals):
    work = schedule.costs(fields["entry"], fields["cut_off"], fields["hit_count"], BLOCK)
    require(work.sum(0).tolist() == totals, "wrong ragged costs")
    ids, live, cap = cleavage_fit.schedule(work, 1, BATCH)
    require(
        np.array_equal(np.sort(ids[live]), np.arange(len(work))) and np.all(work[ids].sum(2) <= cap),
        "wrong physical batch order",
    )
    return ids[0], live[0], cap, (np.array(totals) / np.asarray(cap) / ids.shape[1]).tolist()


class Writer:
    def __init__(self, stage):
        self.stage = stage
        self.receipts = []
        self.sink = None
        self.tiles = []
        self.byte = 0
        self.totals = [0, 0]

    def close(self):
        if self.sink is not None:
            self.sink.__exit__(None, None, None)
            self.sink = None

    def flush(self):
        if self.sink is None:
            return
        s = self.sink
        self.close()
        files = {k: seal(s.root / k, s.shape[k], s.sha[k].hexdigest()) for k in FIELDS}
        fields = arrays(s.root, files)
        order, live, cap, useful = costs(fields, self.totals)
        path = s.root / "order.npz"
        np.savez(path, ids=order, active=live)
        path.chmod(0o444)
        receipt = dict(
            files=files,
            tiles=self.tiles,
            totals=self.totals,
            bytes=self.byte,
            steps=len(order),
            cap=list(cap),
            useful=useful,
            order=data.digest(path),
        )
        print(
            "shard", len(self.receipts), self.byte, s.shape["hit_count"], self.totals, cap, useful, flush=True
        )
        self.receipts.append(receipt)
        self.tiles = []
        self.byte = 0
        self.totals = [0, 0]

    def __call__(self, tile, arrays, stats):
        if self.sink is not None and (
            self.byte + stats["bytes"] > BOUND
            or self.sink.shape["hit_count"] + stats["positions"] > MAX_SLOTS
        ):
            self.flush()
        if self.sink is None:
            path = self.stage / str(len(self.receipts))
            path.mkdir()
            self.sink = inputs.Sink(path, "receiver")
            for name in ("cut_off", "hit_off"):
                self.sink.write(name, np.zeros(1, np.int32))
        s = self.sink
        n = s.shape
        # Entries include signed shifts into the mass stream. Only the
        # sum of this shift and the local alias is an array address.
        arrays["entry"][:, 1] += n["cut_off"] - 1
        arrays["entry"][:, 4] += n["moments"]
        arrays["cut_off"] += n["code"]
        arrays["hit_off"] += n["hits"]
        arrays["code"] += n["signature"]
        for name, value in arrays.items():
            s.write(name, value)
        self.tiles.append(int(tile))
        self.byte += stats["bytes"]
        self.totals[0] += int(stats["physical"])
        self.totals[1] += int(stats["marks"])


def validate_packages(stage, items, stats):
    tiles = np.concatenate([r["tiles"] for r in items])
    require(len(tiles) == stats["tiles"] and np.all(np.diff(tiles) > 0), "repeated native tile")
    rows = np.concatenate([arrays(stage / str(i), x["files"])["entry"] for i, x in enumerate(items)])
    validate(rows, stats["positions"])
    require(
        stats["positions"] == source.POSITIONS
        and np.all(rows[:, 0] < stats["profiles"])
        and np.sum([r["totals"] for r in items], axis=0).tolist() == [stats["physical"], stats["marks"]],
        "wrong physical tally",
    )


def publish(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing projection")
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    proof = binding()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        t0 = perf_counter()
        p = source.Projection.measured(False)
        ready = perf_counter()
        writer = Writer(stage)
        try:
            stats = p.produce(writer)
            writer.flush()
        finally:
            writer.close()
        x = stage / "ions.npy"
        np.save(x, p.virtual.values, allow_pickle=False)
        x.chmod(0o444)
        validate_packages(stage, writer.receipts, stats)
        require(proof == binding(), "changed raw projection policy")
        doc = dict(
            binding=proof,
            stats=stats,
            shards=writer.receipts,
            ions=data.digest(x),
            load_s=ready - t0,
            elapsed_s=perf_counter() - t0,
            process=usage.process(),
            scope=scope.report(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        receipt.chmod(0o444)
        stage.rename(ROOT)
    print("signed", data.digest(ROOT / "receipt.json"), stats, doc["process"], doc["scope"])


def load(pin):
    require(ROOT.resolve() == ROOT.absolute() and len(pin) == 64, "unverified raw input path")
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 1 << 20))
    path = ROOT / "ions.npy"
    require(
        doc["binding"] == binding() and not path.is_symlink() and data.digest(path) == doc["ions"],
        "changed raw source",
    )
    ions = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        ions.shape == (doc["stats"]["profiles"], 96, 16) and ions.dtype == np.float32,
        "wrong virtual measures",
    )
    return doc, ions


def shard(doc, i, verify=False):
    root = ROOT / str(i)
    item = doc["shards"][i]
    fields = arrays(root, item["files"], verify)
    path = root / "order.npz"
    require(not path.is_symlink() and data.digest(path) == item["order"], "wrong raw schedule")
    with np.load(path, allow_pickle=False) as a:
        ids, active = a["ids"], a["active"]
    require(
        ids.shape == active.shape == (item["steps"], BATCH)
        and ids.dtype == np.int32
        and active.dtype == bool
        and min(item["cap"]) > 0,
        "invalid raw schedule",
    )
    return fields, ids, active, tuple(item["cap"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify")
    a = parser.parse_args()
    with usage.Scope() as scope:
        if a.verify:
            doc, _ = load(a.verify)
            validate_packages(ROOT, doc["shards"], doc["stats"])
            for i in range(len(doc["shards"])):
                shard(doc, i, verify=True)
            print("verified", doc["stats"], usage.process(), scope.report())
        else:
            publish(scope)


if __name__ == "__main__":
    main()
