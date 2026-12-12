"""Balance the full physical catalogue without opening any score or label."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import catalogue_replay, cleavage_fit, rel_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_ladder_inputs as inputs
from scripts.discovery.refit_model_data import require

ROOT = inputs.ROOT / "plan"
PIN = "60f8d9c29e34678bb7965d254273bb37cdc2886f818e5755c789a49991dfe466"
BLOCK, BATCH = 128, 128


def binding():
    return dict(
        schema="casmi.discovery.trajectory-ladder-plan.v1",
        projection=PIN,
        catalogue=catalogue_replay.RECEIPT_SHA,
        block=BLOCK,
        batch=BATCH,
        producer=data.digest(__file__),
        cost=data.digest(cleavage_fit.__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


@njit(cache=True, nogil=True)
def costs(entries, off, hit_count, block):
    result = np.zeros(((len(hit_count) + block - 1) // block, 2), np.int64)
    i = 0
    for row in entries:
        first = row[1]
        for j in range(first, first + row[2]):
            result[i // block, 0] += off[j + 1] - off[j]
            result[i // block, 1] += hit_count[i]
            i += 1
    return result


def validate(entries, n, addresses, draw):
    require(
        entries.ndim == 2
        and entries.shape[1] == 5
        and entries.dtype == np.int32
        and len(addresses) == len(draw) + 1
        and addresses[0] == 0
        and (entries >= 0).all()
        and (entries[:, 2] > 0).all()
        and np.all(entries[:, 0] < len(draw))
        and int(entries[:, 2].sum()) == addresses[-1] == n < 2**31,
        "invalid physical entry support",
    )
    owner, first, size, out, _ = entries.astype(np.int64).T
    start = addresses[owner]
    require(
        np.array_equal(first - draw[owner], out - start)
        and np.all(out >= start)
        and np.all(out + size <= addresses[owner + 1]),
        "crossed owner or physical prefix",
    )
    order = np.argsort(out)
    require(np.array_equal(out[order], size[order].cumsum() - size[order]), "duplicated or missing position")


def plan(fields, stats):
    bank, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
    validate(fields["entry"], len(fields["hit_count"]), layout.scores, bank.off[bank.group])
    work = costs(fields["entry"], fields["cut_off"], fields["hit_count"], BLOCK)
    total = work.sum(0)
    require(total.tolist() == [stats["physical"], stats["marks"]], "wrong physical workload")
    ids, active, cap = cleavage_fit.schedule(work, 1, BATCH)
    require(
        np.array_equal(np.sort(ids[active]), np.arange(len(work))) and np.all(work[ids].sum(2) <= cap),
        "cost schedule error",
    )
    return ids[0], active[0], cap, (total / np.array(cap) / ids.shape[1]).tolist()


def publish():
    with usage.Scope() as scope, TemporaryDirectory(dir=inputs.ROOT) as scratch:
        stage = Path(scratch) / "plan"
        stage.mkdir()
        fields, proof = inputs.load("receiver", PIN)
        ids, live, cap, utilization = plan(fields, proof["stats"])
        archive = stage / "schedule.npz"
        np.savez(archive, ids=ids, live=live)
        meta = dict(
            binding=binding(),
            sha256=data.digest(archive),
            capacity=cap,
            useful=utilization,
            steps=len(ids),
            process=usage.process(),
            scope=scope.report(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
        require(not ROOT.is_symlink() and not ROOT.exists(), "existing schedule")
        stage.rename(ROOT)
        print(data.digest(ROOT / "receipt.json"), json.dumps(meta))


def load(pin):
    require(ROOT.resolve() == ROOT.absolute(), "unexpected plan path")
    receipt = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 8192))
    require(receipt["binding"] == binding(), "wrong physical schedule")
    archive = ROOT / "schedule.npz"
    require(not archive.is_symlink() and data.digest(archive) == receipt["sha256"], "changed schedule")
    with np.load(archive, allow_pickle=False) as table:
        ids, live = table["ids"], table["live"]
    require(
        ids.shape == live.shape == (receipt["steps"], BATCH)
        and ids.dtype == np.int32
        and live.dtype == bool
        and min(receipt["capacity"]) > 0,
        "wrong schedule shape",
    )
    return ids, live, tuple(receipt["capacity"])


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    publish()
