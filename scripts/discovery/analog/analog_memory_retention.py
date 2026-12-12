"""Freeze pre-physical and measured support for every already-issued 39334 candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import analog_memory_retention as kernel
from scripts.discovery import (
    observed_physical_resolve as db_source,
)
from scripts.discovery import (
    observed_two_channel_issue as db_k2,
)
from scripts.discovery import (
    observed_two_channel_release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    rel_completion_raw_k2_rank as order,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_analog_raw_20261212/retention")
PIN = "cd60390690ef57c1a3e931f895f5c7bb205f4550c9c341c8930e1b79cde908ad"
SUPPORT = "17153f23d6f98aee006e48ded4671502fbe94bd4d64befb17f9d18a21e194e46"
POLICY = "independent.free.train"


def binding(role):
    require(role in ("history", "prospective"), "unsupported evaluation population")
    return dict(
        schema="casmi.discovery.analog-retention.v1",
        role=role,
        order=PIN,
        novel=SUPPORT,
        policy=POLICY,
        extension=db_source.PIN,
        stored=observed_two_channel_release.PIN,
        effects=order.EFFECTS,
        features=list(kernel.NAMES),
        bits=list(kernel.BITS),
        producer=data.digest(__file__),
        promotion=False,
        code={
            m.__name__: data.digest(m.__file__)
            for m in (kernel, db_source, db_k2, order, order.price, order.price.data)
        },
    )


def measure(role):
    start = perf_counter()
    pack = order.load(PIN)
    row = {k.removeprefix(role + "_"): x for k, x in pack.items() if k.startswith(role + "_")}
    del pack
    effects, doc = order.price.load(order.EFFECTS)
    require(doc["binding"]["inputs"] == SUPPORT, "different correction receipt")
    logits = np.column_stack((row["db"][0], row["logits"][order.ARMS.index(POLICY)]))
    live = np.isfinite(logits)
    catalog = db_source.load(role)["products"]
    db = catalog.source
    require(
        np.array_equal(db.sid[db.index], row["sid"])
        and data.sha(db.owners) == doc["reports"][role]["owners"]
        and np.array_equal(row["sid"] >= 0, live[:, :128]),
        "different issued catalogue",
    )
    k2 = db_k2.load(role, "products", bridge=catalog)
    ready = perf_counter()
    primary, first, mask = kernel.assess(catalog, k2)
    db_stats = dict(
        bridges=len(catalog.hits),
        secondary=len(k2.hits),
        load_s=ready - start,
        compute_s=perf_counter() - ready,
    )
    print("Listed", db_stats, flush=True)
    del catalog, k2
    begin = perf_counter()
    generated, slots, extra = order.price.data.load(SUPPORT, role)
    require(
        np.array_equal(row["slots"], slots)
        and np.array_equal(generated.source.values, db.values)
        and np.array_equal(generated.source.owners, db.owners)
        and np.all(~live[:, 128:] | (slots >= 0)),
        "unaligned measured examples",
    )
    measured = perf_counter()
    secondary, second, mask2 = kernel.assess(generated, extra)
    estimate = dict(
        bridges=len(generated.hits),
        secondary=len(extra.hits),
        load_s=measured - begin,
        compute_s=perf_counter() - measured,
    )
    print("Generated", estimate, flush=True)
    del generated, extra
    group = np.column_stack((db.groups, row["group"]))
    features = np.concatenate((primary, secondary), axis=1)
    bits = np.concatenate((mask, mask2), axis=1)
    expected = np.where(live[:, :128], row["db"][0], 0)
    effect = np.column_stack((expected - np.where(live[:, :128], db.scores, 0), effects[role][0]))
    effect[~live] = 0
    kernel.normalize(group, live, db.values, first, second, features)
    features[~live] = 0
    bits[~live] = 0
    require(
        (group[live] >= 0).all()
        and np.isfinite(features).all()
        and np.isfinite(effect).all()
        and np.max(features[:, :, :5]) <= 1.00001
        and np.max(np.abs(features[:, :, 6] - features[:, :, 7] - features[:, :, 8])) < 1e-5
        and np.array_equal(np.bitwise_or(bits[:, :, 0], bits[:, :, 1]), bits[:, :, 2]),
        "bad occupancy or score",
    )
    stats = dict(db=db_stats, novel=estimate, live=int(live.sum()), elapsed=perf_counter() - start)
    return dict(
        group=group, features=features, bits=bits, logits=logits, effect=effect, owners=db.owners
    ), stats


def issue(role, scope):
    spec = binding(role)
    require(not (ROOT / role).exists(), "previous read")
    payload, stats = measure(role)
    ROOT.mkdir(parents=True, exist_ok=True)
    require(binding(role) == spec, "changed read")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "frozen"
        stage.mkdir()
        np.savez(stage / "columns.npz", **payload)
        doc = dict(
            header=spec,
            stats=stats,
            sha256=data.digest(stage / "columns.npz"),
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT / role)
    print("Frozen", role, data.digest(ROOT / role / "receipt.json"), stats["live"], stats["elapsed"])


def load(role, pin):
    spec = binding(role)
    root = ROOT / role
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"receipt.json", "columns.npz"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "untrusted projection",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "unverified frozen projection")
    doc = json.loads(raw)
    require(doc["header"] == spec, "changed retention read")
    with (root / "columns.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "different price projection")
        f.seek(0)
        with np.load(f, allow_pickle=False) as x:
            return dict(x)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("history", "prospective"))
    args = p.parse_args()
    with usage.Scope() as scope:
        issue(args.role, scope)
    print(usage.process(), scope.report())
