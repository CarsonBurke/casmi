"""Frozen candidate-local ion measurements on 39334 and 39503 exchange positions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import analog_memory_exchange as hydrogen
from scripts.discovery import analog_memory_retention as control
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_completion_raw_shift_order as order
from scripts.discovery.refit_model_data import require

PREVIOUS = dict(
    history="bb649cea5b8c47a004c86249630c839dc1cece826696dfafc99759d727a1d171",
    prospective="b834f2521b450e360424dba41c940011443b6cbf4f64ac40ce8734191cefd02e",
)
PIN = "9125f4bb7e217918ad26e2e773569a9d32dbb20c9961cac0b24b012e9c5aa01e"
H = "560f6f5dc4f0b4d1d1c04cc410f5f026c9b8ea7299302dce5cd3389a57d89439"
ROOT = control.ROOT / "exchange"
NAMES = (*control.kernel.NAMES, *hydrogen.NAMES)
BITS = control.kernel.BITS


def binding(role):
    return dict(
        schema="casmi.discovery.analog-exchange.v1",
        role=role,
        previous=PREVIOUS[role],
        order=PIN,
        projection=H,
        policy="contact",
        names=list(NAMES),
        bits=list(BITS),
        disabled=["rare"],
        promotion=False,
        producer=data.digest(__file__),
        source={
            x.__name__: data.digest(x.__file__)
            for x in (hydrogen, control, control.kernel, order, order.projection, order.pricing)
        },
    )


def check(extra, base, live):
    extra[~live] = 0
    eps = 1e-6
    require(
        np.isfinite(extra).all()
        and np.min(extra) >= 0
        and np.max(extra) < 1 + eps
        and np.all(extra[:, :, 2] <= np.minimum(extra[:, :, 0], extra[:, :, 1]) + eps)
        and np.all(extra[:, :, 3:6] <= base[:, :, 0, None] + eps)
        and np.all(extra[:, :, 6:9] <= base[:, :, 3, None] + eps)
        and np.all(extra[:, :, 9:] <= base[:, :, 4, None] + eps)
        and np.max(np.abs(extra[:, :, 14] - (base[:, :, 4] - base[:, :, 3]))) < eps,
        "calibration or witness subset failure",
    )
    return dict(n=int(live.sum()), mean=extra[live].mean(0, dtype=np.float64).tolist())


def measure(role):
    before = perf_counter()
    previous = control.load(role, PREVIOUS[role])
    pack = order.load(PIN)
    row = {k.removeprefix(role + "_"): v for k, v in pack.items() if k.startswith(role + "_")}
    del pack
    effects, receipt = order.pricing.load(order.PRICES)
    require(
        receipt["binding"]["projection"] == H
        and data.sha(previous["owners"]) == receipt["reports"][role]["owners"]
        and np.array_equal(previous["logits"][:, :128], row["db"])
        and np.array_equal(previous["logits"][:, 128:], row["logits"][0, :, :128])
        and np.array_equal(previous["group"][:, 128:], row["groups"][:, :128]),
        "unmatched catalogue or owner axes",
    )
    generated = row["logits"][order.ARMS.index("contact"), :, 128:]
    stats = {}
    active = np.isfinite(previous["logits"])
    virtual = control.db_source.load(role)["products"]
    second = control.db_k2.load(role, "products", bridge=virtual)
    require(
        np.array_equal(virtual.source.owners, previous["owners"])
        and np.array_equal(virtual.sid[virtual.source.index], row["sid"]),
        "changed catalogue",
    )
    observations = virtual.source.values
    db = hydrogen.assess(virtual, second)
    stats["db"] = check(db, previous["features"][:, :128], active[:, :128])
    del virtual, second
    db_end = perf_counter()
    print("Catalogue", db_end - before, stats["db"]["n"], flush=True)

    virtual, slots, second = control.order.price.data.load(control.SUPPORT, role)
    require(
        np.array_equal(slots, row["old"])
        and np.array_equal(observations, virtual.source.values)
        and np.array_equal(previous["owners"], virtual.source.owners),
        "changed old proposals",
    )
    earlier = hydrogen.assess(virtual, second)
    stats["completion"] = check(earlier, previous["features"][:, 128:], active[:, 128:])
    del virtual, second
    old_end = perf_counter()
    print("Completion", old_end - db_end, stats["completion"]["n"], flush=True)

    virtual, slots, second = order.projection.load(H, role)
    live = np.isfinite(generated)
    require(
        np.array_equal(slots, row["h"])
        and np.array_equal(observations, virtual.source.values)
        and np.array_equal(previous["owners"], virtual.source.owners)
        and np.all(~live | (slots >= 0)),
        "changed exchange proposals",
    )
    shift = hydrogen.assess(virtual, second)
    base, strongest, bits = control.kernel.assess(virtual, second)
    del virtual, second, strongest
    # Same power normalization as control.kernel.normalize, omitting rare
    # since its counts depend on the competing source.
    fragment = (observations[:, :, 0] > 0) & (observations[:, :, 1] > hydrogen.ref.FRAG_MARGIN)
    powers = np.where(fragment, observations[:, :, 3], 0)
    norm = np.sqrt(np.maximum(powers, 0)).sum(1, dtype=np.float64)
    base[:, :, :12] /= np.where(norm > 0, norm, 1)[:, None, None]
    base[~live] = 0
    bits[~live] = 0
    stats["exchange"] = check(shift, base, live)
    effect = np.where(live, effects[role][0], 0.0)
    stats["timings"] = dict(
        db_s=db_end - before, completion_s=old_end - db_end, exchange_s=perf_counter() - old_end
    )
    print("Exchange", stats["timings"]["exchange_s"], stats["exchange"]["n"], flush=True)
    return dict(
        db=db,
        earlier=earlier,
        shift=shift,
        raw=base,
        bits=bits,
        group=row["groups"][:, 128:],
        logits=generated,
        effect=effect,
    ), stats


def issue(role, scope):
    spec = binding(role)
    require(not (ROOT / role).exists(), "previous projection")
    payload, stats = measure(role)
    require(binding(role) == spec, "changed implementation")
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "publish"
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
    print("Released", role, data.digest(ROOT / role / "receipt.json"))


def load(role, pin):
    """DB then H [N,256,C]. Completion is the old 128 private positions from 39334."""
    spec = binding(role)
    root = ROOT / role
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"receipt.json", "columns.npz"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unsigned exchange path",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "different release")
    meta = json.loads(raw)
    require(meta["header"] == spec, "different exchange convention")
    with (root / "columns.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"], "corrupt exchange fields")
        f.seek(0)
        with np.load(f, allow_pickle=False) as archive:
            data = dict(archive)
    earlier = control.load(role, PREVIOUS[role])
    earlier["features"][:, :, NAMES.index("rare")] = 0
    old = np.concatenate((earlier["features"][:, :128], data["db"]), axis=2)
    new = np.concatenate((data["raw"], data["shift"]), axis=2)
    result = dict(
        owners=earlier["owners"],
        features=np.concatenate((old, new), axis=1),
        completion=np.concatenate((earlier["features"][:, 128:], data["earlier"]), axis=2),
        completion_bits=earlier["bits"][:, 128:],
    )
    result.update(
        {
            k: np.concatenate((earlier[k][:, :128], data[k]), axis=1)
            for k in ("group", "logits", "effect", "bits")
        }
    )
    for value in result.values():
        value.setflags(write=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=PREVIOUS)
    with usage.Scope() as scope:
        issue(parser.parse_args().role, scope)
    print(usage.process(), scope.report())
