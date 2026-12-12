"""Export FIT-only rooted fragments and completion-law parameters for a live deployment."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import analog_memory_portable_bank as bank
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_bank_codec as codec
from scripts.discovery import rel_completion_raw_issue as operator
from scripts.discovery import rel_completion_raw_rank as origin
from scripts.discovery.observed_bundle import require

ROOT = Path("data/tmp/discovery_analog_portable_20261212")
ASSET = ROOT / "completion"


@njit(cache=True)
def flatten(keys, off):
    code = np.empty(off[-1], np.int32)
    for i in range(len(keys)):
        code[off[i] : off[i + 1]] = keys[i, : off[i + 1] - off[i]]
    return code


def parameters(tmp, vocab):
    original, _ = operator.supply.load(vocab)
    shapes = operator.graphs.wide.shape_index(original["inventory"])
    off = np.r_[0, original["length"].cumsum()]
    code = flatten(original["key"], off)
    data = dict(
        code=code,
        off=off,
        source=original["source"],
        freq=original["freq"],
        formula=shapes[0],
        ptr=shapes[1],
        order=shapes[2],
    )
    width = original["key"].shape[1]
    require(
        np.array_equal(original["inventory"][shapes[2]], np.repeat(shapes[0], np.diff(shapes[1]), axis=0)),
        "inventory projection changed",
    )
    for j in range(0, len(data["freq"]), 16384):
        rows = original["key"][j : j + 16384]
        lengths = original["length"][j : j + 16384]
        require(
            np.array_equal(rows[np.arange(width) < lengths[:, None]], code[off[j] : off[j + len(rows)]]),
            "fragment code projection changed",
        )
    del original
    tables = operator.rw.load(operator.calibration.REWIRE)
    data.update({k: tables[k] for k in bank.FIELDS})
    del tables
    for prefix, model in zip(("source", "retention"), origin.fit(), strict=True):
        data.update({f"{prefix}_{key}": value for key, value in vars(model).items()})
    np.savez_compressed(tmp / "fragments.npz", **data)
    return data, width


def build(tmp):
    start = perf_counter()
    vocab = operator.caps.VOCAB
    original, width = parameters(tmp, vocab)
    before = perf_counter()
    packed = operator.supply.packed(vocab)
    ready = perf_counter()
    blocks = []
    with (tmp / "bits.zst").open("xb") as f:
        for start_row in range(0, len(packed), codec.TILE):
            payload, size = codec.encode(packed[start_row : start_row + codec.TILE])
            blocks.append([len(payload), int(size), io.sha(payload)])
            f.write(payload)
    doc = dict(
        schema=bank.FORMAT,
        rows=len(packed),
        width=codec.WIDTH,
        code_width=width,
        tile=codec.TILE,
        blocks=blocks,
        fragments=io.digest(tmp / "fragments.npz"),
        source=dict(vocabulary=vocab, calibration=origin.CALIB, rewire=operator.calibration.REWIRE),
    )
    io.stamp(tmp / "identity.json", doc)
    pin = io.digest(tmp / "identity.json")
    built = perf_counter()
    asset = bank.fragments(tmp, pin)
    for k, v in original.items():
        if k in bank.FIELDS:
            x = asset.tables[bank.FIELDS.index(k)]
        elif hasattr(asset, k):
            x = getattr(asset, k)
        else:
            owner, field = k.split("_")
            x = getattr(asset.models[("source", "retention").index(owner)], field)
        require(np.array_equal(x, v) and x.dtype == v.dtype, "unmatched completion parameter " + k)
    rows = 0
    for values in bank.bits(tmp, pin):
        require(np.array_equal(packed[rows : rows + len(values)], values), "corrupted donor fingerprint")
        rows += len(values)
    require(rows == len(packed), "lost cap rows")
    return dict(
        pin=pin,
        builder=io.digest(__file__),
        reader=io.digest(bank.__file__),
        shapes={k: list(v.shape) for k, v in original.items()},
        sizes={p.name: p.stat().st_size for p in tmp.iterdir()},
        rows=rows,
        parameter_s=before - start,
        assemble_s=ready - before,
        export_s=built - ready,
        check_s=perf_counter() - built,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as folder:
        out = Path(folder) / "export"
        out.mkdir()
        doc = build(out)
        out.rename(ASSET)
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc)
    io.stamp(ROOT / "completion.json", doc)
