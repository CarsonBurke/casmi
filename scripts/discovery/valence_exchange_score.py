"""Price the signed graph release once per owner at the 40125 Structure checkpoint."""

import argparse

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import valence_exchange as src
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def ledger(pin):
    root = src.ROOT / "proposals"
    doc = read_receipt(root / "receipt.json", pin)
    require(doc["binding"] == src.binding() and not doc["promotion"], "foreign generator")
    x = src.io.load(root / "ledger.npz", doc["ledger"])
    require(
        np.array_equal(np.sort(x.rows), np.arange(1438))
        and x.ptr.shape == (1439,)
        and x.ptr[0] == x.off[0] == 0
        and (np.diff(x.ptr) >= 0).all()
        and (np.diff(x.off) > 0).all()
        and len(x.sk) == len(x.mode) == len(x.off) - 1 == x.ptr[-1]
        and np.isin(x.mode, [0, 1, 2]).all()
        and np.bincount(x.mode).tolist() == doc["counts"],
        "misaligned output",
    )
    return doc, x


def score(pin):
    import torch

    from scripts.discovery import observed_writer_query as q
    from scripts.discovery import observed_writer_release as release

    doc, x = ledger(pin)
    path = checked(src.ROOT / "proposals" / "bits", doc["bits"])
    features = np.memmap(path, mode="c", dtype=np.uint8).reshape(-1, src.prod.g.WIDTH)
    require(len(features) == len(x.mode), "incomplete projection")
    torch.set_float32_matmul_precision("highest")
    with q.reader(q.DEV) as reader:
        ref = reader.proof["reports"]
        require(
            ref[src.ROLE]["owners"] == doc["owners"] and ref[src.ROLE]["n"] == len(x.rows), "foreign exposure"
        )
        offset = sum(ref[r]["n"] for r in q.DEV[: q.DEV.index(src.ROLE)])
        owner = np.repeat(x.rows + offset, np.diff(x.ptr))
        native = reader(features, owner, np.arange(len(owner), dtype=np.int32))
    return dict(
        proposals=pin,
        scores=src.io.save(src.ROOT / "scores.npz", native=native),
        code=digest(__file__),
        authority=release.PINS[q.DEV],
        query=digest(q.__file__),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        offers=len(native),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        report = score(parser.parse_args().pin)
        print(report, flush=True)
        src.io.publish(src.ROOT / "prices.json", scope, **report)
