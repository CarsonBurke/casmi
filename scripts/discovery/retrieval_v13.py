"""Authenticated W1 drawing projection without score or answer access."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import fingerprint
from scripts.discovery import historical_exposure_stats as history
from scripts.discovery import incumbent_transfer as archive
from scripts.discovery import refit_structure_build as encoder
from scripts.discovery import retrieval_v13_bits as bits
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt
from scripts.v33.masked_policy import opaque

ROOT = Path("data/tmp/discovery_retrieval_v13_20261212")
PACK = ROOT / "pack"


def axes():
    people = pl.read_parquet(checked(history.ROOT / "ledger.parquet", history.SHA), columns=["qid", "uid"])
    ids = np.asarray([opaque(v) for v in people["uid"]])
    order = ids.argsort()
    people = people[order].with_row_index("owner")
    slots = (
        pl.scan_parquet(checked(archive.ROOT / "v13_slates.parquet", archive.SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(people["qid"].implode()))
        .select("qid", "ik14", "smiles")
        .collect()
        .join(people.select("qid", "owner"), on="qid", how="left", maintain_order="left", validate="m:1")
    )
    require(
        len(people) == 845 and len(slots) == 421417 and not any(slots.null_count().row(0)), "wrong W1 slots"
    )
    unique = slots["smiles"].unique(maintain_order=True)
    loc = (
        slots.select("smiles")
        .join(
            unique.to_frame().with_row_index("drawing"),
            on="smiles",
            how="left",
            maintain_order="left",
            validate="m:1",
        )["drawing"]
        .to_numpy()
    )
    require(unique.gather(loc).equals(slots["smiles"]), "drawing map changed")
    return ids[order], slots, unique, loc


def binding(ids, slots, unique, loc):
    return dict(
        schema="casmi.discovery.w1.duplex-pack.v1",
        roster=history.SHA,
        archive=archive.SLATES,
        code=digest(__file__),
        encoder=digest(encoder.__file__),
        gather=digest(bits.__file__),
        qid=sha(slots["qid"].to_numpy()),
        key=sha(slots["ik14"].to_numpy().astype("S")),
        ids=sha(ids),
        mapping=sha(loc),
        names=sha(unique.to_numpy().astype("S")),
        shape=[len(unique), 1152],
        allow_promotion=False,
    )


def pack(profile):
    ROOT.mkdir(exist_ok=True)
    begin = perf_counter()
    inputs = axes()
    proof = binding(*inputs)
    names = inputs[2]
    print("Axis", len(names), perf_counter() - begin, flush=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        root = Path(tmp)
        target = root / "presence.u8"
        packed = np.memmap(target, mode="w+", shape=tuple(proof["shape"]), dtype=np.uint8)
        for store, counts, output in (
            (chem.morgan_cache(), False, packed[:, :256]),
            (fingerprint.fp_cache(), True, packed[:, 256:]),
        ):
            start = perf_counter()
            rows = store.rows(names, workers=grant())
            print("Resolved", str(store.root), len(rows), perf_counter() - start, flush=True)
            selected = np.arange(min(8192, len(rows))) if profile else np.arange(len(rows))
            then = perf_counter()
            valid = bits.gather(store, rows[selected], output[: len(selected)])
            print("Packed", len(selected), valid.sum(), perf_counter() - then, flush=True)
            require(valid.all(), "empty drawing features")
            check = names.head(256)
            actual = np.empty((len(check), output.shape[1]), np.uint8)
            encoder._packed(check, store, actual, counts)
            require(np.array_equal(actual, output[: len(check)]), "different packed presence")
        if profile:
            return
        packed.flush()
        target.chmod(0o400)
        (root / "receipt.json").write_text(json.dumps(dict(binding=proof, sha256=digest(target)), indent=2))
        require(not PACK.exists(), "already packed")
        root.rename(PACK)
        print("Frozen", digest(PACK / "receipt.json"))


def load(pin):
    doc = read_receipt(PACK / "receipt.json", pin)
    inputs = axes()
    proof = binding(*inputs)
    target = PACK / "presence.u8"
    require(
        proof == doc["binding"]
        and target.stat().st_size == np.prod(proof["shape"])
        and not target.is_symlink()
        and not target.stat().st_mode & 0o222
        and digest(target) == doc["sha256"],
        "changed W1 cache",
    )
    return (*inputs, np.memmap(target, mode="r", shape=tuple(proof["shape"]), dtype=np.uint8))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("profile", "pack"))
    with usage.Scope() as scope:
        pack(p.parse_args().command == "profile")
    print(usage.process(), scope.report())
