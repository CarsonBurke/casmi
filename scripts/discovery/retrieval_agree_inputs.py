"""Pre-decision H1 and NP500 right-side literal and acquisition evidence."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.queries import read_queries
from scripts.discovery import retrieval_v13 as w1
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_retrieval_agree_20261212/observed")
BASE = Path("data/tmp/kaggle_v8_20261128/v7fix-slotfill-append")
PANELS = {
    "h1": (
        (
            Path("data/tmp/lead/h1e2e/mount/test.parquet"),
            "0614e9997c01f7d35ccda995f8255b550316bb983291460d2942da957747956b",
        ),
        (
            Path("data/tmp/lead/h1e2e/run/tree/data/test/queries.parquet"),
            "6512693c38417cb3e590fe95f306ffe808530b2240adfa42e26b6a1c5f8321f4",
        ),
        (
            BASE / "h1/scores/base-slots.parquet",
            "e4e32f028bd19a8b0417e1c447d8e8fe5bbfae02a6413403e17e140e95b5fa11",
        ),
        154,
        76681,
    ),
    "np500": (
        (
            Path("data/bench/np-series/input-v1/blind.parquet"),
            "85c957a4e0c1c23d77378550ba70ef84157e3e2ca78f819469639ad551a127e1",
        ),
        (
            BASE / "np500-blind/right/queries.parquet",
            "dbb4d962049b40f4e7e06ecc901f0d8d89fce29f6a028ebaf5033d099e8fe637",
        ),
        (
            BASE / "np500-right/scores/base-slots.parquet",
            "ec7877f63f8df4da34c42383bfa07f4cced74f286ebd484ee9b91c718739c8ce",
        ),
        500,
        253845,
    ),
}
PROVIDER = "6adf33b242966dfa07578df7ac7bdd58e63372766bcc3f94bd7629b60bf967c9"


def slots(name):
    table = pl.read_parquet(checked(*PANELS[name][2]), columns=["qid", "ik14", "smiles"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    require(len(table) == PANELS[name][4] and table["qid"].n_unique() == PANELS[name][3], "wrong stage slots")
    return table


def prepare(name, mod, root):
    start = perf_counter()
    raw, qpath, _, n, _ = PANELS[name]
    q = read_queries(checked(*qpath)).select(pl.col("qid").cast(pl.Int64), "molecule_id")
    require(len(q) == q["molecule_id"].n_unique() == n, "unexpected acquisition roster")
    scans = (
        pl.scan_parquet(checked(*raw))
        .filter(pl.col("molecule_id").is_in(q["molecule_id"].implode()))
        .select(sorted(mod._RAW))
        .collect()
    )
    selected = root / "scans.parquet"
    scans.write_parquet(selected)
    mapping, sparse = mod.inputs(selected, qpath[0])
    selected.unlink()
    require(len(sparse[0]) == n + 1, "wrong sparse owners")
    names, owner, drawing = mod.key_index(slots(name), mapping)
    active = np.diff(sparse[0])
    print(name, len(names), len(scans), int((active == 0).sum()), perf_counter() - start, flush=True)
    if len(names) > 8192:
        begin = perf_counter()
        first, valid = mod.pack(names.head(8192), grant())
        print(name, "first", perf_counter() - begin, flush=True)
        remaining, ok = mod.pack(names.slice(8192), grant())
        require(valid.all() and ok.all(), "unrepresented drawing")
        packed = np.concatenate((first, remaining))
        del first, remaining
    else:
        raise ValueError("short slate")
    mapping = mapping.sort("owner")
    data = dict(
        qid=mapping["qid"].to_numpy(),
        owner=owner,
        drawing=drawing,
        ptr=sparse[0],
        idx=sparse[1],
        w=sparse[2],
        packed=packed,
    )
    path = root / f"{name}.npz"
    np.savez(path, **data)
    path.chmod(0o400)
    return dict(
        sha256=digest(path),
        names=sha(names.to_numpy().astype("S")),
        literals=len(names),
        rows=len(owner),
        scans=len(scans),
        usable=int((active > 0).sum()),
        sparse=int((active <= 320).sum()),
        seconds=perf_counter() - start,
    )


def load(name, pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    path = ROOT / f"{name}.npz"
    require(
        doc["code"] == digest(__file__)
        and doc["provider"] == PROVIDER
        and digest(path) == doc[name]["sha256"]
        and not path.is_symlink()
        and not path.stat().st_mode & 0o222,
        "wrong pre-decision panels",
    )
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


if __name__ == "__main__":
    ROOT.parent.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT.parent) as tmp:
        path = checked(w1.ROOT / "discovery_provider.py", PROVIDER)
        sys.path.insert(0, str(path.parent.resolve()))
        import discovery_provider as mod

        require(Path(mod.__file__).resolve() == path.resolve(), "wrong portable module")
        report = {name: prepare(name, mod, Path(tmp)) for name in PANELS}
        report.update(
            code=digest(__file__),
            provider=PROVIDER,
            process=usage.process(),
            scope=scope.report(),
            allow_promotion=False,
        )
        (Path(tmp) / "receipt.json").write_text(json.dumps(report, indent=2))
        require(not ROOT.exists(), "occupied release")
        Path(tmp).rename(ROOT)
        print("Inputs", digest(ROOT / "receipt.json"), report)
