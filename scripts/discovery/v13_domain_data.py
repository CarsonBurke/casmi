"""Project the four original pre-guided Stage A columns on the exposed tims roster."""

import hashlib
import json
from pathlib import Path

import polars as pl

from casmi import usage

ROOT = Path("data/tmp/discovery_v13_domain_20261212")
BASE = Path("data/eval_v2")
OVERLAY = Path("data/kaggle/casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix")
MODELS = OVERLAY / "data/models"
CKPT = MODELS / "inverse.pt"
QUERY = Path("data/splits/queries.parquet")
LEDGER = ROOT.parent / "historical_exposure_20261211/ledger.parquet"
FAMILY = ROOT.parent / "ranker_20261121/queries.parquet"
PINS = {
    QUERY: "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f",
    LEDGER: "06e12c1992355c9eef0780d87e976a42fa0fc50c10fd335e7c6a35e650a2641e",
    FAMILY: "90f17e92e6f2d16b6cdc62c33df03072dbe5e5ccbe5a530d079d455b4b5c88bc",
    CKPT: "844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7",
}
TABLES = dict(pool="pool", native="scores/inv_v3_frag", analog="scores/analogs_k", library="scores/library_k")
INV = [f"{x}_{a}" for x in ("inv", "xe", "joint") for a in ("mean", "max")]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, pin):
    if sha(path) != pin:
        raise ValueError(path)
    return path


def query():
    roster = pl.read_parquet(check(LEDGER, PINS[LEDGER]), columns=["qid", "masked_c3"])
    q = (
        pl.read_parquet(check(QUERY, PINS[QUERY]), columns=["pool", "cls", "spectra"])
        .with_row_index("qid")
        .join(roster, on="qid", validate="1:1", maintain_order="left")
        .filter((pl.col("pool") == "np") | pl.col("masked_c3"))
    )
    assert (
        q.height == 337
        and set(q["pool"]) == {"np", "e180"}
        and q["masked_c3"].sum() == 238
        and q["qid"].is_sorted()
    )
    return q


def publish(path, scope, **data):
    with path.open("x") as f:
        json.dump(
            dict(data, process=usage.process(), scope=scope.report()),
            f,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    print(path, sha(path), scope.report(), usage.process(), flush=True)


def run():
    q = query()
    ROOT.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        files = {}
        for name, part in TABLES.items():
            src = BASE / (part + ".parquet")
            path = ROOT / (name + ".parquet")
            t = pl.scan_parquet(src).filter(pl.col("qid").is_in(q["qid"].implode()))
            if name == "pool":
                t = t.drop("is_true", "pc_sids")
            t.sink_parquet(path, row_group_size=65536)
            n = pl.scan_parquet(path).select(pl.len()).collect().item()
            if name != "library":
                assert n == 4820758
            files[name] = dict(rows=n, sha=sha(path), source=sha(src), bytes=path.stat().st_size)
            print(name, files[name], flush=True)
        check(CKPT, PINS[CKPT])
    publish(
        ROOT / "data.json", scope, code=sha(__file__), files=files, pins={str(k): v for k, v in PINS.items()}
    )


if __name__ == "__main__":
    run()
