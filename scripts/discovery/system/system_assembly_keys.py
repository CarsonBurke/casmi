"""Post-freeze canonical keys. Never alter a charged slot because two structures share a key."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery.assembly_union import LIMIT
from scripts.discovery.system_queries import QUERY, order_digest
from scripts.discovery.system_queries import ROOT as QUERY_ROOT

ROOT = Path("data/tmp/discovery_system_assembly_20261211")
SCORES = "75028e07719613e1c9baeea9443eb10b45df7ddd32978143662b89960d8554a5"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def scores():
    proof = json.loads(checked(ROOT / "scores.json", SCORES).read_bytes())
    doc = json.loads(checked(QUERY_ROOT / "release.json", proof["query"]).read_bytes())
    scans = checked(QUERY_ROOT / QUERY, doc["outputs"][QUERY]["sha256"])
    owners = pl.read_parquet(scans, columns=["molecule_id"])["molecule_id"].unique(maintain_order=True)
    require(
        len(owners) == proof["owners"] == 845
        and owners.is_sorted()
        and order_digest(owners) == proof["order_sha256"] == doc["order_sha256"],
        "owner order",
    )
    frame = pl.read_parquet(checked(ROOT / "ranked.parquet", proof["outputs"]["ranked.parquet"]["sha256"]))
    require(
        frame.equals(frame.sort("molecule_id", "rank"))
        and not frame["smiles"].null_count()
        and frame["molecule_id"].is_in(owners.implode()).all()
        and frame.select((pl.col("rank") == pl.col("rank").cum_count().over("molecule_id")).all()).item()
        and len(frame) == proof["candidates"]
        and "mk" not in frame.columns,
        "invalid score axis",
    )
    return proof, owners, frame


def pad_prefix(owners, frame):
    grid = owners.to_frame().join(
        pl.DataFrame({"rank": pl.Series(range(1, LIMIT + 1), dtype=frame.schema["rank"])}), how="cross"
    )
    result = grid.join(frame, on=["molecule_id", "rank"], how="left", validate="1:1", maintain_order="left")
    require(result.drop_nulls("smiles").equals(frame), "slot drift")
    return result


def attach(frame, keys):
    require(keys.shape == (len(frame),) and keys.dtype == np.dtype("S14"), "metric key axis")
    labels = [value.decode("ascii") if value else None for value in keys]
    require(all(not k or (len(k) == 14 and k.isalpha() and k.isupper()) for k in labels), "bad metric key")
    return frame.with_columns(pl.Series("mk", labels, dtype=pl.String))


def run():
    destination = ROOT / "release.json"
    output = ROOT / "top25.parquet"
    require(not destination.exists() and not output.exists(), "existing key release")
    with usage.Scope() as scope:
        proof, owners, frame = scores()
        top = frame.filter(pl.col("rank") <= LIMIT)
        counts = {}
        keys = MetricKeys().keys(top["smiles"].to_list(), workers=grant(), chunk=8, counts=counts)
        result = pad_prefix(owners, attach(top, keys))
        result.write_parquet(output)
        require(pl.read_parquet(output).equals(result), "changed output")
    report = {
        **{
            k: proof[k]
            for k in (
                "query",
                "masks",
                "order_sha256",
                "fit",
                "graph",
                "owners",
                "denominator",
                "roles",
                "role_weights",
                "coefficient",
            )
        },
        "scores": SCORES,
        "builder": receipt.file_digest(Path(__file__)),
        "counts": counts,
        "rows": len(result),
        "slots": int(result["smiles"].count()),
        "keyed": int(result["mk"].count()),
        "outputs": {output.name: receipt.file_digest(output)},
        "allow_promotion": False,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(destination, report)
    print(receipt.file_digest(destination)["sha256"], report)


if __name__ == "__main__":
    run()
