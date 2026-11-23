"""Read fixed catalogue priors on the Enveda panel's complete truth-formula windows."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.bench.build import take_rows
from casmi.cache import locked
from casmi.e2s.isomers import COCONUT, LOTUS, IsomerStore
from casmi.eval.report import prior_score
from casmi.metric import grouped_rr


def measure(data: Path, queries: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    groups = [store.group(formula) for formula in queries["formula"]]
    rows = np.concatenate([np.arange(g.start, g.stop, dtype=np.int32) for g in groups])
    db_rows = store.db_row[rows]
    order = np.argsort(db_rows)
    database = data / "db/structures.parquet"
    db = store.meta["database"]
    stat = database.stat()
    if stat.st_size != db["bytes"] or stat.st_mtime_ns != db["mtime_ns"]:
        raise ValueError("database file no longer matches the isomer store row index")
    features = pl.from_arrow(take_rows(
        database, ["pc_literature", "pc_patents", "pc_synonyms"], db_rows[order], batch_size=1 << 17
    ))
    popularity = np.empty(len(rows), dtype=np.float64)
    popularity[order] = features.select(prior_score().alias("prior"))["prior"].to_numpy()
    np_priority = ((store.flags[rows] & (COCONUT | LOTUS)) != 0)
    start = 0
    report = []
    for (qid, truth_row), group in zip(queries.select("qid", "catalogue_row").iter_rows(), groups, strict=True):
        size = group.stop - group.start
        end = start + size
        identity = store.ident[group.start:group.stop] - group.start
        reps = identity == np.arange(size)
        truth = (np.arange(size) + group.start)[reps] == truth_row
        if np.sum(truth) != 1 or reps.sum() != group.reps:
            raise ValueError(f"{qid} has no unique catalogue witness")
        native = popularity[start:end]
        member = np_priority[start:end]
        np_first = native + 1000.0 * member
        heads = [np.full(size, -np.inf) for _ in range(3)]
        for values, best in zip((native, member, np_first), heads, strict=True):
            np.maximum.at(best, identity, values)
        rr = [grouped_rr(np.array([0]), truth, best[reps])[0] for best in heads]
        report.append((qid, size, group.reps, int(member.sum()), heads[0][reps][truth][0], *rr))
        start = end
    out = pl.DataFrame(
        report,
        schema={"qid": pl.UInt32, "drawings": pl.UInt32, "identities": pl.UInt32, "np_member_drawings": pl.UInt32,
                "truth_pop": pl.Float64, "popularity_rr": pl.Float64, "np_member_rr": pl.Float64,
                "np_first_rr": pl.Float64},
        orient="row",
    )
    return out, {
        "isomers_build": store.meta["build"], "database": db,
        "physical_drawings": len(rows), "metric_identities": int(out["identities"].sum()),
        "median_identities": out["identities"].median(),
        "rr": out.select(pl.col("popularity_rr", "np_member_rr", "np_first_rr").mean()).row(0, named=True),
        "np_first_definition": "NP membership first, descending PubChem prior within each membership tier",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    split = args.split.resolve()
    frozen = json.loads((split / "manifest.json").read_text())
    query_path = split / "queries.parquet"
    if receipt.file_digest(query_path) != frozen["outputs"][query_path.name]:
        raise ValueError("frozen query table changed")
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as name:
            per_query = Path(name) / "per-query.parquet"
            with usage.Scope(whole=True, interval=0.05) as scope:
                values, result = measure(args.data.resolve(), pl.read_parquet(query_path))
                values.write_parquet(per_query)
            receipt.write(Path(name) / "report.json", result | {
                "split": receipt.file_digest(split / "manifest.json"), "source": receipt.source_digests(),
                "per_query": receipt.file_digest(per_query), "scope": scope.report(),
            })
            Path(name).rename(out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
