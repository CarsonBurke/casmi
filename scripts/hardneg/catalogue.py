"""A formula-only, label-blind catalogue issuer for signed training bags.

The C5 catalogue contest removes an owner's known key before drawing. This independent issuer
ranks every eligible identity by the same rule and retains the complete roster for later joins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import locked, write_part
from casmi.receipt import file_digest
from casmi.usage import Scope, process

EXP = Path("data/tmp/hardneg_20261120")
SPLIT = EXP / "c2/draw_split"
ISSUER = "blind_denovo_prior_formula_np_hash96_v1"
BUDGET = 96


def checked(path, expected):
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f"unsigned or changed input {path}")
    return actual


def ranking(formula, metric_key):
    label = (formula + "\0" + metric_key).encode()
    return int.from_bytes(hashlib.blake2b(label, digest_size=8, person=b"casmi-cat-v1").digest(), "big")


def issue(queries, physical, embargo, *, limit=BUDGET):
    """Rank only the formula and static catalogue facts. One nominated drawing per metric identity."""
    if limit < 1:
        raise ValueError("nomination budget must be positive")
    queries = queries.select("bag_id", "formula")
    if len(queries) != queries["bag_id"].n_unique() or queries.null_count().row(0) != (0, 0):
        raise ValueError("each registered bag needs exactly one non-null query formula")
    columns = ["formula", "metric_key", "smiles", "frozen_row", "np"]
    raw = (
        physical.select(columns)
        .join(queries.select("formula").unique(), on="formula", how="semi")
        .filter(pl.col("metric_key").str.contains("^[A-Z]{14}$"))
        .join(embargo.select("metric_key"), on="metric_key", how="anti")
    )
    if raw.select(pl.any_horizontal(pl.col("smiles", "np", "frozen_row").is_null()).any()).item():
        raise ValueError("missing catalogue physical-row evidence")
    keys = raw.sort(
        ["formula", "metric_key", "np", "frozen_row"], descending=[False, False, True, False]
    ).unique(["formula", "metric_key"], keep="first", maintain_order=True)
    keys = (
        keys.with_columns(
            tiebreak=pl.Series(
                [ranking(f, k) for f, k in keys.select("formula", "metric_key").iter_rows()], dtype=pl.UInt64
            )
        )
        .sort(["formula", "np", "tiebreak", "metric_key"], descending=[False, True, False, False])
        .with_columns(blind_rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("formula"))
    )
    nominations = (
        queries.join(keys.filter(pl.col("blind_rank") <= limit), on="formula")
        .sort("bag_id", "blind_rank")
        .with_columns(issuer=pl.lit(f"blind_denovo_prior_formula_np_hash{limit}_v1"))
    )
    return keys, nominations


def project(rows, queries, nominations):
    """Assign a total yes/no on registered bags, including future C2 outputs with no catalogue match."""
    if "catalogue_nominated" in rows.columns:
        raise ValueError("incoming data already has a catalogue nomination field")
    if rows.join(queries.select("bag_id"), on="bag_id", how="anti").height:
        raise ValueError("unregistered bag has no catalogue issuance result")
    return rows.join(
        nominations.select("bag_id", "metric_key", pl.lit(True).alias("catalogue_nominated")),
        on=["bag_id", "metric_key"],
        how="left",
        validate="m:1",
        maintain_order="left",
    ).with_columns(pl.col("catalogue_nominated").fill_null(False))


def build(data, selection, split_path, protected, guard_receipt, out, cohort_role="first128"):
    out.mkdir(parents=True, exist_ok=True)
    corpus = data / "denovo/corpus/corpus.parquet"
    archived = data / "tmp/v13/execution_root_v4/arrays"
    frozen = archived / "keys.npy"
    manifest = json.loads((archived / "manifest.json").read_text())
    split = json.loads(split_path.read_text())
    guards = json.loads(guard_receipt.read_text())
    target = file_digest(guard_receipt)

    def verify_ancestry(parent, seen):
        if file_digest(parent) == target:
            return
        resolved = parent.resolve()
        if resolved in seen:
            raise ValueError("cycle in split receipt lineage")
        receipt = json.loads(parent.read_text())
        parents = [(Path(k), v) for k, v in receipt["inputs"].items() if Path(k).name == "split.json"]
        if not parents:
            raise ValueError("cohort split lacks a signed path to the registered guard")
        for ancestor, signature in parents:
            checked(ancestor, signature)
            verify_ancestry(ancestor, seen | {resolved})

    verify_ancestry(split_path, set())
    if cohort_role != selection.stem:
        raise ValueError("selection needs its registered cohort role")
    inputs = {
        "builder": file_digest(Path(__file__)),
        "cohort": checked(selection, split["outputs"][cohort_role]),
        "cohort_role": cohort_role,
        "split": file_digest(split_path),
        "protected_keys": checked(protected, guards["outputs"]["protected_keys"]),
        "guard_receipt": file_digest(guard_receipt),
        "prior_manifest": file_digest(archived / "manifest.json"),
        "corpus": file_digest(corpus),
        "keys": file_digest(frozen),
    }
    if (
        inputs["corpus"]["sha256"] != manifest["inputs"]["corpus.parquet"]
        or inputs["keys"]["sha256"] != manifest["outputs"]["keys.npy"]
    ):
        raise ValueError("canonical catalogue rows differ from the normalized identity sidecar")
    with locked(out / "lock"):
        cert = out / "binding.json"
        if cert.exists():
            existing = json.loads(cert.read_text())
            if existing["inputs"] != inputs or existing["issuer"] != ISSUER:
                raise ValueError("different source already owns this immutable catalogue")
            for name, digest in existing["outputs"].items():
                checked(out / (name + ".parquet"), digest)
            return existing
        with Scope(whole=True) as scope:
            queries = pl.read_parquet(selection, columns=["bag_id", "formula"]).sort("bag_id")
            if not len(queries) or (cohort_role == "first128" and len(queries) != 128):
                raise ValueError("unexpected registered cohort size")
            blocked = pl.read_parquet(protected, columns=["key"]).rename({"key": "metric_key"})
            # frozen_row is the physical original parquet offset, before exclusions. erow is a different store.
            rows = (
                pl.scan_parquet(corpus, row_index_name="frozen_row")
                .filter(~pl.col("excluded"))
                .join(queries.lazy().select("formula").unique(), on="formula", how="semi")
                .select("formula", "smiles", "np", "frozen_row")
                .collect(engine="streaming")
            )
            normalized = np.load(frozen, mmap_mode="r")
            if len(normalized) != manifest["rows"] or normalized.dtype != "S14":
                raise ValueError("unexpected normalized identity array")
            rows = rows.with_columns(
                metric_key=pl.Series(normalized[rows["frozen_row"].to_numpy()]).cast(pl.String)
            )
            eligible, nominated = issue(queries, rows, blocked)
            outputs = {}
            for name, frame in (("queries", queries), ("eligible", eligible), ("nominations", nominated)):
                path = out / (name + ".parquet")
                write_part(frame, path)
                outputs[name] = file_digest(path)
        result = {
            "issuer": ISSUER,
            "budget": BUDGET,
            "query_input": "registered formula hypothesis; no truth key, candidate label, owner structure or spectrum score",
            "eligibility": "nonexcluded frozen denovo prior rows with identical formula and a signed unprotected competition key",
            "ranking": "NP (COCONUT/LOTUS) first; BLAKE2b-64(formula, NUL, metric_key), then metric key",
            "selection": "first 96 distinct eligible keys per formula; a key absent from nominations was not nominated",
            "inputs": inputs,
            "outputs": outputs,
            "bags": len(queries),
            "formula_groups": queries["formula"].n_unique(),
            "physical_rows": len(rows),
            "eligible_keys_by_formula": len(eligible),
            "issued": len(nominated),
            "bags_with_nominations": nominated["bag_id"].n_unique(),
            "scope": scope.report(),
            "main": process(),
        }
        temporary = cert.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(cert)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--selection", type=Path, default=SPLIT / "c2rank/first128.parquet")
    parser.add_argument("--cohort-role", default="first128")
    parser.add_argument("--split", type=Path, default=SPLIT / "c2rank/split.json")
    parser.add_argument("--protected", type=Path, default=SPLIT / "protected_keys.parquet")
    parser.add_argument("--guard-receipt", type=Path, default=SPLIT / "split.json")
    parser.add_argument("--out", type=Path, default=EXP / "judge/catalogue_blind")
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.data,
                args.selection,
                args.split,
                args.protected,
                args.guard_receipt,
                args.out,
                args.cohort_role,
            ),
            indent=2,
        )
    )
