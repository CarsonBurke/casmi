"""Stage the public-facing writer inputs of the signed W1 evaluation, without labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from kaggle.writer.c3_infer import inputs
from scripts.editsearch.c3_w1_writer_issue import read, signed, sources
from scripts.iso_unified.evaluate import apply_2q, read_oof

KEY = ["qid", "ik14"]


def stage(data: Path, root: Path) -> None:
    paths, _ = sources(data)
    work = data / "tmp/c3_open_20261126"
    archive = work / "w1"
    request_dir = work / "issuance/blind"
    request = signed(request_dir / "requests.parquet", read(request_dir / "seal.json")["outputs"]["requests"])
    formula = archive / "formula"
    ranks = signed(formula / "ranks.parquet", read(formula / "prediction.json")["outputs"]["ranks.parquet"])
    structure = data / "eval_v2g/shortlist_v3_frag_nosid_f.parquet"
    physically_bound = data / "tmp/iso_unified_20261124/w1-pair/shared"
    # The signed input census has no truth or experimental rows.
    queries = physically_bound / "queries.parquet"
    test = root / "test"
    test.mkdir(parents=True)
    (test / "queries.parquet").symlink_to(queries.resolve())
    (test / "spectra_store").symlink_to((data / "corpus/spectra_store").resolve())
    with usage.Scope() as scope:
        base = pl.read_parquet(paths["rows"], columns=[*KEY, "mkey", "formula"])
        q = pl.read_parquet(paths["legacy"], columns=[*KEY, "c2_q"])
        if not base.select(KEY).equals(q.select(KEY)) or len(base) != 1_371_319:
            raise ValueError("legacy +2q candidate order changed")
        raw = read_oof(base, paths["fit"].parent, "e-m1:mk", "base")
        base = base.with_columns(raw, q["c2_q"])
        shelf = base.with_columns(apply_2q(base, "base", "c2_q", "score")).drop("base", "c2_q")
        smiles = pl.read_parquet(structure, columns=[*KEY, "smiles"])
        shelf = shelf.join(smiles, on=KEY, how="left", validate="1:1", maintain_order="left")
        if shelf["smiles"].null_count():
            raise ValueError("archived physical candidate drawing unavailable")
        output = root / "ranked.parquet"
        shelf.write_parquet(output)
        route, plan, rows = inputs(test, request, ranks, output)
    stats = {"queries": len(route), "prompts": len(plan), "full_parent_rows": len(shelf),
             "routed_parent_rows": len(rows), "usage": scope.report()}
    proof = receipt.receipt(paths | {"drawings": structure, "requests": request, "formulas": ranks, "queries": queries},
                            stats)
    proof["outputs"] = {"ranked.parquet": receipt.file_digest(output)}
    receipt.write(root / "inputs.json", proof)
    print(stats, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    stage(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
