"""Publish exact-key, formula-preserving graph-edit negatives for one signed V4 fold."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import polars as pl
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import receipt, usage
from casmi.chem import metric_keys
from casmi.compile_cache import grant
from casmi.generate.isomers import move_any, move_oxo, rewire_ring, shift_cc
from scripts.specworld.union_family_routes import FOLDS
from scripts.specworld.union_family_routes import FORMAT as ROUTE_FORMAT
from scripts.specworld.union_family_routes import OUT as ROUTES

FORMAT = "casmi.specworld.specreader-edit-negatives.v1"
ROUTES_SHA = "166df7f11aea7267e1d4d0eb927dbddfc3524ae36c2f94b8212c30a55d12828e"
CORPUS_SHA = "88ffe07beee568b216eac47de9f5f6808dfeaa95ed6bc9736d4c266e38e95a27"
CORPUS = Path("tmp/omni_np_v4_20261125/corpus")
DRAWINGS = Path("e2s/kgroups/smiles.parquet")
PROPOSAL_SCHEMA = {
    "qid": pl.Int64, "truth_key": pl.String, "smiles": pl.String,
    "formula": pl.String, "edit_moves": pl.UInt8,
}
OPERATORS = (move_any, rewire_ring, shift_cc, move_oxo)
MAX_PRODUCTS_PER_OPERATOR = 8


def _next_product(mol, formula, random, seen):
    # Permute atom visitation and operator order once per step. Visit only the
    # early valid products of each operator instead of enumerating a reaction tree.
    order = list(range(mol.GetNumAtoms()))
    random.shuffle(order)
    mol = Chem.RenumberAtoms(mol, order)
    operators = list(OPERATORS)
    random.shuffle(operators)
    for operator in operators:
        for index, result in enumerate(operator(mol, formula)):
            product = result if isinstance(result, str) else result[0]
            if product not in seen:
                return product
            if index + 1 >= MAX_PRODUCTS_PER_OPERATOR:
                break
    return None


def _propose(owner):
    qid, truth_key, smiles, formula = owner
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or CalcMolFormula(mol) != formula:
            return []
        Chem.RemoveStereochemistry(mol)
        seen = {Chem.MolToSmiles(mol)}
        random = Random(qid)
        rows = []
        for depth in range(1, 4):
            product = _next_product(mol, formula, random, seen)
            if product is None:
                break
            rows.append((qid, truth_key, product, formula, depth))
            seen.add(product)
            if depth < 3:
                mol = Chem.MolFromSmiles(product)
                if mol is None:
                    raise ValueError("an admitted isomer operator emitted unreadable SMILES")
        return rows


def _open_fold(data, fold):
    paths = {}

    def bind(path, digest):
        actual = receipt.file_digest(path)
        if actual["sha256"] != digest:
            raise ValueError(f"signed graph-edit input changed: {path}")
        paths[str(path.resolve())] = actual
        return path

    route = json.loads(bind(data / ROUTES / "manifest.json", ROUTES_SHA).read_text())
    corpus = json.loads(bind(data / CORPUS / "manifest.json", CORPUS_SHA).read_text())
    if route["format"] != ROUTE_FORMAT or any(route["overlap"].values()) or any(route["inherited_v4_overlap"].values()):
        raise ValueError("graph-edit negatives require copy- and family-closed signed routes")
    route_keys = bind(data / ROUTES / "keys.parquet", route["outputs"]["keys.parquet"]["sha256"])
    members = bind(data / CORPUS / "members.parquet", corpus["outputs"]["members.parquet"]["sha256"])
    blocked_path = bind(data / CORPUS / "blocked-keys.parquet", corpus["outputs"]["blocked-keys.parquet"]["sha256"])
    drawings = bind(data / DRAWINGS, corpus["inputs"][str(DRAWINGS)]["sha256"])

    keys = pl.scan_parquet(route_keys).filter(pl.col("fold") == fold).select("qid", truth_key="metric_key")
    rows = (
        keys.join(pl.scan_parquet(members).select("row", "formula", qid="mol_id"), on="qid", validate="1:1")
        .join(pl.scan_parquet(drawings), on="row", validate="m:1")
        .select("qid", "truth_key", "smiles", "formula")
        .sort("qid")
        .collect()
    )
    blocked = pl.read_parquet(blocked_path, columns=["metric_key"])
    if (rows.height != route["folds"][fold]["owners"] or any(rows.null_count().row(0))
            or rows.select("truth_key").join(blocked, left_on="truth_key", right_on="metric_key", how="semi").height):
        raise ValueError("the signed graph-edit truth owners do not match the admitted V4 fold")
    return rows, blocked, paths


def build(data, stage, fold, workers):
    owners, blocked, inputs = _open_fold(data, fold)
    start = time.monotonic()
    rows = []
    if workers == 1:
        for owner in owners.iter_rows():
            rows.extend(_propose(owner))
    else:
        with mp.get_context("forkserver").Pool(workers) as pool:
            for products in pool.imap_unordered(_propose, owners.iter_rows(), chunksize=32):
                rows.extend(products)
    proposals = pl.DataFrame(rows, schema=PROPOSAL_SCHEMA, orient="row")
    del rows
    proposal_s = time.monotonic() - start
    print(f"fold {fold}: {proposals.height:,} graph proposals in {proposal_s:.2f} s", flush=True)
    keys = pl.Series("metric_key", metric_keys(proposals["smiles"], workers), dtype=pl.Binary).cast(pl.String)
    keyed = proposals.with_columns(keys).filter((pl.col("metric_key") != "") & (pl.col("metric_key") != pl.col("truth_key")))
    safe = keyed.join(blocked, on="metric_key", how="anti")
    negatives = (
        safe.sort("qid", "edit_moves", "smiles")
        .unique(subset=["qid", "metric_key"], keep="first", maintain_order=True)
        .drop("truth_key")
        .select("qid", "metric_key", "smiles", "formula", "edit_moves")
    )
    path = stage / "negatives.parquet"
    negatives.write_parquet(path, statistics=True)
    return {
        "format": FORMAT,
        "fold": fold,
        "policy": "one sampled path of up to three formula-preserving bond moves per owner; exact-key truth, blocked-key and duplicate rejection",
        "owners": owners.height,
        "owners_with_negatives": negatives["qid"].n_unique(),
        "graph_proposals": proposals.height,
        "invalid_or_self_keys": proposals.height - keyed.height,
        "blocked_keys": keyed.height - safe.height,
        "duplicate_keys": safe.height - negatives.height,
        "rows": negatives.height,
        "moves": {str(depth): negatives["edit_moves"].eq(depth).sum() for depth in (1, 2, 3)},
        "proposal_s": proposal_s,
        "build_s": time.monotonic() - start,
        "workers": workers,
        "inputs": inputs,
        "outputs": {"negatives.parquet": receipt.file_digest(path)},
        "source": receipt.source_digests(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--fold", type=int, choices=range(FOLDS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as temp:
        stage = Path(temp)
        with usage.Scope() as scope:
            report = build(args.data, stage, args.fold, min(8, grant()))
        receipt.write(stage / "manifest.json", report | {"usage": scope.report()})
        stage.rename(args.out)
    print(json.dumps({name: report[name] for name in ("rows", "owners_with_negatives", "moves", "build_s")}))


if __name__ == "__main__":
    main()
