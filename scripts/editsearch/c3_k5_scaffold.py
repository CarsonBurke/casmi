"""Rank same-formula founders by structural similarity to the guarded spectral analogues."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json
from casmi.chem import morgan_cache, pack_morgan, tanimoto
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_macro_inputs import ISOMERS, _guarded_catalogue
from scripts.editsearch.c3_neighbor_beam import _slates
from scripts.editsearch.c3_site_benchmark import C3, _output

FORMAT = "c3-k5-scaffold-ranks-v1"
SITE = Path("tmp/c3_site_20261125/slate")
K5 = Path("tmp/c3_formula_portfolio_20261125/slate")
GUARDED = Path("tmp/c3_macro_20261125/slates")
LIMIT = 4
SCHEMA = {"qid": pl.Int64, "formula": pl.String, "mkey": pl.String, "smiles": pl.String,
          "rank": pl.UInt8, "score": pl.Float64}


def retrieve(data: Path, out: Path) -> None:
    with usage.Scope() as scope:
        c3 = data / C3 / "manifest.json"
        site, portfolio = (data / path / "proposals.json" for path in (SITE, K5))
        site_meta, portfolio_meta = read_json(site), read_json(portfolio)
        panel = receipt.file_digest(c3)
        if (site_meta["inputs"]["c3"] != panel or portfolio_meta["inputs"]["panel"] != panel
                or portfolio_meta["config"]["parents"]["site_admission"] != site_meta["config"]["parents"]):
            raise ValueError("K5 scaffold transfer requires the signed guarded analogues and common fitted slate")
        queries, _, veto, guard = _slates(data, data / GUARDED)
        formula_path = _output(portfolio.with_name("formulas.parquet"), portfolio_meta)
        formulas = pl.read_parquet(formula_path, columns=["qid", "formula"])
        donor_path = _output(site.with_name("donors.parquet"), site_meta)
        donors = pl.read_parquet(donor_path, columns=["qid", "smiles", "metric_key", "score"])
        owners = queries.filter(panel="clean_z").select("qid")
        if (donors["metric_key"].is_in(veto.implode()).any()
                or donors.join(owners, on="qid", how="anti").height
                or formulas.join(owners, on="qid", how="anti").height
                or not donors["score"].is_finite().all()):
            raise ValueError("held key, invalid score or unknown query in the guarded founder inputs")

        catalogue, proof = _guarded_catalogue(data, veto)
        catalogue = (catalogue.join(formulas.select("formula").unique(), on="formula", how="semi")
                     .select("isomer_row", "formula", "mkey", "smiles").sort("isomer_row"))
        store = data / ISOMERS
        mapped = np.load(store / "fp.npy", mmap_mode="r", allow_pickle=False)
        rows = catalogue["isomer_row"].to_numpy()
        if len(mapped.shape) != 2 or mapped.shape[1] != 32 or np.any(rows < 0) or np.any(rows >= len(mapped)):
            raise ValueError("guarded catalogue ordinals are outside the installed Morgan fingerprint table")
        candidate_fp = mapped[rows]
        catalogue = catalogue.with_row_index("slot").sort("formula", "isomer_row")
        menus = {f: rows for (f,), rows in catalogue.group_by("formula", maintain_order=True)}

        drawings = donors["smiles"].unique().sort()
        cache = morgan_cache()
        references = cache.rows(drawings, workers=min(2, grant()))
        if np.any(references < 0):
            raise ValueError("the signed analogue drawings have unresolved fingerprint entries")
        indices, _, offsets = cache.arrays()
        ref_bits = pack_morgan(indices, offsets, references)
        addresses = dict(zip(drawings, range(len(drawings)), strict=True))
        evidence = {}
        for (qid,), group in donors.group_by("qid"):
            bits = ref_bits[[addresses[drawing] for drawing in group["smiles"]]]
            evidence[qid] = bits, group["score"].to_numpy().clip(min=0.)

        output, comparisons = [], 0
        for qid, formula in formulas.iter_rows():
            if qid not in evidence or formula not in menus:
                continue
            menu = menus[formula]
            bits, weights = evidence[qid]
            comparisons += len(bits) * len(menu)
            # Prefer candidates that resemble at least one strongly matching measured reference.
            score = (tanimoto(candidate_fp[menu["slot"].to_numpy()], bits) * weights).max(axis=1)
            top = np.argsort(-score, kind="stable")[:LIMIT]
            output.extend((qid, formula, str(menu["mkey"][int(i)]), str(menu["smiles"][int(i)]), rank, float(score[i]))
                          for rank, i in enumerate(top, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dst:
        ranks = dst / "ranks.parquet"
        pl.DataFrame(output, schema=SCHEMA, orient="row").sort("qid", "formula", "rank").write_parquet(ranks)
        doc = receipt.receipt({"c3": c3, "formulas": formula_path, "analogue_receipt": site,
                               "analogue_rows": donor_path, "control": portfolio, "guard": guard,
                               "isomer_store": store / "meta.json"},
                              {"format": FORMAT, "limit": LIMIT, "comparisons": comparisons,
                               "scope": scope.report(), "catalogue": proof, "rows": len(output)})
        doc["outputs"] = {ranks.name: receipt.file_digest(ranks)}
        receipt.write(dst / "meta.json", doc)
    print({"rows": len(output), "comparisons": comparisons, "cpu_s": scope.report()["cpu_s"]}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    retrieve(args.data.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
