"""Resolve only newly requested distal drawings. No truth files or retraining."""

import json
import tempfile
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank_expand as extended
from scripts.discovery import assembly_rank_expand_judge as control
from scripts.discovery import assembly_rank_graph as chemistry
from scripts.discovery import assembly_search_deep as upstream
from scripts.discovery.far_proposer_grammar import require, sha

ROOT = Path("data/tmp/discovery_assembly_rank_deep_20261211")
BANK = ROOT / "increment"
ORIGIN = "9f4c9e64fd7140133d9af635465b1ada57262672949c2f84d3efb30247ec6201"
STREAMS = ("new_parent", "pure", "new_mixed")
BLOCK = 32768


def sources():
    require(upstream.ISSUED == ORIGIN, "changed search release")
    body = json.loads(checked(extended.DEST / "issue.json", control.ISSUED).read_bytes())
    old = json.loads(checked(chemistry.PROOF, extended.run.GRAPH).read_bytes())
    require(
        body["prior"] == extended.prior.ISSUED and old["builder"] == sha(Path(chemistry.__file__)),
        "prior drift",
    )
    return checked(chemistry.BANK, old["bank"]), checked(extended.DEST / "extra.parquet", body["increment"])


def main():
    scope = usage.Scope()
    require(not BANK.exists(), "new destination required")
    prior = pl.concat([pl.read_parquet(p, columns=["smiles"]) for p in sources()])
    offered = upstream.lock()
    names = (
        pl.concat([frame[k].explode(empty_as_null=True) for frame in offered.values() for k in STREAMS])
        .drop_nulls()
        .unique()
        .sort()
        .alias("smiles")
    )
    names = names.filter(names != "")
    missing = names.filter(~names.is_in(prior["smiles"].implode()))
    del prior, offered
    ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp) / "graphs"
        dest.mkdir()
        parts = {}
        print(len(names), len(missing), usage.process(), flush=True)
        for offset in range(0, len(missing), BLOCK):
            frame, known = chemistry.project(missing.slice(offset, BLOCK))
            require(all(frame["code"]) and all(frame["paths"]), "unusable projection")
            path = dest / f"{offset:06}.parquet"
            frame.write_parquet(path)
            parts[path.name] = {"rows": len(frame), "cached": known, "sha": sha(path)}
            print(path.name, parts[path.name], usage.process(), flush=True)
            del frame
        report = {
            "original": extended.run.GRAPH,
            "existing": control.ISSUED,
            "list": ORIGIN,
            "builder": sha(Path(__file__)),
            "distinct": len(names),
            "missing": len(missing),
            "parts": parts,
            "process": usage.process(),
            "usage": scope.report(),
        }
        receipt.write(dest / "graph.json", report)
        dest.rename(BANK)
    print(sha(BANK / "graph.json"), report["process"], report["usage"])


if __name__ == "__main__":
    main()
