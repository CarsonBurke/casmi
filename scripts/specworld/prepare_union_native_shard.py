"""Bind a sealed V7 nominee part to the shared native scoring stores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from casmi.molstore import MolStore, mol_cache
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.nominate_union_v7_fold import FORMAT
from scripts.specworld.score_union_forward_v4 import PAIRED_REQUEST
from scripts.specworld.score_union_physics_v5 import DRAWING, KEY, _exact_drawing_map, _ref

PRODUCERS = {"physics-v5": "physics-v5", "forward-v4.0": "forward-v4"}
MAX_TERMS = 500_000


def _nomination(root: Path, number: int, cap: int, inputs: Inputs):
    manifests = [path for name in ("manifest.json", "profile.json") if (path := root / name).is_file()]
    if len(manifests) != 1:
        raise ValueError("expected one complete nomination or profile receipt")
    manifest = json.loads(inputs.bind(manifests[0]).read_text())
    if (manifest["format"] != FORMAT or manifest["formula_limit"] != 3
            or manifest["paired_queries"] is None or not 1 <= cap <= manifest["limit"]):
        raise ValueError("expected a fixed paired Top3 prefix")
    part = next((row for row in manifest["parts"] if row["source_part"]["number"] == number), None)
    if part is None:
        raise ValueError("part is not sealed in the nomination receipt")
    folder = check_unsealed(root / part["folder"])
    if json.loads(inputs.bind(folder / "part.json").read_text()) != part:
        raise ValueError("the nomination subshard no longer matches its receipt")
    path = inputs.bind(folder / "nominations.parquet", part["output"])
    rows = pl.read_parquet(path, columns=[*KEY, "isomer_row", "source_rank"])
    if len(rows) != part["offers"] or rows.select(KEY).is_duplicated().any():
        raise ValueError("nomination part changed the fixed exact-key rows")
    return manifest, part["source_part"], rows.filter(pl.col("source_rank") <= cap).select(*KEY, "isomer_row")


def _physical(root: Path, fold: int, source: dict, slate: pl.DataFrame, inputs: Inputs):
    from scripts.specworld.union_spectrum_views import open_v4_slots

    recipients = root / "formula-recipients"
    slots, proof = open_v4_slots(recipients, root / "family-routes", fold)
    path = inputs.bind(check_unsealed(recipients / f"fold{fold}.parquet"), proof["queries"])
    first, stop = source["query_start"], source["query_stop"]
    physical = pl.read_parquet(path).slice(first, stop - first)
    qids = physical.select("qid")
    if len(qids) != stop - first or slate.join(qids, on="qid", how="anti").height:
        raise ValueError("fixed-slate candidates must belong to its exact physical part")
    swaps = slots.join(qids, on="qid", how="semi").group_by("qid").len(name="null_scans")
    counts = physical.select("qid", right_scans=pl.col("spectra").list.len()).join(
        swaps, on="qid", how="left", validate="1:1",
    ).select("qid", scans=pl.col("right_scans") + pl.col("null_scans").fill_null(0))
    terms = slate.join(counts, on="qid", validate="m:1")["scans"].sum()
    if not 0 < terms <= MAX_TERMS:
        raise ValueError(f"native prefix has {terms:,} terms outside the maximum of {MAX_TERMS:,}")
    return qids, int(terms), proof


def prepare(root: Path, nomination: Path, out: Path, *, number: int, cap: int, allow_fill: bool = False) -> dict:
    root, nomination, out = map(check_unsealed, (root, nomination, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        stage = Path(scratch) / "shard"
        stage.mkdir()
        inputs = Inputs()
        manifest, source, slate = _nomination(nomination, number, cap, inputs)
        fold = manifest["scope"]["excluded_fold"]
        owners, terms, spectra = _physical(root, fold, source, slate, inputs)
        inventory = IsomerStore.open(unmasked=True)
        meta = inputs.bind(check_unsealed(inventory.path / "meta.json"))
        if manifest["inputs"].get(str(meta)) != inputs.digests[str(meta)]:
            raise ValueError("nomination used a different catalogue generation")
        drawings = slate.select(DRAWING).unique().sort("isomer_row")
        ordinals = drawings["isomer_row"].to_numpy()
        cache = mol_cache()
        generation = cache.generation()
        if (ordinals.min() < 0 or ordinals.max() >= len(inventory) or cache.computed
                or drawings["isomer_row"].is_duplicated().any()):
            raise ValueError("nomination differs from its exact drawing inventory")
        smiles = pl.Series("smiles", inventory.smiles(ordinals))
        if smiles.n_unique() != len(drawings):
            raise ValueError("nomination drawings are not distinct physical SMILES")
        found = cache.found(smiles)
        missing = smiles.filter(~smiles.is_in(found["smiles"].implode()))
        missing_graphs = len(missing) - cache.graphs.found(missing).height if len(missing) else 0
        print(json.dumps({"owners": len(owners), "physical_terms": terms, "drawings": len(drawings),
                          "missing_molstore": len(missing), "missing_drawn_graphs": missing_graphs}), flush=True)
        if len(missing) and not allow_fill:
            census = {"format": "casmi-union-native-prefix-cache-census-v1", "owners": len(owners), "terms": terms,
                      "drawings": len(drawings), "missing_molstore": len(missing), "missing_graphs": missing_graphs,
                      "inputs": inputs.digests, "usage": scope.report()}
            receipt.write(out.with_suffix(".cache-census.json"), census)
            return census
        if len(missing):
            filled = cache.rows(missing, workers=min(2, grant()), chunk=256, commit_rows=2_048)
            found = pl.concat([found, pl.DataFrame({"smiles": missing, "row": filled}, schema=found.schema)])
        aligned = smiles.to_frame().join(found, on="smiles", how="left", validate="1:1", maintain_order="left")
        if aligned["row"].null_count() or cache.generation() != generation:
            raise ValueError("unable to resolve the exact signed drawings in the shared cache")
        bridge, rows = _exact_drawing_map(drawings, aligned["row"].to_numpy())
        if np.any(MolStore(cache).status[rows] == 2):
            raise ValueError("a signed drawing has no usable native fragment record")
        tables = {"slate": slate, "drawing_map": bridge, "query_owners": owners}
        refs = {}
        for name, frame in tables.items():
            frame.write_parquet(stage / f"{name}.parquet")
            refs[name] = _ref(stage / f"{name}.parquet", out / f"{name}.parquet")
        np.save(stage / "rows.npy", rows, allow_pickle=False)
        refs["packed_graph"] = {"kind": "cache_view", "generation": generation,
                                "rows": _ref(stage / "rows.npy", out / "rows.npy")}
        proof = root / "physics-v5" / f"fold{fold}" / "manifest.json"
        for producer, producer_dir in PRODUCERS.items():
            checkpoint = root / producer_dir / f"fit{fold}" / "ema_fixed.pt"
            request = {"format": PAIRED_REQUEST, "fold": fold, "producer": producer,
                       "checkpoint": _ref(checkpoint), "fit_proof": _ref(proof), **refs}
            receipt.write(stage / f"{producer}.json", request)
        result = {"format": "casmi-union-native-prefix-v1", "fold": fold, "part": number, "cap": cap,
                  "owners": len(owners), "physical_terms": terms, "rows": len(slate), "drawings": len(rows),
                  "missing_molstore_before": len(missing), "missing_graphs_before": missing_graphs,
                  "inputs": inputs.digests, "spectra": spectra, "usage": scope.report(),
                  "requests": {name: receipt.file_digest(stage / f"{name}.json") for name in PRODUCERS}}
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "nomination", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--number", type=int, required=True)
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--allow-fill", action="store_true")
    print(json.dumps(prepare(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
