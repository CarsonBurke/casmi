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
from scripts.specworld.nominate_union_v7_fold import FORMAT, FORMULA_LIMIT, FORMULA_LIMITS, PREFIX
from scripts.specworld.pack_union_ranker import TRAINING_SAMPLING
from scripts.specworld.score_union_forward_v4 import PAIRED_REQUEST
from scripts.specworld.score_union_physics_v5 import DRAWING, KEY, _exact_drawing_map, _ref

PRODUCERS = {"physics-v5": "physics-v5", "forward-v4.0": "forward-v4"}
MAX_TERMS = 500_000
MATCHED_CAP = 128
STOCK_PANELS = {"stock_plateau": "plateau-reserve", "stock_external_h1": "h1-k128",
                "stock_external_np500": "np500-k128", "stock_external_np500_raw_fixed": "np500-k128",
                "stock_external_w1_disj": "w1"}


def fold_candidate_width(manifest: dict) -> int:
    """Admit the exact Top5 K128 shelf or the registered sampled shelf."""
    cap, formula_limit = manifest["limit"], manifest["formula_limit"]
    sampling = manifest.get("training_sampling")
    if (formula_limit in FORMULA_LIMITS and sampling == TRAINING_SAMPLING
            and cap == sampling["tail_last_rank"]):
        return sampling["max_emitted"]
    if formula_limit == PREFIX and cap == MATCHED_CAP and sampling is None:
        return cap
    raise ValueError("expected exact Top5 K128 or a Top32+8 training nomination through rank 512")


def _nomination(root: Path, number: int, cap: int, inputs: Inputs):
    manifests = [path for name in ("manifest.json", "profile.json") if (path := root / name).is_file()]
    if len(manifests) != 1:
        raise ValueError("expected one complete nomination or profile receipt")
    manifest = json.loads(inputs.bind(manifests[0]).read_text())
    if (manifest["format"] != FORMAT or manifest["formula_limit"] not in FORMULA_LIMITS
            or manifest["paired_queries"] is None or not 1 <= cap <= manifest["limit"]):
        raise ValueError("expected a fixed paired Top3 or Top5 prefix")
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
    if (not rows.schema["source_rank"].is_integer()
            or rows.filter(~pl.col("source_rank").is_between(1, manifest["limit"]).fill_null(False)).height
            or rows.select("qid", "source_rank").is_duplicated().any()):
        raise ValueError("nomination source ranks must be unique and within the signed budget")
    if "training_sampling" in manifest:
        sampling = manifest["training_sampling"]
        if (sampling != TRAINING_SAMPLING or cap != sampling["tail_last_rank"]
                or rows.group_by("qid").len()["len"].max() > sampling["max_emitted"]):
            raise ValueError("sampled training slates must retain the signed absolute rank cap and actual K40 width")
    elif cap == manifest["limit"] == MATCHED_CAP and rows.group_by("qid").agg(
        last=pl.col("source_rank").max(), rows=pl.len(),
    ).filter(pl.col("last") != pl.col("rows")).height:
        raise ValueError("exact K128 nomination must have contiguous source ranks")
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
    return qids, _pair_terms(physical, slate, slots), proof


def _pair_terms(physical: pl.DataFrame, slate: pl.DataFrame, slots: pl.DataFrame | None):
    counts = physical.select("qid", scans=pl.col("spectra").list.len())
    if slots is not None:
        swaps = slots.group_by("qid").len(name="null_scans")
        counts = counts.join(swaps, on="qid", how="left", validate="1:1", maintain_order="left").with_columns(
            scans=pl.col("scans") + pl.col("null_scans").fill_null(0),
        )
    owners = counts.join(slate.group_by("qid").len(name="candidates"), on="qid", validate="1:1", how="left",
                         maintain_order="left")
    return (owners["scans"] * owners["candidates"].fill_null(0)).to_numpy()


def _stock(root: Path, nomination: Path, cap: int, inputs: Inputs, scope: str):
    from scripts.specworld.held_formula_top3 import POLICY, SLATE_FORMAT
    from scripts.specworld.union_native_stock import NP500_RAW_SCOPE, np500_raw_bags
    from scripts.specworld.union_spectrum_views import open_v4_slots

    path = inputs.bind(nomination / "manifest.json")
    manifest = json.loads(path.read_text())
    if (manifest["format"] != SLATE_FORMAT or manifest["policy"] != POLICY
            or manifest["panel"] != STOCK_PANELS[scope] or not 1 <= cap <= manifest["limit"]):
        raise ValueError("stock scoring requires the matching signed Top3 slate and cap")
    raw = inputs.bind(nomination / "queries.parquet", manifest["outputs"]["queries.parquet"])
    phys = pl.read_parquet(raw, columns=["qid", "spectra"]).sort("qid")
    source = inputs.bind(nomination / "slate.parquet", manifest["outputs"]["slate.parquet"])
    offered = pl.scan_parquet(source).select(*KEY, "isomer_row", "source_rank")
    slate = offered.filter(pl.col("source_rank") <= cap).select(*KEY, "isomer_row").collect().sort(KEY)
    owners = phys.select("qid")
    if len(owners) != manifest["queries"] or slate.join(owners, on="qid", how="anti").height:
        raise ValueError("stock slate rows differ from their signed physical owner roster")
    slots, spectra = None, manifest["physical_sources"]
    if scope == "stock_plateau":
        slots, spectra = open_v4_slots(root / "formula-recipients", root / "selection-roles", 4)
        path = inputs.bind(root / "formula-recipients/fold4.parquet", spectra["queries"])
        if not pl.read_parquet(path).equals(phys):
            raise ValueError("stock plateau issued a different first physical scan view")
    elif scope == NP500_RAW_SCOPE:
        phys, donor = np500_raw_bags(root.parent.parent, phys)
        spectra = {**spectra, "raw_permutation": donor}
    scoring = [(Path(name), digest) for name, digest in manifest["inputs"].items() if name.endswith("/nomination.json")]
    if len(scoring) != 1:
        raise ValueError("the stock slate must bind exactly one source score receipt")
    registered = json.loads(inputs.bind(*scoring[0]).read_text())
    return registered, slate, owners, _pair_terms(phys, slate, slots), spectra


def native_shards(owners: pl.DataFrame, terms: np.ndarray, limit: int = MAX_TERMS):
    """Keep whole contiguous owners under the physical term cap, including empty tails."""
    if (len(terms) != owners.height or not len(terms) or terms.min() < 0 or terms.max() > limit
            or not terms.any() or not owners["qid"].is_sorted() or owners["qid"].is_duplicated().any()):
        raise ValueError("native shard requires a complete ordered owner roster and bounded physical terms")
    offsets = np.r_[0, np.cumsum(terms, dtype=np.int64)]
    start = 0
    while start < len(owners):
        stop = int(np.searchsorted(offsets, offsets[start] + limit, side="right") - 1)
        yield owners.slice(start, stop - start), int(offsets[stop] - offsets[start])
        start = stop


def prepare(root: Path, nomination: Path, out: Path, *, number: int, cap: int, allow_fill: bool = False,
            checkpoint_scope: str = "fold_paired") -> dict:
    root, nomination, out = map(check_unsealed, (root, nomination, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        stage = Path(scratch) / "shard"
        stage.mkdir()
        inputs = Inputs()
        if checkpoint_scope == "fold_paired":
            manifest, source, slate = _nomination(nomination, number, cap, inputs)
            fold = manifest["scope"]["excluded_fold"]
            owners, per_owner, spectra = _physical(root, fold, source, slate, inputs)
        else:
            if number != 0 or checkpoint_scope not in STOCK_PANELS:
                raise ValueError("stock scoring prepares the full held roster from part zero")
            fold = 4
            manifest, slate, owners, per_owner, spectra = _stock(root, nomination, cap, inputs, checkpoint_scope)
        chunks = list(native_shards(owners, per_owner))
        terms = int(per_owner.sum())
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
        bridge.write_parquet(stage / "drawing_map.parquet")
        np.save(stage / "rows.npy", rows, allow_pickle=False)
        refs = {
            "drawing_map": _ref(stage / "drawing_map.parquet", out / "drawing_map.parquet"),
            "packed_graph": {"kind": "cache_view", "generation": generation,
                             "rows": _ref(stage / "rows.npy", out / "rows.npy")},
        }
        if checkpoint_scope == "fold_paired":
            proof = root / "physics-v5" / f"fold{fold}" / "manifest.json"
            checkpoints = {name: _ref(root / folder / f"fit{fold}" / "ema_fixed.pt")
                           for name, folder in PRODUCERS.items()}
        else:
            data = root.parent.parent
            proof = data / "tmp/path_ion_full_20261126/audit.json"
            checkpoints = {
                "physics-v5": _ref(data / "tmp/specworld_physics_v5_20261127/fit/ema_fixed.pt"),
                "forward-v4.0": _ref(data.parent / "runs/forward/v4-cascade-normuon/ema_fixed.pt"),
            }
        proof = _ref(proof)
        parts = []
        qids = slate["qid"].to_numpy()
        for index, (queried, physical_terms) in enumerate(chunks):
            folder = Path(f"part-{index:06d}") if len(chunks) > 1 else Path(".")
            (stage / folder).mkdir(exist_ok=True)
            first = int(np.searchsorted(qids, queried["qid"][0]))
            last = int(np.searchsorted(qids, queried["qid"][-1], side="right"))
            candidate_rows = slate.slice(first, last - first)
            local = {}
            for name, frame in (("slate", candidate_rows), ("query_owners", queried)):
                name_path = folder / f"{name}.parquet"
                frame.write_parquet(stage / name_path)
                local[name] = _ref(stage / name_path, out / name_path)
            checks = {}
            for name, checkpoint in checkpoints.items():
                request = {"format": PAIRED_REQUEST, "fold": fold, "producer": name,
                           "checkpoint": checkpoint, "checkpoint_scope": checkpoint_scope,
                           "fit_proof": proof, **refs, **local}
                path = folder / f"{name}.json"
                receipt.write(stage / path, request)
                checks[name] = {"path": str(path), **receipt.file_digest(stage / path)}
            parts.append({"owners": queried.height, "rows": candidate_rows.height,
                          "physical_terms": physical_terms, "requests": checks})
        result = {"format": "casmi-union-native-prefix-v1", "fold": fold, "part": number, "cap": cap,
                  "checkpoint_scope": checkpoint_scope,
                  "owners": len(owners), "physical_terms": terms, "rows": len(slate), "drawings": len(rows),
                  "missing_molstore_before": len(missing), "missing_graphs_before": missing_graphs,
                  "inputs": inputs.digests, "spectra": spectra, "usage": scope.report(), "parts": parts}
        if len(parts) == 1:
            result["requests"] = {name: receipt.file_digest(stage / f"{name}.json") for name in PRODUCERS}
        if checkpoint_scope == "fold_paired":
            result["formula_limit"] = manifest["formula_limit"]
        if "training_sampling" in manifest:
            result["training_sampling"] = manifest["training_sampling"]
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "nomination", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--number", type=int)
    scope.add_argument("--all-parts", action="store_true", help="prepare every signed part of one complete V4 fold")
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--allow-fill", action="store_true")
    parser.add_argument("--checkpoint-scope", choices=("fold_paired", *STOCK_PANELS), default="fold_paired")
    params = vars(parser.parse_args())
    if not params.pop("all_parts"):
        print(json.dumps(prepare(**params)), flush=True)
        return
    if params["checkpoint_scope"] != "fold_paired" or not params["allow_fill"]:
        parser.error("whole-fold preparation requires paired V4 query parts and --allow-fill")
    nomination, out = map(check_unsealed, (params["nomination"], params.pop("out")))
    manifest_file = check_unsealed(nomination / "manifest.json")
    manifest = json.loads(manifest_file.read_text())
    fold_candidate_width(manifest)
    cap, formula_limit = manifest["limit"], manifest["formula_limit"]
    if params["cap"] != cap:
        parser.error("whole-fold preparation requires the exact signed training cap")
    stamp = receipt.file_digest(manifest_file)
    fold = manifest["scope"]["excluded_fold"]
    for part in manifest["parts"]:
        number = part["source_part"]["number"]
        shard = out / f"part-{number:06d}"
        if shard.is_dir():
            old = json.loads(check_unsealed(shard / "manifest.json").read_text())
            if ((old["fold"], old["part"], old["cap"]) != (fold, number, cap)
                    or old["inputs"].get(str(manifest_file)) != stamp
                    or old.get("formula_limit", FORMULA_LIMIT) != formula_limit
                    or old.get("training_sampling") != manifest.get("training_sampling")):
                raise ValueError("resume cannot substitute a prepared part or training-fold nomination")
            continue
        params["number"] = number
        done = prepare(**params, out=shard)
        print(json.dumps({k: done[k] for k in ("fold", "part", "rows", "physical_terms", "usage")}), flush=True)


if __name__ == "__main__":
    main()
