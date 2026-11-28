"""Bind literal clean Writer drawings to the stock native Physics/Forward sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.molstore import MolStore, mol_cache
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.forward_v4_fold import ARCHIVED_INPUTS
from scripts.specworld.prepare_union_native_shard import _pair_terms, native_shards
from scripts.specworld.score_union_forward_v4 import PAIRED_REQUEST, SESSION
from scripts.specworld.score_union_physics_v5 import DRAWING, H1_QUERY_ROOT, KEY, _exact_drawing_map, _ref
from scripts.specworld.union_native_stock import (
    HELD_SCOPES,
    NP500_RAW_SCOPE,
    QUERY_EXPORT_SHA,
    STOCK_RELEASES,
    np500_raw_bags,
)

FORMAT = "casmi-clean-writer-native-prepared-v1"
SCOPES = {
    "w1": "stock_external_w1_disj",
    "h1": "stock_external_h1",
    "np500": "stock_external_np500",
    "np500-perm": NP500_RAW_SCOPE,
}
CHECKPOINTS = {
    "physics-v5": Path("tmp/specworld_physics_v5_20261127/fit/ema_fixed.pt"),
    "forward-v4.0": Path("../runs/forward/v4-cascade-normuon/ema_fixed.pt"),
}
W1_READABILITY = {
    "tmp/iso_unified_20261124/w1-packed/spectra/kept.npy":
        "7ab30634dc7226e8ae490e66db3a555dc9132bc1a479728d77628f147b8a58fa",
    "tmp/forward_v3_20261126/held-peak-features/w1/off.npy":
        "3a1ceac5a90d8d7a6d5c1a0c65afc735d47b62f9552073c6e9d9527d067e7465",
}


def literal_layout(offers: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Give each exact spelling a receipt-local ordinal, never an IsomerStore row."""
    columns = [*KEY, "smiles", "formula"]
    if (offers.select(columns).null_count().row(0) != (0, 0, 0, 0)
            or offers.is_empty() or offers.select(KEY).is_duplicated().any()
            or not offers["qid"].dtype.is_integer()
            or not offers["metric_key"].str.contains(r"^[A-Z]{14}$").all()
            or (offers["smiles"].str.len_bytes() == 0).any()
            or (offers["formula"].str.len_bytes() == 0).any()):
        raise ValueError("expected distinct exact issued candidate keys with literal drawings")
    drawings = offers.select("metric_key", "smiles").unique().sort("smiles")
    if drawings["smiles"].is_duplicated().any():
        raise ValueError("the same literal drawing has conflicting metric keys")
    drawings = drawings.with_row_index("isomer_row").with_columns(pl.col("isomer_row").cast(pl.Int64))
    slate = offers.select(columns).join(drawings, on=["metric_key", "smiles"], validate="m:1").sort(KEY)
    return slate, drawings


def _physical(data: Path, panel: str, store: Path, queries: pl.DataFrame, inputs: Inputs) -> dict:
    physical_scope = "stock_external_np500" if panel == "np500-perm" else SCOPES[panel]
    held, _, _, count = HELD_SCOPES[physical_scope]
    root = data / H1_QUERY_ROOT
    manifest = inputs.bind(root / "manifest.json", QUERY_EXPORT_SHA)
    spec = json.loads(manifest.read_text())["panels"][held]
    if check_unsealed(Path(spec["raw_store"])) != store:
        raise ValueError("pool and stock physical scope must name the same acquisition store")
    path = inputs.bind(root / held / "queries.parquet", spec["outputs"]["queries.parquet"])
    signed = pl.read_parquet(path, columns=["qid", "spectra"]).cast(queries.schema).sort("qid")
    physical = {"archive_queries": _ref(path)}
    if panel == "np500-perm":
        signed, perm = np500_raw_bags(data, signed)
        physical["official_donation"] = perm
    if len(queries) != count or not queries.equals(signed):
        raise ValueError("native prep must preserve every archived query and its ordered physical acquisitions")
    return physical


def _checkpoint(data: Path, producer: str, proof: Path, inputs: Inputs) -> dict:
    folder, sha = STOCK_RELEASES[producer]
    release = inputs.bind(data / folder / "held-scores/scores.json", sha)
    binding = json.loads(release.read_text())["binding"]
    if binding["guard"] != receipt.file_digest(proof):
        raise ValueError("stock endpoint must attest the signed full-V4 audit")
    path = inputs.bind(data / CHECKPOINTS[producer], binding["checkpoint"])
    return {"path": str(path), **binding["checkpoint"]}


def prepare(data: Path, pool: Path, out: Path, *, allow_fill: bool = False) -> dict:
    data, pool, out = map(check_unsealed, (data, pool, out))
    inputs = Inputs()
    manifest = inputs.bind(pool / "manifest.json")
    orig = json.loads(manifest.read_text())
    panel = orig["panel"]
    if panel not in SCOPES:
        raise ValueError("expected the clean W1, H1 or NP500 roster")
    store = check_unsealed(Path(orig["store"]))
    files = {name: inputs.bind(pool / name, orig["outputs"][name]) for name in ("slate.parquet", "queries.parquet")}
    offers = pl.read_parquet(files["slate.parquet"], columns=[*KEY, "smiles", "formula"])
    queries = pl.read_parquet(files["queries.parquet"], columns=["qid", "spectra"]).sort("qid")
    physical = _physical(data, panel, store, queries, inputs)
    slate, drawings = literal_layout(offers)
    owners = queries.select("qid")
    if slate.select("qid").join(owners, on="qid", how="anti").height:
        raise ValueError("issued candidate belongs to another physical roster")

    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        unreadable = queries.select("qid").head(0)
        if panel == "w1":
            kept, offsets = (np.load(inputs.bind(data / name, digest), mmap_mode="r", allow_pickle=False)
                             for name, digest in W1_READABILITY.items())
            scans = queries.explode("spectra", empty_as_null=False)
            indices = scans["spectra"].to_numpy()
            unavailable = scans.filter(pl.Series(~kept[indices] | (offsets[indices + 1] <= offsets[indices])))
            if len(unavailable):
                unreadable = unavailable.select("qid").unique()
                if queries.join(unreadable, on="qid", how="semi")["spectra"].list.len().max() != 1:
                    raise ValueError("mixed readable and unreadable acquisitions require a new signed view")
        cache = mol_cache()
        generation = cache.generation()
        if cache.computed:
            raise ValueError("native scoring requires the shared persisted fragment cache")
        smiles = drawings["smiles"]
        found = cache.found(smiles)
        missing = smiles.filter(~smiles.is_in(found["smiles"].implode()))
        missing_graphs = len(missing) - cache.graphs.found(missing).height if len(missing) else 0
        if len(missing) and allow_fill:
            filled = cache.rows(missing, workers=min(2, grant()), chunk=256, commit_rows=2_048)
            found = pl.concat((found, pl.DataFrame({"smiles": missing, "row": filled}, schema=found.schema)))
        elif len(missing):
            raise ValueError(f"{len(missing)} literal records missing in fragment cache; admit an explicit cache fill")

        linked = drawings.join(found, on="smiles", how="left", validate="1:1", maintain_order="left")
        if linked["row"].null_count() or cache.generation() != generation:
            raise ValueError("the exact literal fragment-cache coordinates changed during preparation")
        supported = MolStore(cache).status[linked["row"].to_numpy()] != 2
        okay = linked.filter(pl.Series(supported))
        bridge, rows = _exact_drawing_map(okay.select(*DRAWING, "smiles"), okay["row"].to_numpy())
        graph_missing_rows = slate.join(linked.filter(pl.Series(~supported)).select("isomer_row"),
                                        on="isomer_row", how="semi")
        unreadable_rows = slate.join(unreadable, on="qid", how="semi")
        unscored = pl.concat((graph_missing_rows, unreadable_rows)).unique(subset=KEY).sort(KEY)
        slate = slate.join(unscored.select(KEY), on=KEY, how="anti")
        if not len(rows):
            raise ValueError("no issued literal drawing has supported native fragment geometry")
        unscored.write_parquet(stage / "unsupported.parquet")
        bridge.write_parquet(stage / "drawing_map.parquet")
        np.save(stage / "rows.npy", rows, allow_pickle=False)
        graph = {"kind": "cache_view", "generation": generation, "rows": _ref(stage / "rows.npy", out / "rows.npy")}
        proof = inputs.bind(data / "tmp/path_ion_full_20261126/audit.json", ARCHIVED_INPUTS["full_audit"])
        checkpoints = {name: _checkpoint(data, name, proof, inputs) for name in CHECKPOINTS}
        requests = {name: [] for name in checkpoints}
        terms = _pair_terms(queries, slate, None)
        for i, (block, _) in enumerate(native_shards(owners, terms)):
            local = Path(f"part-{i:06d}")
            folder = stage / local
            folder.mkdir()
            block.write_parquet(folder / "query_owners.parquet")
            slate.join(block, on="qid", how="semi").select(*KEY, "isomer_row").sort(KEY).write_parquet(folder / "slate.parquet")
            for name, checkpoint in checkpoints.items():
                path = folder / f"{name}.json"
                receipt.write(path, dict(
                    format=PAIRED_REQUEST, producer=name, fold=4, checkpoint_scope=SCOPES[panel],
                    fit_proof=_ref(proof), checkpoint=checkpoint, packed_graph=graph,
                    query_owners=_ref(folder / "query_owners.parquet", out / local / "query_owners.parquet"),
                    slate=_ref(folder / "slate.parquet", out / local / "slate.parquet"),
                    drawing_map=_ref(stage / "drawing_map.parquet", out / "drawing_map.parquet"),
                ))
                requests[name].append(_ref(path, out / local / path.name))
        sessions = {}
        for name, refs in requests.items():
            file = f"session-{name}.json"
            receipt.write(stage / file, {"format": SESSION, "requests": refs})
            sessions[name] = _ref(stage / file, out / file)
        result = {
            "format": FORMAT, "panel": panel, "checkpoint_scope": SCOPES[panel],
            "drawing_namespace": "receipt-local literal SMILES ordinals, not catalogue IsomerStore rows",
            "queries": len(owners), "rows": len(slate), "unsupported": len(unscored), "drawings": len(drawings),
            "terms": int(terms.sum()), "missing_fragments": len(missing), "missing_drawn_graphs": missing_graphs,
            "inputs": inputs.digests, "physical": physical, "sessions": sessions, "usage": scope.report(),
            "source": receipt.file_digest(Path(__file__)),
            "outputs": {name: receipt.file_digest(stage / name) for name in ("drawing_map.parquet", "unsupported.parquet", "rows.npy")},
        }
        receipt.write(stage / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-fill", action="store_true")
    result = prepare(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
