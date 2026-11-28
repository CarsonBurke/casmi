"""Project guarded Flash neighbours into the legacy analogue features on a new slate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analogs import _block_features
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_library import KEY
from scripts.bench.incumbent_reference import tanimoto_packed
from scripts.frag_physics.roster import Inputs
from scripts.iso_rag import c1_census
from scripts.modifinder_align.donors import DonorBank
from scripts.specworld.assemble_union_plateau_features import ROOT, _artifact, _read
from scripts.specworld.evaluate_stage1 import FormulaCatalogue
from scripts.specworld.score_union_physics_v5 import _signed
from scripts.specworld.union_family_routes import SCAFFOLDS
from scripts.specworld.union_reference_roles import ROUTE

FORMAT = "casmi-union-stock-w1-analog-features-v1"
FEATURES = ("anb_max", "anb_wmean", "anb_t1", "anb_tmax5")
RESIDENT = Path("tmp/specworld_substructure_v2_20261127/resident")


def neighbor_scores(candidates, donors, candidate_fp, donor_fp) -> pl.DataFrame:
    """Use the legacy reductions after dropping the candidate's own exact key."""
    qid = candidates["qid"].to_numpy()
    keys = candidates["metric_key"].to_numpy()
    ids = candidates["isomer_row"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    values = np.full((len(qid), len(FEATURES)), np.nan, dtype=np.float32)
    for start, stop in zip(starts, np.r_[starts[1:], len(qid)], strict=True):
        selected = donors.get(int(qid[start]))
        if selected is None:
            continue
        indices, donor_keys, sims = selected
        if not len(indices):
            continue
        donor_bits = donor_fp[indices]
        t = tanimoto_packed(candidate_fp[ids[start:stop]], donor_bits)
        values[start:stop] = _block_features(t, sims)[:, :len(FEATURES)]
        for row in np.flatnonzero(np.isin(keys[start:stop], donor_keys)):
            beyond_own = donor_keys != keys[start + row]
            values[start + row] = (_block_features(t[row:row + 1, beyond_own], sims[beyond_own])[0, :len(FEATURES)]
                                   if beyond_own.any() else np.nan)
    return candidates.select(KEY).with_columns(
        pl.Series(name, values[:, j], nan_to_null=True) for j, name in enumerate(FEATURES)
    )


def w1(data: Path, held_root: Path, out: Path) -> dict:
    data, held_root, out = map(check_unsealed, (data, held_root, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        roots = data / ROOT
        base, wide = (held_root / name for name in ("top3-features", "legacy-append-features"))
        top3, both = (_read(inputs, path / "manifest.json") for path in (base, wide))
        if top3["panel"] != "w1" or both["panel"] != "w1" or top3["owners"] != 1713 or both["owners"] != 1713:
            raise ValueError("expected the exact W1 disjoint Top3 and appended menus")
        slate_path = _signed(base, top3["slate"])
        slate = _read(inputs, slate_path)
        physical = pl.read_parquet(_artifact(inputs, slate_path.parent, slate, "queries.parquet"),
                                   columns=["qid", "bag_id", "spectra"]).sort("qid")
        candidates = pl.read_parquet(_artifact(inputs, wide, both, "features.parquet"),
                                     columns=[*KEY, "isomer_row"]).sort(KEY)
        route_root = roots / "family-routes"
        route = _read(inputs, route_root / "manifest.json", ROUTE)
        owners = pl.read_parquet(_artifact(inputs, route_root, route, "keys.parquet")).sort("qid")
        fit_scans = pl.read_parquet(_artifact(inputs, route_root, route, "routes.parquet"),
                                    columns=["scan", "mol_id", "metric_key"])
        analog = _read(inputs, data / c1_census.ANALOG)["guard"]
        bank = _read(inputs, data / c1_census.GUARD / "manifest.json", analog["guard"])
        query_path = inputs.bind(data / c1_census.W1, bank["inputs"][str(c1_census.W1)])
        current = c1_census.read_queries(query_path).select("qid", "mol_id", "key", "spectra").cast(
            {"qid": pl.Int64, "spectra": physical.schema["spectra"]},
        )
        if physical.select("qid", "spectra").join(current.select("qid", "spectra"),
                                                   on=["qid", "spectra"], how="anti").height:
            raise ValueError("reference-neighbour W1 bags differ from the signed query acquisitions")
        same = pl.read_parquet(inputs.bind(data / SCAFFOLDS, route["inputs"]["scaffolds"]), columns=["mol_id", "scaffold"])
        same = current.join(same.cast({"mol_id": current.schema["mol_id"]}), on="mol_id", validate="m:1")
        held = same.join(physical.select("qid"), on="qid", how="semi").select(
            "qid", "key",
            recipient_family=pl.when(pl.col("scaffold") == "").then(pl.concat_str(pl.lit("acyclic:"), "key"))
            .otherwise(pl.concat_str(pl.lit("murcko:"), "scaffold")),
        )
        if len(held) != len(physical) or held["recipient_family"].null_count():
            raise ValueError("W1 reference-neighbour family exclusion cannot resolve an exact query")
        rebind = inputs.bind(roots / "physics-v5/device-rebind.json")
        os.environ.setdefault(receipt.IDENTITY_REBIND, str(rebind))
        archive = DonorBank(data, set(held["key"]))
        nearby = archive.neighbors("w1", physical)
        for path in archive.inputs:
            inputs.bind(path)
        matches = pl.DataFrame(
            [(qid, item.mol_id, item.key, item.scan, item.similarity) for qid, rows in nearby.items() for item in rows],
            schema={"qid": pl.Int64, "mol_id": pl.Int64, "metric_key": pl.String, "scan": pl.Int64, "sim": pl.Float64},
            orient="row",
        )
        candidate_fp = FormulaCatalogue(inputs).store
        encoder = _read(inputs, roots / "matched-formula-stack/held/w1/prep/prep.json")
        if receipt.file_identity(candidate_fp.path / "fp.npy") != encoder["whole_fp_stamp"]:
            raise ValueError("analogue scores require the same cached candidate fingerprints used by V7")
        resident = data / RESIDENT
        packed = _read(inputs, resident / "pack.json")
        # V7's positive fingerprint rows are the sorted, signed V4 owner order.
        donors = np.load(inputs.bind(resident / "target.npy", packed["files"]["target"]), mmap_mode="r")
        if donors.dtype != np.uint8 or donors.shape != (len(owners), 256) or packed["owners"] != len(owners):
            raise ValueError("the archived donor fingerprint rows do not cover V4")
        guard = _read(inputs, roots / "v7-fold-roles/manifest.json")
        if guard["pack"] != receipt.file_digest(resident / "pack.json") or route["outputs"]["keys.parquet"] not in guard["inputs"].values():
            raise ValueError("V7 resident donor row order changed")
        eligible = (matches.join(fit_scans, on=["scan", "mol_id", "metric_key"], how="semi")
                    .join(owners.with_row_index("row").rename({"qid": "mol_id"}),
                          on=["mol_id", "metric_key"], validate="m:1")
                    .join(held.select("qid", "recipient_family"), on="qid", validate="m:1")
                    .filter((pl.col("family") != pl.col("recipient_family")) & pl.col("sim").is_finite() & pl.col("sim").gt(0))
                    .sort(["qid", "sim", "mol_id", "scan"], descending=[False, True, False, False])
                    .unique(["qid", "metric_key"], maintain_order=True).group_by("qid", maintain_order=True).head(25))
        lookup = {int(qid[0]): (rows["row"].to_numpy(), rows["metric_key"].to_numpy(), rows["sim"].to_numpy())
                  for qid, rows in eligible.group_by("qid", maintain_order=True)}
        scores = neighbor_scores(candidates, lookup, candidate_fp.fp, donors.view(np.uint64))
        stage = Path(scratch) / "features"
        stage.mkdir()
        scores.write_parquet(stage / "analogue.parquet")
        eligible.select("qid", "metric_key", "scan", "sim").write_parquet(stage / "donors.parquet")
        result = {"format": FORMAT, "inputs": inputs.digests, "queries": len(physical), "rows": len(candidates),
                  "donor_queries": len(lookup), "eligible_donors": len(eligible), "source_donors": len(matches),
                  "outputs": {file.name: receipt.file_digest(file) for file in stage.iterdir()}, "usage": scope.report()}
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--held-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(w1(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
