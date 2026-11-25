"""Bind guarded training spectra, served-composition lists and physical analogs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analogs import search_analogs
from casmi.chem import metric_keys
from casmi.compile_cache import grant
from casmi.data.mirrors import Mirrors, groups as copy_groups, is_copy
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.spectra import LIB_INDEX, SpectrumStore
from scripts.analog_ctx.coverage import PANELS_INPUT, SIMDATA, checked, index_for, panel_inputs, reference_guard, spectrum_inputs

NEGATIVES = Path("tmp/npneg_20261124")
SOURCES = {1: "decoys/decoys.parquet", 3: "decoys/hard.parquet", 5: "decoys/generated_far.parquet"}
MAX_DONORS = 8
MIN_NEGATIVES = 4


def cohort(data: Path, qstore: SpectrumStore, sizes: tuple[int, int], workers: int, inputs: dict
           ) -> tuple[pl.DataFrame, pl.DataFrame]:
    guard = data / SIMDATA / "guard-v2"
    manifest = json.loads((guard / "manifest.json").read_text())
    for field in ("outer-keys.parquet", "fit-scans.npy"):
        inputs[field] = manifest["outputs"][field]
        checked(guard / field, inputs[field])
    outer = pl.read_parquet(guard / "outer-keys.parquet")["metric_key"]
    scans = np.load(guard / "fit-scans.npy", allow_pickle=False)
    checked(qstore.path / "meta.parquet", manifest["inputs"]["corpus/spectra_store/meta.parquet"])
    plan_path = data / NEGATIVES / "slots.npz"
    inputs["negative_plan"] = receipt.file_digest(plan_path)
    plan_header = json.loads((data / NEGATIVES / "plan.json").read_text())
    if inputs["negative_plan"]["sha256"] != plan_header["plan_sha256"]:
        raise ValueError("negative slots differ from the registered served-composition plan")
    with np.load(plan_path, allow_pickle=False) as plan:
        sources, rows = plan["source"], plan["row"]

    archive_path = "tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet"
    owners = pl.read_parquet(checked(data / archive_path, manifest["inputs"][archive_path]),
                             columns=["mol_id", "smiles", "metric_key", "formula"])
    if len(owners) != len(rows) or not np.array_equal(owners["mol_id"], np.arange(len(owners))):
        raise ValueError("rival slot rows do not address the guarded corpus owners")
    if ((rows >= 0) & ~np.isin(sources, list(SOURCES))).any():
        raise ValueError("negative plan refers to an unknown source")
    anchor_path = data / "e2s/isomers/anchors/own.npy"
    anchor = np.load(checked(anchor_path, manifest["inputs"]["e2s/isomers/anchors/own.npy"]), mmap_mode="r")
    flags = np.load(data / "e2s/isomers/flags.npy", mmap_mode="r")
    np_owner = (anchor >= 0) & ((flags[anchor] & (COCONUT | LOTUS)) != 0)

    # Take one measured public view per owner without using a chemistry label to pick the scan.
    public = scans[qstore.lib_id[scans] != LIB_INDEX["enveda-180"]]
    public_owner = qstore.mol_id[public]
    run_rng = np.random.default_rng(20261124)
    order = run_rng.permutation(len(public))
    distinct, idx = np.unique(public_owner[order], return_index=True)
    representative = public[order[idx]]
    width = (rows[distinct] >= 0).sum(-1)
    acceptable = (width >= MIN_NEGATIVES) & ~owners["metric_key"].gather(distinct).is_in(outer.implode()).to_numpy()
    distinct, representative = distinct[acceptable], representative[acceptable]
    _, canonical = np.unique(owners["metric_key"].gather(distinct).to_numpy(), return_index=True)
    distinct, representative = distinct[canonical], representative[canonical]
    owner_parts = []
    scan_parts = []
    for count, natural_product in zip(sizes, (True, False), strict=True):
        inds = np.flatnonzero(np_owner[distinct] == natural_product)
        if len(inds) < count:
            raise ValueError("eligible guarded owners cannot fill the registered composition")
        pick = run_rng.choice(inds, count, replace=False)
        owner_parts.append(distinct[pick])
        scan_parts.append(representative[pick])
    selected = np.concatenate(owner_parts).astype(np.int64)
    chosen_scans = np.concatenate(scan_parts).astype(np.int64)
    q = owners[selected].with_columns(qid=pl.Series(selected), spectra=pl.Series([[int(s)] for s in chosen_scans]))
    candidates = q.select("qid", "smiles", "formula", "metric_key", slot=pl.lit(0, pl.Int64))
    local_source, local_row = sources[selected], rows[selected]
    rivals = []
    for code, filename in SOURCES.items():
        qi, ri = np.nonzero((local_source == code) & (local_row >= 0))
        if not len(qi):
            continue
        path = data / filename
        inputs[filename] = receipt.file_digest(path)
        physical = local_row[qi, ri].astype(np.int64)
        source = (pl.scan_parquet(path).select("smiles", "formula").with_row_index("physical")
                  .filter(pl.col("physical").is_in(pl.Series(physical).unique().implode())).collect())
        part = pl.DataFrame({"qid": selected[qi], "slot": ri + 1,
                             "physical": pl.Series(physical, dtype=pl.UInt32)})
        part = part.join(source, on="physical", validate="m:1", how="left").drop("physical")
        if part["smiles"].null_count():
            raise ValueError("negative slot addresses a missing molecule drawing")
        rivals.append(part)
    rival_rows = pl.concat(rivals)
    names = rival_rows["smiles"].unique().sort()
    key_map = names.to_frame().with_columns(metric_key=pl.Series(np.char.decode(metric_keys(names, workers), "ascii")))
    rival_rows = (rival_rows.join(key_map, on="smiles", validate="m:1")
                  .filter((pl.col("metric_key").str.len_bytes() == 14) & ~pl.col("metric_key").is_in(outer.implode()))
                  .join(q.select("qid", exact_formula="formula"), on="qid", validate="m:1"))
    if (rival_rows["formula"] != rival_rows["exact_formula"]).any():
        raise ValueError("the signed negative plan produced a different-formula rival")
    control = pl.concat([candidates, rival_rows.drop("exact_formula").select(candidates.columns)])
    control = control.sort(["qid", "slot"]).unique(["qid", "metric_key"], keep="first", maintain_order=True)
    ready = control.group_by("qid").len().filter(pl.col("len") > MIN_NEGATIVES).select("qid")
    return q.join(ready, on="qid", how="semi").sort("qid"), control.join(ready, on="qid", how="semi")


def self_exclusions(queries: pl.DataFrame, reference: pl.DataFrame, library: SpectrumStore, data: Path) -> pl.DataFrame:
    strict = (reference.select("mol_id", "metric_key")
              .join(queries.select("qid", "metric_key"), on="metric_key", how="inner", validate="m:1"))
    physical = pl.DataFrame({"mol_id": library.mol_id, "lib_row": np.arange(len(library), dtype=np.int64)})
    own = physical.join(strict.select("mol_id", "qid"), on="mol_id", how="inner").group_by("qid").agg("lib_row")
    mirror = Mirrors.open(library.path, data / "library/mirrors")
    valid = is_copy(mirror.pairs(), n_min=1)
    group = copy_groups(len(library), mirror.a[valid], mirror.b[valid])
    order = np.argsort(group, kind="stable")
    groups = group[order]
    exclusions = []
    for spectra, rows in queries.join(own, on="qid", how="left", maintain_order="left").select("spectra", "lib_row").iter_rows():
        # Every query scan addresses the corpus prefix. Expand both owner rows
        # and physical acquisition copies before the hybrid cutoffs.
        seeds = np.union1d(np.asarray(spectra, np.int64), np.asarray(rows or [], np.int64))
        roots = np.unique(group[seeds])
        lo = np.searchsorted(groups, roots, side="left")
        hi = np.searchsorted(groups, roots, side="right")
        exclusions.append(np.concatenate([order[a:b] for a, b in zip(lo, hi, strict=True)]).tolist())
    return queries.select("qid", "spectra").with_columns(pl.Series("exclude_spectra", exclusions))


def build(data: Path, out: Path, sizes: tuple[int, int], workers: int) -> dict:
    inputs = {}
    qstore = SpectrumStore(data / "corpus/spectra_store")
    library = SpectrumStore(data / "library/spectra_store")
    held_panels = {name: panel_inputs(data, name, inputs) for name in PANELS_INPUT}
    reference, blocked, guard = reference_guard(data, library, held_panels, workers)
    queries, candidates = cohort(data, qstore, sizes, workers, inputs)
    q = self_exclusions(queries, reference, library, data)
    index = index_for(data, library)
    inputs["corpus_spectrum_payload"] = spectrum_inputs(qstore.path)
    inputs["reference_spectrum_payload"] = spectrum_inputs(library.path)
    print(f"{len(queries):,} training queries, {len(candidates):,} exact-key candidate rows", flush=True)
    hits = search_analogs(q, qstore, index, workers, k_analogs=MAX_DONORS, rows=True, query_rows=True,
                          exclude_index_rows=np.flatnonzero(blocked))
    hits = hits.join(reference.select("mol_id", "metric_key", "smiles", "formula").cast({"mol_id": pl.Int64}),
                     on="mol_id", validate="m:1")
    hits = hits.sort(["qid", "sim", "mol_id"], descending=[False, True, False]).unique(
        ["qid", "metric_key"], keep="first", maintain_order=True)
    own_keys = queries.select("qid", "metric_key")
    if (blocked[hits["lib_row"].to_numpy()].any() or
            hits.join(own_keys, on=["qid", "metric_key"], how="semi").height):
        raise ValueError("guarded training donors recovered an excluded row or identity")
    queries.write_parquet(out / "queries.parquet")
    candidates.write_parquet(out / "candidates.parquet")
    hits.write_parquet(out / "hits.parquet")
    return {"inputs": inputs, "guard": guard, "index_generation": index.path.name, "queries": len(queries),
            "candidates": len(candidates), "donors": len(hits), "sources": receipt.source_digests(),
            "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.parquet"))}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--np-owners", type=int, default=3072)
    p.add_argument("--other-owners", type=int, default=1024)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".train-refs-") as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), stage, (args.np_owners, args.other_owners), grant())
        result["usage"] = scope.report()
        receipt.write(stage / "training-refs.json", result)
        stage.rename(args.out)


if __name__ == "__main__":
    main()
