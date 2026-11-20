"""Score the signed D11 terminal contrast on exact physical scans with frozen f0."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.receipt import file_digest

DATA = Path("data")
PLAN = DATA / "tmp/denovo_value_20261120"
D10 = DATA / "tmp/denovo_crossed_20261120/pairs.parquet"
SIDE = DATA / "aligned/hardneg/v1/sides/c2rank_first128_r2_guarded"
RUN = DATA.resolve().parent / "runs/one/forward/f0/step4737"
CHECKPOINT = "ade3f2e6a8b3c2e3d7491496bea0b04353027cc58c554c66e313a7c55a7dfb35"
KEY = ["graph_sid", "spectrum_row"]


def check_cached_graphs(graphs, records, sids, rows):
    from casmi.structure.graph import clipped

    for sid, row in zip(sids, rows, strict=True):
        atom = slice(graphs["atom_off"][sid], graphs["atom_off"][sid + 1])
        bond = slice(graphs["bond_off"][sid], graphs["bond_off"][sid + 1])
        exact = clipped(graphs["atom"][atom]), graphs["bond"][bond], graphs["bond_feat"][bond]
        cached = records.atoms(row), *records.bond_arrays(row)
        if not all(np.array_equal(a, b) for a, b in zip(exact, cached, strict=True)):
            raise ValueError(f"Molstore row {row} differs from signed graph SID {sid}")


def prepare(out, workers):
    from casmi.e2s.kpack import PackedSpectra
    from casmi.forward.spectrum_subset import SpectrumSubset
    from casmi.molstore import MolStore, mol_cache
    from casmi.one import fdata, fread
    from casmi.spectra import CORPUS

    plan_path, side_path = PLAN / "teacher_plan.json", SIDE / "side.json"
    plan = json.loads(plan_path.read_text())
    for name, sha in plan["outputs"].items():
        if file_digest(PLAN / f"teacher_{name}.parquet")["sha256"] != sha:
            raise ValueError(f"Changed signed teacher input: {name}")
    if file_digest(PLAN / "branches.parquet")["sha256"] != plan["branches_sha256"]:
        raise ValueError("Changed signed D11 branch formulas")
    if file_digest(side_path)["sha256"] != plan["signed_side_sha256"] or (SIDE / "RETIRED.json").exists():
        raise ValueError("Teacher drawings need the signed guarded side")
    manifest = json.loads(side_path.read_text())
    for name, path in manifest["guard_files"].items():
        if file_digest(Path(path)) != manifest["inputs"][name]:
            raise ValueError(f"Changed candidate or acquisition embargo: {name}")
    guarded_rows = SIDE / "graph_pairs.parquet"
    if file_digest(guarded_rows) != manifest["files"]["graph_pairs.parquet"]:
        raise ValueError("Changed signed graph rows")
    request_path = PLAN / "teacher_requests.parquet"
    requests = pl.read_parquet(request_path).sort(KEY)
    if requests.select(KEY).is_duplicated().any():
        raise ValueError("Repeated physical score request")
    branches = pl.read_parquet(PLAN / "branches.parquet", columns=["formula", "fit_eligible"]).filter("fit_eligible")
    held = pl.read_parquet(D10, columns=["formula", "own", "donor"])
    held_scans = pl.concat([held["own"], held["donor"]]).unique().to_list()
    if branches["formula"].is_in(held["formula"].unique().to_list()).any() or requests["spectrum_row"].is_in(held_scans).any():
        raise ValueError("D10 formulas and physical scans must remain out of teacher preparation")
    signed_draws = pl.read_parquet(PLAN / "teacher_draws.parquet")
    from_draws = pl.concat([signed_draws.select("graph_sid", spectrum_row=view) for view in ("own", "donor")]).unique()
    if not from_draws.sort(KEY).equals(requests):
        raise ValueError("Teacher pairs and requested physical views disagree")
    guarded = pl.read_parquet(guarded_rows, columns=["bag_id", "metric_key", "graph_sid", "smiles"])
    if signed_draws.select("bag_id", "metric_key", "graph_sid").unique().join(
        guarded, on=["bag_id", "metric_key", "graph_sid"], how="anti"
    ).height:
        raise ValueError("A terminal drawing is absent from its guarded native bag")
    guard_keys, guard_scans = json.loads(Path(manifest["guard_files"]["ledger_exclusions"]).read_text())
    other_keys = pl.read_parquet(manifest["guard_files"]["protected_keys"], columns=["key"])["key"]
    if signed_draws["metric_key"].is_in(sorted(set(guard_keys) | set(other_keys))).any() or requests["spectrum_row"].is_in(guard_scans).any():
        raise ValueError("The teacher request contains an embargoed identity or acquisition")
    cache = mol_cache()
    graphs = cache.graphs
    if (graphs.root.name, graphs.generation()) != (manifest["graph_cache"], manifest["graph_generation"]):
        raise ValueError("Signed graph rows use another generation")
    drawings = guarded.select("graph_sid", "smiles").unique().join(
        requests.select("graph_sid").unique(), on="graph_sid", how="semi").sort("graph_sid")
    exact = drawings.join(graphs.found(drawings["smiles"]), on="smiles", validate="1:1", how="left")
    if not (exact["graph_sid"] == exact["row"]).fill_null(False).all():
        raise ValueError("A graph SID is not that exact signed drawing")
    graph_cols = graphs.columns()
    supported = fread.graph_supported(graph_cols, drawings["graph_sid"].to_numpy().astype(np.int64))
    draws = drawings.filter(pl.Series(supported))
    found_before = cache.found(draws["smiles"]).height
    mol_rows = cache.rows(draws["smiles"], workers=workers, chunk=8, commit_rows=512)
    check_cached_graphs(graph_cols, MolStore(cache), draws["graph_sid"].to_numpy().astype(np.int64), mol_rows)
    draws = draws.with_columns(mol_row=pl.Series(mol_rows))
    subset_path = CORPUS / "spectra_store"
    views = requests["spectrum_row"].unique().sort().to_numpy().astype(np.int64)
    vocabulary = hashlib.sha256((subset_path / "adducts.txt").read_bytes()).hexdigest()
    spectra = SpectrumSubset(subset_path, views, expected_vocabulary_sha256=vocabulary)
    valid = np.flatnonzero((spectra.adduct_id >= 0) & np.isin(spectra.adducts.charge[spectra.adduct_id], [-1, 1]))
    pack = PackedSpectra.build(spectra, valid, max_peaks=128, power=.5)
    pack.save(out / "spectra")
    finite_view = pl.DataFrame({"spectrum_row": pl.Series(views[valid], dtype=pl.UInt32), "local": valid})
    read = (requests.join(draws.select("graph_sid", "mol_row"), on="graph_sid", how="inner", validate="m:1")
            .join(finite_view, on="spectrum_row", how="inner", validate="m:1").sort(KEY))
    if read.is_empty():
        raise ValueError("No supported F score requests")
    read.write_parquet(out / "instances.parquet")
    ids = read["graph_sid"].to_numpy().astype(np.int64)
    np.savez(out / "instances.npz", row=ids, mol_row=read["mol_row"].to_numpy(), spec=read["local"].to_numpy())
    jobs = fread.chunks(ids, graph_cols["atom_off"])
    nchunks = {str(i): sum(k == i for k, _ in jobs) for i in range(len(fdata.SHAPES))}
    return {
        "step": 4737, "checkpoint_sha256": CHECKPOINT, "weights": "EMA",
        "score_basis": "native f0 log likelihood, BF16 forward, unrounded float32 export",
        "requests_sha256": plan["outputs"]["requests"],
        "plan": file_digest(plan_path), "heldout": file_digest(D10), "guarded_side": file_digest(side_path),
        "graph_generation": graphs.generation(), "fragment_cache": cache.root.name,
        "cache_generation": cache.generation(), "spectra_source_stamps": spectra.source_stamps,
        "adduct_vocab_sha256": vocabulary, "pack": {"max_peaks": 128, "intensity_power": .5},
        "requested": requests.height, "drawings": drawings.height, "new_fragment_rows": draws.height - found_before,
        "requested_scans": len(views), "readable": read.height, "chunks_by_shape": nchunks,
        "arrays": {str(p.relative_to(out)): file_digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    }


def score_cpu(out):
    """Run the native F reference in float32 on small, uncompiled CPU batches."""
    from dataclasses import replace

    import torch

    from casmi.e2s.kpack import PackedSpectra
    from casmi.molstore import MolStore, mol_cache
    from casmi.one import fdata, fread

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    model, saved = fread.load(RUN, torch.device("cpu"))
    step = saved["step"]
    del saved
    with np.load(out / "instances.npz") as data:
        sids, rows, scans = (data[key] for key in ("row", "mol_row", "spec"))
    cache = mol_cache()
    plans = fread.chunks(sids, cache.graphs.columns()["atom_off"])
    store = fread.RegisteredRecords(MolStore(cache), dict(zip(sids.tolist(), rows.tolist(), strict=True)))
    packed = fdata.Spectra(PackedSpectra.load(out / "spectra"))
    spectra = {int(s): fdata.spectrum(packed, int(s)) for s in np.unique(scans)}
    scores = np.full(len(sids), np.nan, dtype=np.float32)
    batches = 0
    with torch.inference_mode():
        for bucket, instances in plans:
            base = fdata.SHAPES[bucket]
            group_sids, starts = np.unique(sids[instances], return_index=True)
            bounds = np.r_[starts, len(instances)]
            for g in range(0, len(group_sids), 8):
                end = min(g + 8, len(group_sids))
                n = int(bounds[end] - bounds[g])
                shape = replace(base, rows=end - g, spectra=n, edges=min(base.edges, n * base.peaks * 64))
                batch = fdata.Batch.empty(shape, wire=True)
                positions = []
                for i in range(g, end):
                    idx = instances[bounds[i]:bounds[i + 1]]
                    sid = int(group_sids[i])
                    rec = fdata.record(store, sid, shape.frags)
                    if rec is None:
                        continue
                    if not batch.add(sid, rec, [spectra[int(scans[p])] for p in idx]):
                        raise ValueError("A D11 CPU batch exceeded its edge or slot capacity")
                    positions.extend(idx.tolist())
                if positions:
                    buf = torch.from_numpy(batch.buf)
                    inputs = fdata.on_device(fdata.wire_of(shape).views(buf))
                    scores[positions] = model(inputs)["ll"][:len(positions)].float().numpy()
                    batches += 1
    np.savez(out / "ll_0.npz", ll=scores, mine=np.ones(len(scores), dtype=bool))
    (out / "read_0.json").write_text(json.dumps({"step": step, "backend": "cpu-fp32", "batches": batches,
                                                "unread": int((~np.isfinite(scores)).sum())}, indent=2) + "\n")


def score(out, workers, device):
    from casmi.cache import write_part
    from casmi.molstore import mol_cache
    from casmi.one import fread

    prep = json.loads((out / "prepare.json").read_text())
    if prep["checkpoint_sha256"] != file_digest(RUN / "last.pt")["sha256"]:
        raise ValueError("Unexpected F checkpoint")
    cache = mol_cache()
    if (cache.root.name, cache.generation(), cache.graphs.generation()) != (
        prep["fragment_cache"], prep["cache_generation"], prep["graph_generation"]
    ):
        raise ValueError("Physical graph or fragment generations changed before reading")
    if any(file_digest(out / name) != digest for name, digest in prep["arrays"].items()):
        raise ValueError("Prepared sparse physical score inputs were changed")
    if file_digest(PLAN / "teacher_requests.parquet")["sha256"] != prep["requests_sha256"]:
        raise ValueError("Teacher request source changed")
    if device == "cpu":
        score_cpu(out)
    else:
        fread.read(RUN, out, shard=0, shards=1, workers=workers)
    read = json.loads((out / "read_0.json").read_text())
    if read["step"] != prep["step"]:
        raise ValueError("Forward reader returned a different checkpoint step")
    table = pl.read_parquet(out / "instances.parquet")
    with np.load(out / "ll_0.npz") as saved:
        if not saved["mine"].all() or len(saved["ll"]) != len(table):
            raise ValueError("Forward batches failed to address a prepared physical request")
        ll = saved["ll"]
        table = table.select(KEY).with_columns(ll=pl.Series(np.where(np.isfinite(ll), ll, np.nan)).fill_nan(None))
    all_rows = pl.read_parquet(PLAN / "teacher_requests.parquet").join(table, on=KEY, how="left", validate="1:1")
    path = out / "scores.parquet"
    write_part(all_rows.sort(KEY), path)
    return {**prep, "weights": "EMA", "backend": "cpu-fp32" if device == "cpu" else "cuda-bf16",
            "score_basis": "native f0 log likelihood, unrounded float32 export",
            "read": file_digest(out / "read_0.json"), "finite": all_rows["ll"].is_finite().sum(),
            "scores_sha256": file_digest(path)["sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.stage == "prepare":
        args.out.mkdir(parents=True, exist_ok=False)
    elif (args.out / "receipt.json").exists():
        raise FileExistsError("The published teacher receipt already owns this output directory")
    with usage.Scope() as scope:
        report = (prepare(args.out, args.workers) if args.stage == "prepare"
                  else score(args.out, args.workers, args.device))
    report.update(scope=scope.report(), main=usage.process())
    (args.out / ("prepare.json" if args.stage == "prepare" else "receipt.json")).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
