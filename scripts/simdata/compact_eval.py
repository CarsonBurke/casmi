"""Replay held forward panels from compact molecule and acquisition records."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, compiled, use_expandable_segments
from casmi.e2s.gpumatch import count_rows, item_table
from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store
from casmi.forward.data import BatchOverflow, BatchShape, item_costs, pack_greedy
from casmi.forward.predict import _sum_acquisitions
from casmi.forward.rearrangement import Palette
from casmi.forward.refit import PreparedFit, signed
from casmi.forward.residual_resident import Geometry, ResidualResident
from casmi.forward.resident import ResidentCollator
from casmi.forward.resident_data import pack_spectra, sealed_stamp
from casmi.forward.score import candidate_store, load_model
from casmi.forward.train import Schedule, TrainConfig, fit_batch_shape
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from scripts.simdata.evaluate import H1, panel
from scripts.simdata.geometry import build_support


def lookup_records(data: Path, name: str, candidates: pl.DataFrame):
    if name == "clean-z":
        return MolStore(data / "molstore/corpus"), candidates["qid"].to_numpy()
    if name != "h1":
        return candidate_store(candidates["smiles"].to_list(), grant())
    cache = mol_cache(data / H1 / "run/tree/data/cache")
    keys = candidates.select("smiles")
    rows = keys.join(cache.found(keys["smiles"].unique()), on="smiles", how="left", validate="m:1", maintain_order="left")
    if rows["row"].null_count():
        raise ValueError("the served cache has no physical record for an H1 row")
    return MolStore(cache), rows["row"].to_numpy()


def shard_queries(queries: pl.DataFrame, candidates: pl.DataFrame, shard: int, shards: int) -> pl.DataFrame:
    if shards == 1:
        return queries.sort("qid")
    counts = candidates.group_by("qid").len()
    per_query = (queries.select("qid").join(counts, on="qid", how="left", validate="1:1").fill_null(0)
                 .sort(["len", "qid"], descending=[True, False]))
    totals = np.zeros(shards, np.int64)
    wanted = set()
    for qid, count in per_query.iter_rows():
        place = int(np.argmin(totals))
        totals[place] += count
        if place == shard:
            wanted.add(qid)
    return queries.filter(pl.col("qid").is_in(wanted)).sort("qid")


def stage(data: Path, name: str, fit_dir: Path, out: Path, palette_dir: Path, shard: int, shards: int,
          native_shape: Path | None = None) -> dict:
    fit = PreparedFit.open(fit_dir)
    fit.require_whole_source()
    cfg = TrainConfig()
    apply_overrides(cfg, fit.manifest["recipe"])
    selected = panel(data, name, grant())
    qs = shard_queries(selected.queries, selected.candidates, shard, shards)
    cands = selected.candidates.filter(pl.col("qid").is_in(qs["qid"].implode()))
    store, mol_rows = lookup_records(data, name, cands)
    usable = store.status[mol_rows] != 2
    src_rows, compact_mol = np.unique(mol_rows[usable], return_inverse=True)
    spectra = SpectrumStore(selected.spectrum_path)
    scans_by_query = selected.acquisitions(spectra)
    adduct_names = spectra.adducts.names
    if adduct_names != (data / "corpus/spectra_store/adducts.txt").read_text().splitlines():
        raise ValueError("the held acquisition vocabulary differs from training")
    scans = np.unique(np.concatenate([scans_by_query[q] for q in qs["qid"]]))
    if (spectra.adduct_id[scans] < 0).any():
        raise ValueError("held query list includes an acquisition with no recognised adduct")
    queries = {q: np.searchsorted(scans, scans_by_query[q]).tolist() for q in qs["qid"]}

    raw = out / "replay"
    raw.mkdir()
    pack_spectra(spectra, scans, raw / "spectra", cfg.max_peaks, cfg.intensity_power)
    pack_store([(store, int(m)) for m in src_rows], raw / "molecules", chunk=2048, threads=grant(), sort_formulas=False)
    packed = PackedStore(raw / "molecules", sort_formulas=False)
    release = {f.relative_to(raw).as_posix(): {"content": receipt.file_digest(f), "stamp": sealed_stamp(f)}
               for f in sorted(raw.rglob("*")) if f.is_file()}
    receipt.write(raw / "manifest.json", {"files": release})

    data_rows, positions = [], []
    counts = np.zeros(len(cands), dtype=np.int64)
    total = 0
    for i, m, q in zip(np.flatnonzero(usable), compact_mol, cands["qid"].filter(pl.Series(usable)), strict=True):
        entries = queries[q]
        counts[i] = len(entries)
        for o in range(0, len(entries), cfg.spectra_per_mol):
            part = entries[o:o + cfg.spectra_per_mol]
            data_rows.append((int(m), part))
            positions.append(np.arange(total + o, total + o + len(part)))
        total += len(entries)
    lengths = np.diff(np.load(raw / "spectra/off.npy", mmap_mode="r"))
    costs = item_costs(packed, lengths, data_rows, cfg.max_peaks)
    shape = (BatchShape(**json.loads(native_shape.read_text())["shape"]) if native_shape else
             fit_batch_shape(costs, cfg, cfg.pair_budget))
    order = np.random.default_rng(0).permutation(len(data_rows))
    items = [data_rows[i] for i in order]
    schedule = Schedule.pack(items, pack_greedy(costs[order], shape.limits()))
    np.savez(out / "plan.npz", **vars(schedule), positions=np.concatenate([positions[i] for i in order]),
             offsets=np.r_[0, counts.cumsum()])

    palette_meta = json.loads((palette_dir / "manifest.json").read_text())
    fit_id = receipt.file_digest(fit_dir / "manifest.json")
    if palette_meta["fit"] != fit_id:
        raise ValueError("the read requires a palette made from this exact guarded fit")
    palette_path = signed(palette_dir / "palette.npz", palette_meta["output"])
    bank = Palette.load(palette_path)
    adduct = spectra.adduct_id[scans]
    view_keys = np.unique((np.repeat(schedule.mol, np.diff(schedule.spec_off)) << 16) | adduct[schedule.spec])
    views = np.stack((view_keys >> 16, view_keys & 65535), axis=1)
    # The uncut molecular ion has the largest neutral formula mass in the graph's record.
    formula_rows = [lo + int(np.argmax(packed.formula_mass[lo:hi]))
                    for lo, hi in zip(packed.formula_off[:-1], packed.formula_off[1:], strict=True)]
    formulae = packed.formulas[formula_rows]
    off, terms, mz = build_support(packed, bank, formulae, views, adduct_names, grant())
    geom = out / "geometry"
    geom.mkdir()
    np.savez(geom / "geometry.npz", view=views.astype(np.int32), off=off, term=terms, mz=mz)
    receipt.write(geom / "manifest.json", {"fit": fit_id, "resident": receipt.file_digest(raw / "manifest.json"),
                  "geometry": receipt.file_digest(geom / "geometry.npz"), "terms": bank.terms,
                  "palette": receipt.file_digest(palette_dir / "manifest.json")})
    cands.write_parquet(out / "panel.parquet")
    qs.write_parquet(out / "queries.parquet")
    return {"fit": fit_id, "shape": asdict(shape), "panel": name, "shard": [shard, shards], "queries": len(qs),
            "candidates": len(cands), "supported": int(usable.sum()), "acquisitions": int(total),
            "batches": len(schedule), "geometry_views": len(views), "geometry_terms": len(terms),
            "geometry_width": int(np.diff(off).max()),
            "bytes": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()),
            "inputs": {f: receipt.file_digest(out / f) for f in ("panel.parquet", "queries.parquet", "plan.npz",
                       "replay/manifest.json", "geometry/manifest.json")}}


@torch.no_grad()
def score(staged: Path, fit_dir: Path, checkpoints: dict[str, Path], out: Path, training_geometry: Path | None,
          fidelity: bool = False, legacy: Path | None = None) -> dict:
    fit = PreparedFit.open(fit_dir)
    prep = json.loads((staged / "manifest.json").read_text())
    if prep["fit"] != receipt.file_digest(fit_dir / "manifest.json"):
        raise ValueError("evaluation rows were bound to a different fit")
    for name, sig in prep["inputs"].items():
        signed(staged / name, sig)
    cfg = TrainConfig()
    apply_overrides(cfg, fit.manifest["recipe"])
    use_expandable_segments()
    device = torch.device("cuda")
    models = {}
    bank = Geometry.open(staged / "geometry", fit_dir, staged / "replay")
    for name, path in checkpoints.items():
        state = torch.load(path, weights_only=False, mmap=True, map_location="cpu")
        binding = state["split_binding"]
        if any(k != "trainer_source" and binding.get(k) != v for k, v in fit.binding.items()):
            raise ValueError(f"{name}: checkpoint lacks the exact joint forward identity embargo")
        model, model_cfg = load_model(path, device)
        if model_cfg.model.rearrangement_terms not in (0, bank.terms):
            raise ValueError(f"{name}: checkpoint and staged residual palette disagree")
        if model_cfg.model.rearrangement_terms:
            meta = staged / "geometry/manifest.json"
            signature = binding["simdata_variant"]["residual_geometry"]
            if training_geometry is None or json.loads(signed(training_geometry, signature).read_text())["palette"] != (
                    json.loads(meta.read_text())["palette"]):
                raise ValueError(f"{name}: staged residual formulas differ from those bound to training")
        models[name] = model
        del state
    if legacy is not None:
        if prep["panel"] != "np500" or "fwd_ll" in checkpoints:
            raise ValueError("the archived forward replay is an np500 incumbent")
        model, model_cfg = load_model(legacy, device)
        if model_cfg.model.rearrangement_terms:
            raise ValueError("the archived forward incumbent must use the original cut support")
        models["fwd_ll"] = model
        checkpoints = checkpoints | {"fwd_ll": legacy}

    raw = staged / "replay"
    manifest = json.loads((raw / "manifest.json").read_text())
    for name, record in manifest["files"].items():
        if sealed_stamp(raw / name) != record["stamp"]:
            raise ValueError(f"the staged resident file changed: {name}")
    store = PackedStore(raw / "molecules", sort_formulas=False)
    spectra = PackedSpectra.load(raw / "spectra")
    base = BatchShape(**prep["shape"])
    with_residual = any(m.cfg.rearrangement_terms for m in models.values())
    shape = bank.shape(base) if with_residual else base
    kwargs = {"window_capacity": 7 * shape.peaks}
    collator = (ResidualResident(store, spectra, shape, device, bank, **kwargs) if with_residual else
                ResidentCollator(store, spectra, shape, device, **kwargs))
    expand = compiled(collator.expand, variants=2, fullgraph=True)
    static = StaticBatch(shape, device)
    readers = {}
    head = None
    for name, model in models.items():
        forward = compile_static(model, cfg.compile_mode)
        readers[name] = GraphedForward(model, forward, static, torch.bfloat16,
                                       pool=head.graph_pool if head else lambda: None)
        if head is None:
            head = readers[name]
    with np.load(staged / "plan.npz", allow_pickle=False) as archive:
        schedule = Schedule(*(archive[n] for n in ("mol", "spec_off", "spec", "ends")))
        positions, offsets = archive["positions"], archive["offsets"]
    values = {k: np.full(offsets[-1], np.nan, np.float32) for k in readers}
    physical_batches = 0
    panel_rows = pl.read_parquet(staged / "panel.parquet")
    ions = {name: [] for name in readers}
    ion_scans, ion_owner = [], []

    def replay(items, ids, *, simulate=False):
        nonlocal physical_batches
        try:
            descriptor, n = collator.descriptor(items)
            fields, result = expand(torch.from_numpy(descriptor).to(device))
            overflow, second = result.tolist()
            if second and with_residual:
                raise ValueError("a staged candidate acquisition has no residual view")
            if overflow or second:
                raise BatchOverflow("resident matching")
        except BatchOverflow:
            if len(items) <= 1:
                raise
            mid = len(items) // 2
            cut = sum(len(s) for _, s in items[:mid])
            replay(items[:mid], ids[:cut], simulate=simulate)
            replay(items[mid:], ids[cut:], simulate=simulate)
            return
        if n != len(ids):
            raise ValueError("candidate acquisition plan and GPU collation disagree")
        static.load(collator.flatten(fields))
        if simulate:
            from casmi.aligned.synth import select_ions

            device_desc = torch.from_numpy(descriptor).to(device)
            molecular = count_rows(collator.compact(device_desc), collator.shape, native_order=True)
            row_spec = molecular["row_spec"].long()
            mass, _ = item_table(molecular["row_mass"], molecular["row_h"], molecular["row_o"],
                                 molecular["spec_charge"][row_spec], molecular["spec_carrier_mass"][row_spec],
                                 molecular["spec_carrier_h"][row_spec], molecular["spec_pmz"][row_spec])
            residue = collator.residual_items(device_desc, fields, molecular)[1] if with_residual else None
            base_rows = row_spec < n
            cut_mz = mass[base_rows].reshape(-1, 1)
            cut_specs = row_spec[base_rows].repeat_interleave(mass.shape[1])
            ion_scans.extend(s for _, scans in items for s in scans)
            ion_owner.extend(np.searchsorted(offsets, ids, side="right") - 1)
            for name, forward in readers.items():
                output = forward(None)
                logp = output["log_item"][base_rows].reshape(-1, 1)
                masses, specs = cut_mz, cut_specs
                if "residual_log_item" in output:
                    r = output["residual_log_item"][:n]
                    logp = torch.cat((logp, r.reshape(-1, 1)))
                    masses = torch.cat((masses, residue[:n].reshape(-1, 1)))
                    specs = torch.cat((specs, torch.arange(n, device=device).repeat_interleave(r.shape[1])))
                mz, log_mass, _, _ = select_ions(logp, masses, specs, n, 512, 128)
                ions[name].append((mz.cpu().numpy(), log_mass.float().cpu().numpy()))
            return
        for name, forward in readers.items():
            values[name][ids] = forward(None)["spec_ll"][:n].float().cpu().numpy()
        physical_batches += 1

    start = 0
    if prep["panel"] == "clean-z" and not fidelity:
        raise ValueError("the clean-z truth-only replay measures fidelity")
    if prep["panel"] != "clean-z":
        for items in schedule:
            stop = start + sum(len(s) for _, s in items)
            replay(items, positions[start:stop])
            start = stop
        if any(not np.isfinite(x).all() for x in values.values()):
            raise ValueError("non-finite or uncovered forward scores")
    if fidelity:
        first = positions[schedule.spec_off[:-1]]
        owners = np.searchsorted(offsets, first, side="right") - 1
        true = np.flatnonzero(panel_rows["is_true"].to_numpy()[owners])
        # One physical spelling per protected identity and query, fixed before any score.
        truth_rows = panel_rows.with_row_index("row").filter("is_true").unique("qid", keep="first")["row"].to_numpy()
        true = true[np.isin(owners[true], truth_rows)]
        slices = [slice(schedule.spec_off[i], schedule.spec_off[i + 1]) for i in true]
        items = [(int(schedule.mol[i]), schedule.spec[s].tolist()) for i, s in zip(true, slices, strict=True)]
        costs = item_costs(store, np.diff(spectra.off), items, cfg.max_peaks)
        cuts = np.r_[0, pack_greedy(costs, shape.limits())]
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            replay(items[lo:hi], np.concatenate([positions[s] for s in slices[lo:hi]]), simulate=True)
        if not ion_scans:
            raise ValueError("the fidelity read contains no supported truth acquisitions")
        output = {"scan": np.array(ion_scans), "qid": panel_rows["qid"][np.array(ion_owner)].to_numpy()}
        for name, parts in ions.items():
            output[f"{name}_mz"], output[f"{name}_log_mass"] = (np.concatenate(column) for column in zip(*parts, strict=True))
        np.savez(out / "truth-ions.npz", **output)
    for name, value in values.items():
        ll = _sum_acquisitions(value.astype(np.float64), offsets)
        ll[np.diff(offsets) == 0] = np.nan
        panel_rows = panel_rows.with_columns(pl.Series(name, ll, nan_to_null=True))
    panel_rows.write_parquet(out / "scores.parquet")
    return {"prep": receipt.file_digest(staged / "manifest.json"), "acquisitions": int(offsets[-1]),
            "planned_batches": len(schedule), "physical_batches": physical_batches,
            "scores": receipt.file_digest(out / "scores.parquet"),
            "fidelity_ions": receipt.file_digest(out / "truth-ions.npz") if fidelity else None,
            "checkpoints": {k: receipt.file_digest(v) for k, v in checkpoints.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("stage")
    prep.add_argument("panel", choices=("h1", "np500", "clean-z"))
    for label in ("data", "fit", "palette", "out"):
        prep.add_argument(label, type=Path)
    prep.add_argument("--shard", type=int, default=0)
    prep.add_argument("--shards", type=int, default=1)
    prep.add_argument("--native-shape", type=Path)
    run = sub.add_parser("score")
    for label in ("stage", "fit", "out"):
        run.add_argument(label, type=Path)
    run.add_argument("--arm", action="append", required=True, help="name=checkpoint")
    run.add_argument("--training-geometry", type=Path, help="signed geometry manifest for the residual checkpoint")
    run.add_argument("--fidelity", action="store_true")
    run.add_argument("--legacy", type=Path, help="archived forward-v2 incumbent for the exact np500 roster")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp:
        staged = Path(tmp)
        if args.action == "stage":
            if not 0 <= args.shard < args.shards:
                ap.error("shards are numbered from zero")
            result = stage(args.data, args.panel, args.fit, staged, args.palette, args.shard, args.shards, args.native_shape)
        else:
            arms = dict((name, Path(path)) for name, path in (arm.split("=", 1) for arm in args.arm))
            result = score(args.stage, args.fit, arms, staged, args.training_geometry, args.fidelity, args.legacy)
        result.update(scope=scope.report(), source=receipt.source_digests())
        receipt.write(staged / "manifest.json", result)
        staged.rename(args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "source"}, indent=2))


if __name__ == "__main__":
    main()
