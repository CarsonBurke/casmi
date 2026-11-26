"""Export per-ion native evidence on fixed truth/rival drawing and scan pairs.

The paired readers share the counted graph, exact retained peak tape, and
physical acquisitions. Forward-v2 supplies its independently trained cut
weights on its own monoisotopic support. The E2E checkpoint supplies the
native kinetic isotope edges and learned CE pathways of its bound backbone.
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from casmi import receipt, usage
from casmi.batchbuf import views
from casmi.chem import ELEMENTS
from casmi.cuda_graph import use_expandable_segments
from casmi.device import amp_dtype
from casmi.e2s import gpumatch
from casmi.e2s.kpack import PackedSpectra, PackedStore, rows_id
from casmi.e2s.ktrain import CostTables
from casmi.forward.data import I_H, I_O, ITEMS, N_CARRIER, N_H, N_LOSS
from casmi.forward.kinetics import adduct_tables
from casmi.forward.likelihood import measurement_log_density
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.score import load_model
from casmi.isoformer import eval as iso_eval
from casmi.isoformer.checkpoints import load_checkpoint
from casmi.omni import data as odata
from casmi.omni.contracts import SPECTRUM_INDEX, structure_index

WIDE = Path("data/tmp/iso_rag_20261125/wide-donors")
TABLES = {
    "w1": Path("data/tmp/iso_unified_20261124/w1-packed"),
    "np500-k128": WIDE / "np500-k128-input/read-table",
    "h1-k128": WIDE / "h1-k128-input/read-table",
}
MATERIALIZE = ("peak", "formula", "iso", "column", "dmz_da", "log_share", "log_kernel", "gate")


def panel_table(panel: str) -> Path:
    return TABLES[{"np500": "np500-k128", "h1": "h1-k128"}.get(panel, panel)]


def swap_energies(rows, spectra):
    """Pair distinct finite CE vectors within a bag and physical instrument stratum."""
    donors = {}
    for qi, fields in enumerate(rows):
        strata = {}
        for scan in fields["spectra"]:
            ce = spectra.ce[scan]
            if np.isfinite(ce).any():
                k = (int(spectra.adduct_id[scan]), int(spectra.charge[scan]),
                     int(spectra.domain_id[scan]), int(spectra.lib_id[scan]))
                strata.setdefault(k, []).append(scan)
        for ids in strata.values():
            unused = sorted(ids)
            while unused:
                scan = unused.pop(0)
                options = [src for src in unused if not np.array_equal(spectra.ce[src], spectra.ce[scan],
                                                                        equal_nan=True)]
                if options:
                    # Precursor differences are never swapped. Prefer the most
                    # physically similar precursor among eligible partners.
                    partner = min(options, key=lambda t: (abs(spectra.precursor_mz[t]
                                                               - spectra.precursor_mz[scan]), t))
                    unused.remove(partner)
                    donors[qi, scan] = partner
                    donors[qi, partner] = scan
    return donors


def _load_panel(panel, pairs, path, max_units):
    build = json.loads((path / "build.json").read_text())
    if build.get("rows_id") != rows_id(path / "packed"):
        raise ValueError(f"{panel} table and packed drawing identifiers differ")
    kept_qids = pairs["qid"].to_list()
    t = (pl.scan_parquet(path / "table.parquet").filter(pl.col("ok") & pl.col("qid").is_in(kept_qids))
         .select("qid", "row").collect())
    q = pl.read_parquet(path / "queries.parquet", columns=["qid", "spectra"])
    store, spectra = PackedStore(path / "packed"), PackedSpectra.load(path / "spectra")
    raw_path = path / "raw_peaks.npy"
    source = Path(build["store"]) if build.get("store") else None
    raw = np.load(raw_path, mmap_mode="r") if raw_path.exists() else odata.store_peak_counts(spectra, source)
    count = json.loads((path / "count.json").read_text()) if (path / "count.json").exists() else None
    ep = path / "edges.npz"
    if not ep.is_file():
        raise ValueError(f"{panel} has no exact native edge count ledger")
    if count is None:
        # Wide-donor projections use links to the original count file.
        count = json.loads((ep.resolve().parent / "count.json").read_text())
    if count.get("output", {}).get("sha256") and receipt.file_digest(ep) != count["output"]:
        raise ValueError(f"{panel} edge count archive differs from its receipt")
    adducts = tuple(count["basis"]["adducts"])
    qscan = dict(q.select("qid", "spectra").iter_rows())
    view = t.group_by("qid").agg(pl.col("row").unique())
    available = {int(k): set(v) for k, v in view.iter_rows()}
    rows = pairs.sort("bag_id").to_dicts()
    cells = []
    for qi, row in enumerate(rows):
        query, scans = int(row["qid"]), list(map(int, row["spectra"]))
        original = qscan.get(query)
        # W1 guarded bags may drop audited unsafe acquisition copies. Other
        # physical scans must retain the signed owner's exact ordered subset.
        keep = set(scans)
        if original is None or not scans or len(keep) != len(scans) or [s for s in original if s in keep] != scans:
            raise ValueError(f"{panel} bag {row['bag_id']} has different ordered physical scans")
        for i, role in enumerate(("truth", "rival")):
            graph = int(row[f"{role}_row"])
            if graph not in available.get(query, set()):
                raise ValueError(f"{panel} bag {row['bag_id']} has an unbound drawing for {role}")
            for scan in scans:
                cells.append((2 * qi + i, qi, graph, scan))
    terms = np.asarray(cells, dtype=np.int64)
    read = odata.QueryReadSet(panel, store, spectra, odata.QueryCells.of_terms(*terms.T), cands=2)
    cost = CostTables(store, spectra, ep)
    exact = cost.instance_edges(read.i_mol, read.i_spec)
    if exact is None:
        raise ValueError("missing geometry totals")
    shapes, buckets = iso_eval._pack_read_batches(read, cost, cands=2, max_units=max_units,
                                                  eval_pairs=240_000, max_inst=96, edge_counts=exact)
    hits = int(count["widest"])
    if not 0 < hits <= 32:
        raise ValueError(f"invalid native hit bound {hits}")
    return rows, read, store, spectra, raw, shapes, buckets, exact, adducts, hits


def _device(a):
    return a.detach().cpu().numpy()


def _edge_output(peak, formula, iso, column, dmz_da, log_share, log_kernel, gate):
    return dict(zip(MATERIALIZE, (peak, formula, iso, column, dmz_da, log_share, log_kernel, gate), strict=True))


def fwd_geometry(v, shape, hits):
    batch, x = gpumatch.expand(v, shape)
    geometry, info = gpumatch.match(batch | x, shape.edges, hits)
    edge, over, hits = (int(info[x]) for x in ("edges", "edge_overflow", "hit_overflow"))
    if over or hits:
        raise RuntimeError(f"forward geometry overflow edges={over} hits={hits}")
    # The native Fwd-v2 Collator rounds measured residuals and m/z to FP32.
    packed = batch | {k: a.float() if k in ("e_dmz", "e_mz") else a for k, a in geometry.items()}
    return packed, x, edge


def fwd_edges(model, v, batch, x, n):
    inst = x["inst_spec"]
    observed_ce = v["s_ce"][inst]
    ce = torch.where(batch["spec_valid"][:, None], observed_ce, torch.nan)
    out = model(batch | {"ce": ce})
    peak, item = batch["e_peak"][:n], batch["e_item"][:n]
    sub = item // ITEMS
    ps = batch["peak_spec"][peak].long()
    lp = out["log_item"].reshape(-1)[item]
    if "peak_log_noise" in out:
        gate = out["noise_gate"][peak]
        peak_gate = out["noise_gate"]
    else:
        log_noise = out["log_noise"]
        signal = torch.log(-torch.expm1(log_noise))
        lp = lp - signal[ps]
        gate = out["noise_gate"][ps]
        peak_gate = out["noise_gate"][batch["peak_spec"].long()]
    residual = batch["e_dmz"][:n]
    kernel = measurement_log_density(batch["e_mz"][:n], residual, batch["domain_id"][ps].long(),
                                      batch["mode"][ps].long(), model.offset_ppm,
                                      model.log_sigma_ppm, model.log_sigma_abs)
    return (_edge_output(peak, x["row_formula"][sub], torch.zeros_like(sub), item % ITEMS, residual,
                         lp.float(), kernel.float(), gate.float()), out["spec_ll"], peak_gate)


def omni_edges(model, v, shape, hits, expected, frozen_peak_index):
    v = model.spectral_views(v)
    b, x = gpumatch.expand(v, shape)
    batch = b | x
    # The native backbone widens its packed indices before the model.
    batch = {k: a.long() if k in INDEX_FIELDS else a for k, a in batch.items()}
    sidx = structure_index(x)
    state = model.structure(batch, v, shape, sidx)
    query = model.query(v, shape, {k: x[k] for k in SPECTRUM_INDEX})
    emit = model.emission(state, query, batch, v, shape, sidx, shape.edges, hits, None, True)
    e = emit.table
    if e is None:
        raise ValueError("bound kinetic model did not export its edge table")
    n, error_edge, error_hits = int(e.n), int(emit.edge_overflow), int(emit.hit_overflow)
    if error_edge or error_hits or n != int(expected.sum()):
        raise RuntimeError(f"kinetic edge ledger mismatch {n}/{expected.sum()} edges={error_edge} hits={error_hits}")
    peak = e.peak[:n]
    inst = batch["peak_spec"][peak].long()
    actual = torch.bincount(inst, minlength=shape.spectra)
    if not np.array_equal(_device(actual)[:len(expected)], expected):
        raise RuntimeError("kinetic edge counts differ by physical instance")
    if not torch.equal(batch["peak_spec"].long(), frozen_peak_index.long()):
        raise RuntimeError("forward and kinetic peak indices disagree")
    mz = batch["peak_mz"][peak].float()
    domain, mode = batch["domain_id"][inst].long(), batch["mode"][inst].long()
    obs = model.emission
    offset = obs.offset_ppm.float()
    ppm = obs.log_sigma_ppm.float()
    absolute = obs.log_sigma_abs.float()
    sa = torch.exp(absolute[domain] if absolute.ndim else absolute)
    sigma = torch.sqrt((torch.exp(ppm[domain]) * mz * 1e-6).square() + sa.square())
    # EdgeTable keeps a calibrated residual in sigma units and a calibrated
    # ppm field. Restore raw Da using the measurement offset, rather than
    # recomputing a mass from a centroid approximation.
    residual = (e.ppm[:n] + offset[domain, mode]) * mz * 1e-6
    kernel = -0.5 * e.dmz[:n].square() - torch.log(sigma) - 0.5 * np.log(2.0 * np.pi)
    return (_edge_output(peak, e.table_row[:n], e.iso[:n], e.col[:n], residual, e.log_share[:n],
                         kernel, e.gate[:n]), emit.spec_ll, query.gate[x["peak_u"]])


def ion_keys(formula, column, iso, charge, adduct, carrier):
    """Canonical elemental ion counts plus isotope order and charge, in a portable fixed-width key."""
    j = np.asarray(column, dtype=np.int64)
    h = j // (N_LOSS * N_CARRIER) - N_H // 2
    water, slot = j // N_CARRIER % N_LOSS, j % N_CARRIER
    key = np.array(formula, dtype=np.int16, copy=True)
    key[:, I_H] += (h - 2 * water + np.where(slot == 0, np.sign(charge), 0)).astype(np.int16)
    key[:, I_O] -= water.astype(np.int16)
    key += (carrier[adduct] * slot[:, None]).astype(np.int16)
    if not (charge != 0).all():
        raise ValueError("a matched item has zero charge")
    wire = np.column_stack((key, iso, charge)).astype("<i2")
    # Use the bytes as a sortable exact identity rather than rounding a mass.
    return [row.tobytes() for row in wire], (key >= 0).all(axis=1)


def edge_batches(panel, rows, read, shapes, buckets, exact, spectra, raw, adducts, hits, fwd, omni, precision, swaps):
    store = read.store
    carrier = adduct_tables(adducts)["carrier"]
    formula_lengths = np.diff(store.formula_off)
    collator = [odata.QueryReadCollator(store, spectra, shape, raw) for shape in shapes]
    bag = np.asarray([row["bag_id"] for row in rows], dtype=np.int64)
    qid = np.asarray([row["qid"] for row in rows], dtype=np.int64)

    def keys(at, role, scan):
        return {"panel": pl.Series([panel] * len(at), dtype=pl.String), "bag_id": bag[at], "qid": qid[at],
                "role": pl.Series(np.asarray(["truth", "rival"])[role], dtype=pl.String), "scan": scan}

    for bi, bucket in enumerate(buckets):
        edge_tables, scan_tables, peak_tables = [], [], []
        shape = shapes[bucket]
        collated = collator[bucket](read, bi, include_physical_slots=True)
        host = views(collated["buf"], shape.layout()[0])
        v = views(collated["buf"].cuda(), shape.layout()[0])
        lo, hi = read.instances(bi)
        ua, ub = read.batch(bi)
        sid = read.i_spec[lo:hi]
        by_cell = read.i_cell[lo:hi]
        draw = read.i_mol[lo:hi]
        query_at = by_cell // 2
        role = by_cell % 2
        nscan = hi - lo
        slot = collated["slot_spec"]
        slot_owner = read.u_query[ua:ub][host["s_query"][:len(slot)].numpy()]
        swapped = np.asarray([swaps.get((int(q), int(s)), int(s)) for q, s in zip(slot_owner, slot, strict=True)])
        active_swap = np.asarray([swaps.get((int(q), int(s)), int(s)) != s
                                  for q, s in zip(query_at, sid, strict=True)])
        ce_source = np.asarray([swaps.get((int(q), int(s)), int(s)) for q, s in zip(query_at, sid, strict=True)])
        lengths = spectra.off[sid + 1] - spectra.off[sid]
        real_peaks = int(lengths.sum())
        peak_start = np.r_[0, np.cumsum(lengths[:-1])]
        local = np.arange(real_peaks) - np.repeat(peak_start, lengths)
        peak_inst = np.repeat(np.arange(nscan), lengths)
        f_batch, f_index, n_fwd = fwd_geometry(v, shape, hits)
        formula = _device(f_batch["formula_vec"])
        mol = host["i_mol"][:nscan].numpy().astype(np.int64)
        base = np.r_[0, np.cumsum(host["m_formulas"].numpy().astype(np.int64))[:-1]]
        peak_mz = _device(f_index["peak_mz"][:real_peaks])
        weight = _device(f_batch["peak_w"][:real_peaks])
        absolute_pos = spectra.off[sid[peak_inst]] + local
        if (not np.array_equal(peak_mz, spectra.mz[absolute_pos])
                or not np.array_equal(weight, spectra.w[absolute_pos])):
            raise RuntimeError("read collation moved or renormalized observed peaks")
        seen_right = {}

        for arm in ("right", "ce_swap") if active_swap.any() else ("right",):
            mask = np.ones(nscan, bool) if arm == "right" else active_swap
            moved = sid if arm == "right" else ce_source
            if arm == "right":
                vv = v
            else:
                # Only the CE vectors move. m/z, weights, precursor, graph,
                # ion support, raw scan counts and the acquisition mask stay fixed.
                other_ce = v["s_ce"].clone()
                other_ce[:len(slot)] = torch.as_tensor(spectra.ce[swapped], device=other_ce.device)
                vv = v | {"s_ce": other_ce}
            with torch.autocast("cuda", dtype=precision):
                result = {
                    "fwd": fwd_edges(fwd, vv, f_batch, f_index, n_fwd),
                    "omni": omni_edges(omni, vv, shape, hits, exact[lo:hi], f_batch["peak_spec"]),
                }
            p_live = mask[peak_inst]
            ip = peak_inst[p_live]
            for scorer, (devices, ll, gate) in result.items():
                e = {name: _device(a) for name, a in devices.items()}
                support = tuple(e[k] for k in ("peak", "formula", "iso", "column", "dmz_da"))
                if arm == "right":
                    seen_right[scorer] = support
                elif any(not np.array_equal(a, b) for a, b in zip(support, seen_right[scorer], strict=True)):
                    raise RuntimeError(f"CE-only swap changed {scorer}'s native geometry")
                edge_inst = peak_inst[e["peak"]]
                valid = mask[edge_inst]
                e = {name: values[valid] for name, values in e.items()}
                ie = edge_inst[valid]
                g = e["formula"] - base[mol[ie]]
                if (g < 0).any() or (g >= formula_lengths[draw[ie]]).any():
                    raise RuntimeError("ion formula row belongs to another candidate")
                charge, adduct = spectra.charge[sid[ie]], spectra.adduct_id[sid[ie]]
                k = keys(query_at[ie], role[ie], sid[ie])
                ion, physical_ion = ion_keys(formula[e["formula"]], e["column"], e["iso"], charge, adduct, carrier)
                edge_tables.append(pl.DataFrame(k | {
                    "peak": local[e["peak"]], "scorer": pl.Series([scorer] * len(ie), dtype=pl.String),
                    "arm": pl.Series([arm] * len(ie), dtype=pl.String),
                    "ion": pl.Series(ion, dtype=pl.Binary), "physical_ion": physical_ion,
                    "item_row": g, "iso": e["iso"], "column": e["column"], "dmz_da": e["dmz_da"],
                    "log_share": e["log_share"], "log_kernel": e["log_kernel"], "gate": e["gate"],
                }))
                sx = keys(query_at[mask], role[mask], sid[mask])
                ce = spectra.ce[moved[mask]]
                scan_tables.append(pl.DataFrame(sx | {
                    "scorer": [scorer] * int(mask.sum()), "arm": [arm] * int(mask.sum()),
                    "ce_from": moved[mask], "ce": ce.tolist(), "adduct": spectra.adduct_id[sid[mask]],
                    "charge": spectra.charge[sid[mask]], "domain": spectra.domain_id[sid[mask]],
                    "lib": spectra.lib_id[sid[mask]], "precursor_mz": spectra.precursor_mz[sid[mask]],
                    "spec_ll": _device(ll[:nscan])[mask], "drawing_row": draw[mask], "peak_count": lengths[mask],
                }))
                peak_tables.append(pl.DataFrame(keys(query_at[ip], role[ip], sid[ip]) | {
                    "peak": local[p_live], "scorer": [scorer] * len(ip), "arm": [arm] * len(ip),
                    "mz": peak_mz[p_live], "weight": weight[p_live],
                    "gate": _device(gate[:real_peaks].float())[p_live],
                }))
        yield {name: pl.concat(parts, how="vertical_relaxed").to_arrow()
               for name, parts in zip(("edges", "scans", "peaks"),
                                      (edge_tables, scan_tables, peak_tables), strict=True)}


def write_panel(out_dir, panel, batches):
    """One row group per model batch; memory never scales with panel size."""
    writers, outputs = {}, {}
    with ExitStack() as close:
        for batch in batches:
            for name, table in batch.items():
                if name not in writers:
                    path = outputs[name] = out_dir / f"{panel}-{name}.parquet"
                    writers[name] = close.enter_context(pq.ParquetWriter(path, table.schema, compression="zstd"))
                writer = writers[name]
                writer.write_table(table.cast(writer.schema))
    return {p.name: receipt.file_digest(p) for p in outputs.values()}


def _source_digest(path: Path) -> dict:
    return {"path": str(path), **receipt.file_digest(path)}


def run(args):
    pairs = pl.read_parquet(args.pairs)
    identity = ["panel", "bag_id"]
    if pairs.select(identity).n_unique() != pairs.height:
        raise ValueError("pair roster repeats a panel/bag")
    if args.panel:
        pairs = pairs.filter(pl.col("panel").is_in(args.panel))
    if not pairs.height:
        raise ValueError("no selected pairs")
    tables = dict(x.split("=", 1) for x in args.table)
    plans, sources = {}, {}
    for panel in pairs["panel"].unique(maintain_order=True):
        t = Path(tables[panel]) if panel in tables else panel_table(panel)
        plans[panel] = _load_panel(panel, pairs.filter(pl.col("panel") == panel), t, args.max_units)
        p = plans[panel]
        sources[panel] = {
            "build": _source_digest(t / "build.json"),
            "edges": _source_digest(t / "edges.npz"),
            "bags": len(p[0]), "instances": len(p[1].i_spec), "batches": len(p[6]), "edges_expected": int(p[7].sum()),
        }
    print(json.dumps(sources), flush=True)
    if args.check:
        return
    names = {p[-2] for p in plans.values()}
    if len(names) != 1:
        raise ValueError("panel adduct vocabularies differ")
    vocab = next(iter(names))
    use_expandable_segments()
    device = torch.device("cuda")
    precision = amp_dtype(device)
    fwd, _ = load_model(args.fwd, device)
    ck = load_checkpoint(args.omni)
    base = args.omni_base if args.omni_base else iso_eval._backbone_path(ck)
    omni = iso_eval._load_scoring_backbone(ck, args.omni, base, device)
    if tuple(omni.cfg.adducts) != vocab or fwd.cfg.n_adducts < len(vocab) or omni.cfg.lattice:
        raise ValueError("native checkpoint chemistry differs from the matched roster")
    if getattr(fwd, "residual", None) is not None:
        raise ValueError("the Fwd-v2 comparator must have exactly its native cut-only item support")
    args.out.mkdir(parents=True)
    outputs, swap_counts = {}, {}
    with usage.Scope() as scope, torch.no_grad():
        for panel, p in plans.items():
            rows, read, store, spectra, raw, shapes, buckets, exact, adducts, hits = p
            swaps = swap_energies(rows, spectra)
            batches = edge_batches(panel, rows, read, shapes, buckets, exact, spectra, raw, adducts, hits,
                                   fwd, omni, precision, swaps)
            panel_outputs = write_panel(args.out, panel, batches)
            outputs.update(panel_outputs)
            swap_counts[panel] = len(swaps)
            print(json.dumps({"panel": panel, "ce_swap_acquisitions": len(swaps), "outputs": panel_outputs}),
                  flush=True)
        receipt.write(args.out / "manifest.json", {
            "pairs": _source_digest(args.pairs), "fwd": _source_digest(args.fwd), "omni": _source_digest(args.omni),
            "omni_base": _source_digest(base), "source": _source_digest(Path(__file__)),
            "panels": sources, "adducts": vocab, "elements": ELEMENTS,
            "ion_key": "<i2 counts for ELEMENTS, isotope order, charge",
            "ce_swap_acquisitions": swap_counts, "outputs": outputs, "usage": scope.report(),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", action="append")
    parser.add_argument("--table", action="append", default=[], help="panel=compiled native table directory")
    parser.add_argument("--fwd", type=Path, default=Path("runs/forward/v2/best.pt"))
    parser.add_argument("--omni", type=Path, default=Path("runs/isoformer/e2e-v9-native-physics-3600/ema_fixed.pt"))
    parser.add_argument("--omni-base", type=Path)
    parser.add_argument("--max-units", type=int, default=12)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
