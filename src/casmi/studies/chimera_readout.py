"""Frozen forward readout on original and expanded C3 lists, without training.

Queue ``dump`` then ``heads`` as CUDA jobs. The extra density pass preserves the
scorer's LL/explained outputs and receipts. Both head passes use the same saved
fold weights, compiled BF16 MLP and FP32 reductions. Other queries retain their
stored readout exactly; a matched BF16 control isolates head precision changes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from casmi.studies.poe import FOLDS, SHORT

ROOT = Path(__file__).resolve().parents[3]
BASE_PEAKS = ROOT / "data/tmp/w2_p1_20261022/peaks/fwd_v2_union"
READOUT = ROOT / "data/tmp/w2_p1_20261022/models/readout_fwd_v2_mined8x_g.pt"
STATIC_SOURCE = ROOT / "scripts/fcp/transfer_readout.py"
BASE_MANIFEST = ROOT / "data/tmp/w2_p1_20261022/manifest.json"
OUT = ROOT / "data/tmp/refactor_20261106/chimera_readout"
KEYS = ["qid", "ik14"]
PEAK_FILES = ("dens.npy", "queries.parquet", "desc.npy", "w.npy", "cands.parquet", "max_peaks.txt")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bind(paths):
    return {str(Path(p).resolve()): digest(p) for p in paths}


def verify(bindings):
    for name, value in bindings.items():
        if digest(name) != value:
            raise ValueError(f"changed bound input/output: {name}")


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def atomic_parquet(path, frame):
    temporary = path.with_suffix(".tmp.parquet")
    frame.write_parquet(temporary)
    temporary.replace(path)


def unique(frame, name):
    if frame.select(KEYS).is_duplicated().any() or frame.select(KEYS).null_count().row(0) != (0, 0):
        raise ValueError(f"{name} has null or repeated candidate keys")


def global_folds(qids, mapping):
    """Verify the actual archived producer split before selecting any C3 subset."""
    mapping = mapping.sort("qid")
    if not qids.equals(mapping["qid"]) or mapping["qid"].n_unique() != mapping.height:
        raise ValueError("global readout query IDs differ from the original fold map")
    expected = np.random.default_rng(0).permutation(len(qids)) % 5
    if not np.array_equal(mapping["fold"].to_numpy(), expected):
        raise ValueError("fold map differs from the archived readout producer")
    return dict(mapping.select("qid", "fold").iter_rows())


def require_gpu():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native CUDA BF16 required; no CPU, FP32 or eager neural fallback")


def runtime():
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(), "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32}


def dump_inputs(args):
    return [args.candidates, args.ckpt, args.queries, Path(__file__),
            ROOT / "src/casmi/forward/model.py", ROOT / "src/casmi/forward/score.py",
            ROOT / "src/casmi/forward/transfer.py", ROOT / "src/casmi/forward/data.py",
            ROOT / "src/casmi/forward/train.py", ROOT / "src/casmi/cuda_graph.py",
            ROOT / "src/casmi/forward/reductions.py", ROOT / "src/casmi/forward/pooling.py",
            ROOT / "src/casmi/forward/fragset.py", ROOT / "src/casmi/transformer.py",
            ROOT / "src/casmi/batchbuf.py", ROOT / "src/casmi/config.py", ROOT / "src/casmi/device.py",
            ROOT / "src/casmi/molstore.py", ROOT / "src/casmi/fragments.py", ROOT / "src/casmi/chem.py",
            ROOT / "src/casmi/spectra.py", ROOT / "src/casmi/cache.py", BASE_MANIFEST,
            *(args.peaks / n for n in PEAK_FILES), *sorted(args.spectra.iterdir())]


def baseline_checkpoint(path, manifest):
    expected = json.loads(Path(manifest).read_text())["inputs"]["forward_v2"]["sha256"]
    if digest(path) != expected:
        raise ValueError("density checkpoint differs from the archived baseline forward v2")
    return expected


def dump(args):
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
    from casmi.forward.data import BatchShape, item_costs
    from casmi.forward.score import candidate_store, load_model
    from casmi.forward.train import make_collator
    from casmi.forward.transfer import PackedPeaks, PeakExport, peak_descriptors, peak_positions
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    started = time.monotonic()
    checkpoint_hash = baseline_checkpoint(args.ckpt, BASE_MANIFEST)
    bindings = bind(dump_inputs(args))
    receipt = args.out / "dump.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous.get("complete") and previous["bindings"] == bindings:
            verify(previous["outputs"])
            print("reuse complete bound density dump", flush=True)
            return
        raise ValueError("density output directory belongs to a different execution")
    use_expandable_segments()
    require_gpu()
    candidates = pl.read_parquet(args.candidates, columns=[*KEYS, "smiles"]).sort(KEYS)
    unique(candidates, "density candidates")
    queries = dict(read_queries(args.queries).select("qid", "spectra").iter_rows())
    spectra = SpectrumStore(args.spectra)
    store, mol_rows = candidate_store(candidates["smiles"].to_list(), args.workers)
    model, cfg = load_model(args.ckpt, torch.device("cuda"))
    if cfg.max_peaks != int((args.peaks / "max_peaks.txt").read_text()):
        raise ValueError("new and archived peak truncation differ")
    ok = store.status[mol_rows] != 2
    lengths = np.diff(spectra.peak_off)
    items = [(i, int(m), list(queries[q])) for i, (m, q, valid) in
             enumerate(zip(mol_rows, candidates["qid"], ok, strict=True)) if valid]
    counts = np.zeros(candidates.height, np.int64)
    for i, _, specs in items:
        counts[i] = np.minimum(lengths[specs], cfg.max_peaks).sum()
    offsets = np.r_[0, counts.cumsum()]
    units, bases, positions = [], [], []
    acquisition_count = np.array([len(queries[q]) if valid else 0
                                  for q, valid in zip(candidates["qid"], ok, strict=True)])
    acquisition_off = np.r_[0, acquisition_count.cumsum()]
    for i, m, specs in items:
        kept = np.minimum(lengths[specs], cfg.max_peaks)
        per_spec = offsets[i] + np.r_[0, kept.cumsum()[:-1]]
        for a in range(0, len(specs), cfg.spectra_per_mol):
            b = min(a + cfg.spectra_per_mol, len(specs))
            units.append((i, m, specs[a:b]))
            bases.append(per_spec[a:b])
            positions.append(acquisition_off[i] + np.arange(a, b))
    costs = item_costs(store, lengths, [(m, specs) for _, m, specs in units], cfg.max_peaks)
    shape = BatchShape.fit(costs, cfg.pair_budget, cfg.shape_quantile, cfg.row_len,
                           cfg.chunk_len, cfg.edges_per_peak)
    collator = make_collator(spectra, shape, cfg)
    # Verify query descriptors/weights BEFORE the forward pass. These archived
    # query arrays will be shared by old and new candidates in both head contexts.
    query_layout = pl.read_parquet(args.peaks / "queries.parquet")
    qmap = {r["qid"]: r for r in query_layout.to_dicts()}
    old_desc = np.load(args.peaks / "desc.npy", mmap_mode="r")
    old_w = np.load(args.peaks / "w.npy", mmap_mode="r")
    for q in candidates["qid"].unique().sort():
        desc, weight = [], []
        for sid in queries[q]:
            mz, intensity = collator.peaks(sid)
            desc.append(peak_descriptors(mz, intensity, float(spectra.precursor_mz[sid]),
                                         collator.tol_ppm, collator.tol_abs))
            w = intensity.astype(np.float64) ** cfg.intensity_power
            weight.append((w / w.sum()).astype(np.float32))
        descriptor, weights = np.concatenate(desc), np.concatenate(weight)
        qo, n = qmap[q]["peak_off"], qmap[q]["n_peaks"]
        if n <= 0 or len(weights) != n or not np.array_equal(weights, old_w[qo:qo+n]) \
                or not np.array_equal(descriptor, old_desc[qo:qo+n]):
            raise ValueError(f"query {q} peak descriptors/weights differ from archived cache")
    target = args.out / "peaks"
    target.mkdir(parents=True, exist_ok=True)
    density_path = target / "dens.partial.npy"
    density = np.lib.format.open_memmap(density_path, mode="w+", dtype=np.float16, shape=(int(offsets[-1]),))
    written = np.zeros(int(offsets[-1]), bool)
    ll = np.full(int(acquisition_off[-1]), np.nan)
    explained = np.full_like(ll, np.nan)
    dataset = PackedPeaks(store, collator, units, costs, bases, positions)
    loader = DataLoader(dataset, batch_size=None, num_workers=args.workers, prefetch_factor=2)
    wrapper = PeakExport(model).eval()
    forward = GraphedForward(wrapper, compile_static(wrapper, cfg.compile_mode),
                             StaticBatch(shape, torch.device("cuda")), torch.bfloat16)
    print(f"density dump: {candidates.height} rows, {int(offsets[-1])} peak pairs, shape={vars(shape)}", flush=True)
    for index, batch in enumerate(loader, 1):
        out = forward(batch["buf"])
        real, pos = peak_positions(shape.views(batch["buf"].numpy())["peak_spec"], batch["base"].numpy())
        density[pos] = out["peak_dens"].cpu().numpy()[real].astype(np.float16)
        written[pos] = True
        n = batch["n_spectra"]
        spec_pos = batch["spectrum_position"].numpy()
        ll[spec_pos] = out["spec_ll"][:n].double().cpu().numpy()
        explained[spec_pos] = out["explained"][:n].double().cpu().numpy()
        if index % 50 == 0:
            print(f"density batch {index}; wall={time.monotonic()-started:.1f}s", flush=True)
    density.flush()
    if not written.all() or np.isnan(density).any() or not np.isfinite(ll).all() or not np.isfinite(explained).all():
        raise ValueError("incomplete or nonfinite density dump")
    del density
    density_path.replace(target / "dens.npy")
    layout = candidates.select(KEYS).with_columns(pl.Series("peak_off", offsets[:-1]), pl.Series("n_peaks", counts))
    layout = layout.with_columns(pl.when(pl.col("n_peaks") > 0).then(pl.col(c)).alias(c)
                                 for c in ("peak_off", "n_peaks"))
    atomic_parquet(target / "cands.parquet", layout)
    # Diagnostics only: the scorer's evidence remains unchanged and is what the
    # heads consume; these values are never substituted into its receipt.
    values = []
    for name, array in (("fwd_ll", ll), ("fwd_explained", explained)):
        sums = np.diff(np.r_[0., np.cumsum(array)][acquisition_off])
        if name == "fwd_explained":
            sums = np.divide(sums, acquisition_count, out=np.full_like(sums, np.nan), where=acquisition_count > 0)
        sums[~ok] = np.nan
        values.append(pl.Series(name, sums, nan_to_null=True))
    atomic_parquet(target / "scores.parquet", candidates.select(KEYS).with_columns(values))
    verify(bindings)
    atomic_json(receipt, {"complete": True, "bindings": bindings,
                         "outputs": bind(target / n for n in ("dens.npy", "cands.parquet", "scores.parquet")),
                         "dtype": "cuda_bfloat16", "compiled": True, "rows": candidates.height,
                         "supported_rows": int(ok.sum()), "peak_pairs": int(offsets[-1]),
                         "workers": args.workers, "shape": vars(shape), "max_peaks": cfg.max_peaks,
                         "forward_checkpoint_sha256": checkpoint_hash,
                         "runtime": runtime(),
                         "seconds": time.monotonic() - started})
    print(receipt.read_text(), flush=True)


def combine_layout(old_rows, new_rows, old_layout, new_layout, density_offset):
    """Keep exactly the two declared lists, never extra cached union candidates."""
    unique(old_rows, "original shortlist")
    unique(new_rows, "new rows")
    unique(old_layout, "old peak layout")
    unique(new_layout, "new peak layout")
    for name, table in (("old", old_layout), ("new", new_layout)):
        if any(not table.schema[c].is_integer() for c in ("peak_off", "n_peaks")):
            raise ValueError(f"{name} peak layout offsets/counts must be integers")
    old_layout = old_layout.with_columns(pl.col("peak_off", "n_peaks").cast(pl.Int64))
    new_layout = new_layout.with_columns(pl.col("peak_off", "n_peaks").cast(pl.Int64))
    if old_layout.filter((pl.col("peak_off") < 0) | (pl.col("n_peaks") < 0)
                         | (pl.col("peak_off") + pl.col("n_peaks") > density_offset)).height:
        raise ValueError("old peak layout offsets/counts are outside its density cache")
    if new_layout.filter((pl.col("peak_off") < 0) | (pl.col("n_peaks") < 0)).height:
        raise ValueError("new peak layout offsets/counts are negative")
    if old_rows.select(KEYS).join(new_rows.select(KEYS), on=KEYS, how="inner").height:
        raise ValueError("expanded candidates overlap original shortlist")
    old = old_rows.select(KEYS).join(old_layout, on=KEYS, how="left", validate="1:1")
    new = (new_rows.select(KEYS).join(new_layout, on=KEYS, how="left", validate="1:1")
           .with_columns(pl.col("peak_off") + density_offset))
    return pl.concat([old, new]).sort(KEYS)


def table_arrays(rows, layout, query_layout, qids, candidate_slots, peak_slots):
    """Pure CPU indexing contract; neural execution only happens in ``heads``."""
    rows = rows.join(layout, on=KEYS, how="left", validate="1:1").sort(KEYS)
    grouped = {q: t for (q,), t in rows.group_by("qid", maintain_order=True)}
    if query_layout["qid"].null_count() or query_layout["qid"].n_unique() != query_layout.height:
        raise ValueError("query peak layout has missing or repeated query IDs")
    qmap = {r["qid"]: r for r in query_layout.to_dicts()}
    Q, C = len(qids) + 1, candidate_slots
    off, ll = np.zeros((Q, C), np.int64), np.zeros((Q, C), np.float32)
    valid = np.zeros((Q, C), bool)
    qo, npk = np.zeros(Q, np.int64), np.zeros(Q, np.int64)
    for i, q in enumerate(qids):
        frame = grouped[int(q)]
        values = frame["fwd_ll"].to_numpy()
        supported = np.isfinite(values)
        if np.any(frame["fwd_ll"].is_not_null().to_numpy() & ~supported):
            raise ValueError("nonnull forward LL is nonfinite")
        n, count = len(frame), qmap[int(q)]["n_peaks"]
        if n > C or count <= 0 or count > peak_slots:
            raise ValueError("whole-query layout exceeds declared static dimensions or has no peaks")
        scored = frame.filter(pl.Series(supported))
        if (scored["peak_off"].null_count() or scored["n_peaks"].null_count()
                or not (scored["n_peaks"] == count).all()):
            raise ValueError("nonnull forward LL lacks matching query peak density")
        off[i, :n] = frame["peak_off"].fill_null(0).to_numpy()
        ll[i, :n] = np.where(supported, values, 0)
        valid[i, :n] = supported
        qo[i], npk[i] = qmap[int(q)]["peak_off"], count
    return rows, {"off": off, "ll": ll, "valid": valid, "qo": qo, "npk": npk}


def splice_readouts(original, expanded, c3_ids, control, treatment):
    """Complete keyed tables; unchanged non-C3 values and old physical-null masks."""
    outputs = []
    for source, replacements in ((original, control), (expanded, treatment)):
        unique(replacements, "C3 predictions")
        c3 = source.filter(pl.col("qid").is_in(c3_ids.implode())).select(KEYS)
        if not c3.sort(KEYS).equals(replacements.select(KEYS).sort(KEYS)):
            raise ValueError("C3 head predictions have incomplete or extra keys")
        result = source.select(*KEYS, "fwd_readout").join(
            replacements.rename({"fwd_readout": "replacement"}), on=KEYS, how="left", maintain_order="left")
        result = result.with_columns(pl.when(pl.col("qid").is_in(c3_ids.implode())).then(pl.col("replacement"))
                                     .otherwise(pl.col("fwd_readout")).cast(pl.Float32).alias("fwd_readout")).drop("replacement")
        outputs.append(result)
    for result in outputs:
        shared = original.select(*KEYS, "fwd_readout").join(result, on=KEYS, suffix="_new", validate="1:1")
        if not shared["fwd_readout"].is_null().equals(shared["fwd_readout_new"].is_null()):
            raise ValueError("an original readout null mask changed")
        unchanged = shared.filter(~pl.col("qid").is_in(c3_ids.implode()))
        if not unchanged["fwd_readout"].equals(unchanged["fwd_readout_new"]):
            raise ValueError("a non-C3 readout changed")
    return outputs


def verify_expansion(original, expanded, c3_ids):
    """The frozen baseline's evidence cannot change as a side effect of appending."""
    shared = original.join(expanded, on=KEYS, how="inner", suffix="_new", validate="1:1", maintain_order="left")
    if len(shared) != len(original):
        raise ValueError("expanded table dropped an original candidate")
    if any(not shared[c].equals(shared[c + "_new"]) for c in ("fwd_ll", "fwd_readout")):
        raise ValueError("expanded table changed original forward evidence")
    added = expanded.join(original.select(KEYS), on=KEYS, how="anti")
    if added.filter(~pl.col("qid").is_in(c3_ids.implode())).height:
        raise ValueError("expanded table adds candidates outside the declared C3 policy")
    return added


def heads(args):
    started = time.monotonic()
    dump_receipt = json.loads((args.out / "dump.json").read_text())
    if not dump_receipt.get("complete"):
        raise ValueError("complete bound density dump required")
    verify(dump_receipt["bindings"])
    verify(dump_receipt["outputs"])
    checkpoint_hash = baseline_checkpoint(args.ckpt, BASE_MANIFEST)
    readout_hash = json.loads(BASE_MANIFEST.read_text())["outputs"]["05"][str(READOUT.resolve())]["sha256"]
    if digest(args.readout) != readout_hash:
        raise ValueError("saved readout differs from the archived A3 five-fold readout")
    forward_receipt = json.loads(args.forward_receipt.read_text())
    if forward_receipt["references"].get(str(args.ckpt.resolve())) != checkpoint_hash \
            or dump_receipt.get("forward_checkpoint_sha256") != checkpoint_hash:
        raise ValueError("density and scorer forward checkpoints differ")
    verify(forward_receipt["references"])
    verify(forward_receipt["outputs"])
    dependencies = [args.shortlist, args.expanded, args.folds, args.readout, args.queries, STATIC_SOURCE,
                    Path(__file__), args.out / "dump.json", args.forward_receipt, args.ckpt, BASE_MANIFEST,
                    *(args.peaks / n for n in PEAK_FILES), *(Path(p) for p in dump_receipt["outputs"]),
                    *(Path(p) for p in forward_receipt["references"]), *(Path(p) for p in forward_receipt["outputs"])]
    bindings = bind(dependencies)
    receipt = args.out / "heads.json"
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if prior.get("complete") and prior["bindings"] == bindings:
            verify(prior["outputs"])
            print("reuse complete bound readouts", flush=True)
            return
        raise ValueError("readout output directory belongs to different inputs")
    require_gpu()
    original = pl.read_parquet(args.shortlist, columns=[*KEYS, "fwd_ll", "fwd_readout"]).sort(KEYS)
    expanded = pl.read_parquet(args.expanded, columns=[*KEYS, "fwd_ll", "fwd_readout"]).sort(KEYS)
    unique(original, "original shortlist")
    unique(expanded, "expanded shortlist")
    mapping = global_folds(original["qid"].unique().sort(), pl.read_parquet(args.folds))
    query_columns = ["qid", "cls"] if "qid" in pl.read_parquet_schema(args.queries) else ["cls"]
    query_class = pl.read_parquet(args.queries, columns=query_columns)
    if "qid" not in query_class.columns:
        query_class = query_class.with_row_index("qid")
    c3_ids = query_class.filter(pl.col("cls") == "C3")["qid"]
    c3_ids = original.select("qid").unique().join(pl.DataFrame({"qid": c3_ids}), on="qid", how="semi")["qid"].sort()
    verify_expansion(original, expanded, c3_ids)
    old_c3 = original.filter(pl.col("qid").is_in(c3_ids.implode()))
    all_c3 = expanded.filter(pl.col("qid").is_in(c3_ids.implode()))
    new = all_c3.join(old_c3.select(KEYS), on=KEYS, how="anti")
    old_layout = pl.read_parquet(args.peaks / "cands.parquet")
    new_layout = pl.read_parquet(args.out / "peaks/cands.parquet")
    old_density = np.load(args.peaks / "dens.npy", mmap_mode="r")
    new_density = np.load(args.out / "peaks/dens.npy", mmap_mode="r")
    if old_density.dtype != np.float16 or new_density.dtype != np.float16:
        raise ValueError("readout requires the declared float16 density cache")
    layout = combine_layout(old_c3, new, old_layout, new_layout, len(old_density))
    if layout.filter(pl.col("peak_off") + pl.col("n_peaks") > len(old_density) + len(new_density)).height:
        raise ValueError("expanded peak layout exceeds combined density cache")
    qlayout = pl.read_parquet(args.peaks / "queries.parquet")
    if qlayout.filter((pl.col("peak_off") < 0) | (pl.col("n_peaks") <= 0)
                      | pl.col("peak_off").is_null() | pl.col("n_peaks").is_null()
                      | (pl.col("peak_off") + pl.col("n_peaks") > len(np.load(args.peaks / "w.npy", mmap_mode="r")))).height:
        raise ValueError("query peak layout exceeds the archived descriptor/weight arrays")
    C = all_c3.group_by("qid").len()["len"].max()
    P = qlayout.filter(pl.col("qid").is_in(c3_ids.implode()))["n_peaks"].max()
    batch_queries = max(1, min(32, 2 ** int(np.floor(np.log2(max(1, 4194304 // (C * P)))))))
    device = torch.device("cuda")
    density = torch.as_tensor(np.r_[old_density, new_density, np.float16(-np.inf)], device=device)
    desc = torch.as_tensor(np.r_[np.load(args.peaks / "desc.npy"), np.zeros((1, 4), np.float32)],
                           device=device, dtype=torch.float32)
    weight = torch.as_tensor(np.r_[np.load(args.peaks / "w.npy"), np.float32(0)],
                             device=device, dtype=torch.float32)
    spec = importlib.util.spec_from_file_location("chimera_frozen_static_head", STATIC_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state = torch.load(args.readout, map_location=device, weights_only=False)
    if len(state["folds"]) != 5 or state["config"]["hidden"] != 32:
        raise ValueError("unexpected saved readout architecture/fold count")
    with torch.device(device):
        model = module.StaticReadout().eval().requires_grad_(False)

    def score(density_batch, descriptors, weights, ll, valid, pv):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model(density_batch, descriptors, weights, ll, valid, pv)
        raw = raw.masked_fill(~valid, -torch.inf)
        maximum = raw.amax(1, keepdim=True)
        return raw - torch.where(torch.isfinite(maximum), maximum, 0)

    compiled = torch.compile(score, fullgraph=True, dynamic=False)
    predictions = []
    for arm, rows in (("control", old_c3), ("treatment", all_c3)):
        ordered, arrays = table_arrays(rows, layout, qlayout, c3_ids.to_numpy(), C, P)
        tensors = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
        grouped = {q: t for (q,), t in ordered.group_by("qid", maintain_order=True)}
        position = torch.arange(P, device=device)
        padding = len(c3_ids)
        outputs = []
        for fold in range(5):
            model.load_state_dict(state["folds"][fold])
            selected = np.flatnonzero(np.array([mapping[int(q)] == fold for q in c3_ids]))
            with torch.inference_mode():
                for a in range(0, len(selected), batch_queries):
                    chosen = selected[a:a+batch_queries]
                    indices = np.full(batch_queries, padding, np.int64)
                    indices[:len(chosen)] = chosen
                    ix = torch.as_tensor(indices, device=device)
                    valid = tensors["valid"][ix]
                    pv = position[None, :] < tensors["npk"][ix, None]
                    dp = tensors["off"][ix, :, None] + position[None, None, :]
                    dp = torch.where(valid[:, :, None] & pv[:, None, :], dp, len(density)-1)
                    qp = tensors["qo"][ix, None] + position[None, :]
                    qp = torch.where(pv, qp, len(weight)-1)
                    out = compiled(density[dp], desc[qp], weight[qp], tensors["ll"][ix], valid, pv).cpu().numpy()
                    for local, i in enumerate(chosen):
                        q = int(c3_ids[int(i)])
                        frame = grouped[q]
                        mask = arrays["valid"][i, :len(frame)]
                        values = np.where(mask, out[local, :len(frame)], np.nan)
                        if not np.isfinite(values[mask]).all():
                            raise ValueError("nonfinite supported readout output")
                        outputs.append(frame.select(KEYS).with_columns(pl.Series("fwd_readout", values, nan_to_null=True)))
            print(f"{arm} head fold {fold}; wall={time.monotonic()-started:.1f}s", flush=True)
        predictions.append(pl.concat(outputs).sort(KEYS))
    control, treatment = splice_readouts(original, expanded, c3_ids, *predictions)
    atomic_parquet(args.out / "control_readout.parquet", control)
    atomic_parquet(args.out / "treatment_readout.parquet", treatment)
    parity = old_c3.select(*KEYS, "fwd_readout").join(control, on=KEYS, suffix="_new").drop_nulls()
    before, after = parity["fwd_readout"].to_numpy(), parity["fwd_readout_new"].to_numpy()
    difference = np.abs(before.astype(np.float64) - after)
    verify(bindings)
    atomic_json(receipt, {"complete": True, "bindings": bindings,
                         "outputs": bind(args.out / n for n in ("control_readout.parquet", "treatment_readout.parquet")),
                         "precision": "cuda_bfloat16_mlp_float32_reductions", "compiled": True,
                         "runtime": runtime(),
                         "fold_policy": "saved_head_k_on_original_global_fold_k", "global_queries": len(mapping),
                         "forward_checkpoint_sha256": checkpoint_hash, "readout_checkpoint_sha256": readout_hash,
                         "fold_mismatches": 0, "C3_queries": len(c3_ids), "control_rows": control.height,
                         "treatment_rows": treatment.height, "old_nulls_preserved": True,
                         "non_C3_unchanged": True, "static_shape": {"queries": batch_queries, "candidates": C, "peaks": P},
                         "new_nulls": treatment.join(original.select(KEYS), on=KEYS, how="anti")["fwd_readout"].null_count(),
                         "legacy_C3_score_parity": {"supported_rows": len(parity),
                             "pearson": float(np.corrcoef(before, after)[0, 1]),
                             "median_abs_diff": float(np.median(difference)), "max_abs_diff": float(difference.max())},
                         "seconds": time.monotonic() - started})
    print(receipt.read_text(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["dump", "heads"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/tmp/refactor_20261106/chimera_stage2/prepared_rows.parquet")
    ap.add_argument("--expanded", type=Path, default=ROOT / "data/tmp/refactor_20261106/chimera_stage2/expanded_short.parquet")
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--folds", type=Path, default=FOLDS)
    ap.add_argument("--peaks", type=Path, default=BASE_PEAKS)
    ap.add_argument("--readout", type=Path, default=READOUT)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs/forward/v2/best.pt")
    ap.add_argument("--forward-receipt", type=Path,
                    default=ROOT / "data/tmp/refactor_20261106/chimera_stage2/forward_00of01.json")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(args.out / "compiler_cache/inductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(args.out / "compiler_cache/triton"))
    {"dump": dump, "heads": heads}[args.stage](args)


if __name__ == "__main__":
    main()
