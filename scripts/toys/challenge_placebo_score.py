"""Frozen f0 and released c2 on preassigned same-formula placebo bags.

Run each phase in a separate process to keep the released writer and pinned
forward model's imports isolated. prepare-q/prepare-f perform no inference.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

WORK = Path(__file__).resolve().parents[2]
DATA = (WORK / "data").resolve()
MAIN = DATA.parent
CASE = DATA / "tmp/toys_20261119/astra/challenge_f0_placement"
ORIGINAL_LEDGER = (CASE / "displacement/placebo").resolve()
ledger_path = Path(os.environ.get("CASMI_PLACEBO_LEDGER_DIR", str(ORIGINAL_LEDGER)))
if not ledger_path.is_absolute():
    raise ValueError("CASMI_PLACEBO_LEDGER_DIR must name an absolute experiment directory")
PLACEBO = ledger_path.resolve()
OUT = PLACEBO / "scoring"
V = DATA / "eval_lists/v1"
RELEASE = DATA / "kaggle/casmi-writer-c2-insert"
SNAP = DATA / "tmp/basin_20261119/snap/src"
CROSS = CASE / "cross_writer/scoring"
BANKS = [
    DATA / f"tmp/aligned_20261116/submit/i_w1_{i}/work" / bank
    for i in (0, 1)
    for bank in ("cands", "written")
]
QKEY = ["spectra", "formula", "drawing_id"]
FKEY = ["sid", "spectrum_row"]


def endpoints(edges):
    return pl.concat(
        [
            edges.select(
                "edge_id",
                "qid",
                pl.lit(s).alias("side"),
                sid=f"{s}_scored_sid",
                drawing_id=f"{s}_drawing_id",
                formula=f"{s}_formula",
                native=f"{s}_q",
                ik14=f"{s}_ik14",
                source=f"{s}_source",
            )
            for s in ("rival", "truth")
        ]
    )


def token_map(drawings):
    # Native drawing IDs identify the exact q spelling, including duplicates of an issued key.
    inp = (
        pl.scan_parquet(CROSS / "inputs.parquet")
        .filter(pl.col("usable_identity"))
        .select("drawing_id", "token_start", "n_tokens")
        .join(drawings.lazy(), on="drawing_id", how="semi")
        .unique()
        .collect()
    )
    missing = drawings.join(inp, on="drawing_id", how="anti")
    pieces = [inp]
    if len(missing):
        offsets = 0
        for i, bank in enumerate(BANKS):
            lens = np.load(bank / "sp_off.npy", mmap_mode="r")
            m = missing.filter((pl.col("qid") % 2) * 2 + (pl.col("source") == "written").cast(pl.UInt8) == i)
            if len(m):
                raw = (
                    pl.scan_parquet(V / "rows.parquet")
                    .join(m.lazy(), on=["qid", "drawing_id", "source", "ik14"], how="semi")
                    .filter(pl.col("q_drawing_matches_key") & pl.col("q_smiles").is_not_null())
                    .select("drawing_id", "ik14")
                    .unique()
                    .collect()
                )
                table = (
                    pl.scan_parquet(bank / "cands.parquet")
                    .with_row_index("crow")
                    .filter(pl.col("canonical"))
                    .select("crow", "ik14")
                )
                rows = raw.join(table.collect(), on="ik14", validate="m:1")
                refs = np.load(bank / "c_sp.npy", mmap_mode="r")[rows["crow"].to_numpy()]
                pieces.append(
                    rows.select("drawing_id").with_columns(
                        token_start=pl.Series((lens[refs] + offsets).astype(np.int64)),
                        n_tokens=pl.Series(np.diff(lens)[refs].astype(np.uint16)),
                    )
                )
            offsets += int(lens[-1])
    out = pl.concat(pieces).unique()
    if out["drawing_id"].n_unique() != len(out):
        # Two kernel shards can contain identical canonical bytes at different offsets.
        arrays = [np.load(bank / "sp_tok.npy", mmap_mode="r") for bank in BANKS]
        boundaries = np.cumsum([0, *[len(a) for a in arrays]])
        for _, rows in out.filter(pl.col("drawing_id").is_duplicated()).group_by("drawing_id"):
            sequences = []
            for start, n in rows.select("token_start", "n_tokens").iter_rows():
                bank = int(np.searchsorted(boundaries, start, side="right") - 1)
                local = start - boundaries[bank]
                sequences.append(arrays[bank][local : local + n].tobytes())
            if len(set(sequences)) != 1:
                raise ValueError(f"nonidentical canonical spellings for drawing {rows['drawing_id'][0]}")
        out = out.sort("token_start").unique("drawing_id", keep="first")
    return out


def prepare_q():
    import torch
    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import BUCKETS, SLOTS, ScoreShape
    from casmi.aligned.wdata import _acquired, annotate, copy_peaks
    from casmi.aligned.writer import EVIDENCE, config_of

    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    edges = pl.read_parquet(PLACEBO / "edges.parquet")
    edges = edges.with_columns(pl.col("spectra").cast(pl.List(pl.Int64)))
    bases = endpoints(edges)
    bags = pl.read_parquet(PLACEBO / "bags.parquet").with_columns(pl.col("spectra").cast(pl.List(pl.Int64)))
    legs = bags.select("edge_id", "tier", "slot", "spectra").join(bases, on="edge_id")
    native = bases.join(edges.select("edge_id", "spectra"), on="edge_id").select(*QKEY, "native").unique(QKEY)
    pointers = token_map(bases.select("drawing_id", "qid", "source", "ik14").unique())
    archive = (
        pl.read_parquet(PLACEBO / "q_requests.parquet")
        .select(*QKEY, "q_cond")
        .with_columns(pl.col("spectra").cast(pl.List(pl.Int64)))
    )
    need = (
        pl.concat([legs.select(QKEY), archive.select(QKEY)], how="vertical_relaxed")
        .unique()
        .join(pointers, on="drawing_id", how="left", validate="m:1")
    )
    need = need.join(archive, on=QKEY, how="left", validate="1:1").with_columns(control=pl.lit(False))
    # Fixed equally spaced real native endpoints per length bucket instrument the release precision, never the donor choice.
    native = (
        native.join(pointers, on="drawing_id")
        .drop_nulls("native")
        .sort(["n_tokens", "drawing_id", "spectra"])
    )
    control = []
    for lo, hi in [(0, 56), (56, 88), (88, 162)]:
        grp = native.filter(pl.col("n_tokens").is_between(lo + 1, hi))
        if len(grp):
            control.append(grp[np.linspace(0, len(grp) - 1, min(12, len(grp)), dtype=int).tolist()])
    rows = pl.concat(
        [
            need,
            (pl.concat(control) if control else native.head(0))
            .rename({"native": "q_cond"})
            .with_columns(control=pl.lit(True))
            .select(need.columns),
        ]
    )
    groups = rows.select("spectra", "formula").unique().sort(["spectra", "formula"]).with_row_index("bag")
    rows = rows.join(groups, on=["spectra", "formula"]).sort(["bag", "drawing_id"]).with_row_index("req")
    rows.write_parquet(OUT / "q_plan.parquet")
    if rows.is_empty():
        return {"requests": 0, "controls": 0}
    groups.write_parquet(OUT / "q_bags.parquet")

    # Reuse the annotated packed spectra wherever the donor and candidate formulas agree. Otherwise annotate
    # the full peak list once per physical scan/formula and reuse it with the release's native quota selector.
    st = torch.load(RELEASE / "run/best.pt", weights_only=False, map_location="meta", mmap=True)
    config, vocab = config_of(st["config"]), Vocab(tuple(st["vocab"]))
    assert st["step"] == 3000 and all(
        tuple(json.loads((p / "vocab.json").read_text())["tokens"]) == vocab.tokens for p in BANKS
    )
    del st
    packroot = DATA / "aligned/wpack2"
    attrs = [
        "peak_off",
        "p_mz",
        "p_w",
        "p_n",
        "p_alt",
        "p_err",
        "p_kind",
        "s_adduct",
        "s_ce",
        "s_pmz",
        "m_formula",
    ]
    pack = SimpleNamespace(**{k: np.load(packroot / f"{k}.npy", mmap_mode="r") for k in attrs})
    scans = sorted(set(groups["spectra"].explode()))
    # pack.spectra.parquet spec_id is by definition the original corpus row index.
    mapped = (
        pl.scan_parquet(packroot / "spectra.parquet")
        .with_row_index("r")
        .filter(pl.col("spec_id").is_in(scans))
        .select("spec_id", "r")
        .collect()
    )
    loc = dict(mapped.iter_rows())
    formulas = formula_counts(groups["formula"].to_list())
    ss = groups["spectra"].to_list()
    cache = pl.read_parquet(CROSS / "bags.parquet").select(
        old="bag", formula="w1_formula", spectra="q_spectra"
    )
    matches = dict(
        groups.join(cache.unique(["formula", "spectra"]), on=["formula", "spectra"])
        .select("bag", "old")
        .iter_rows()
    )
    with np.load(CROSS / "evidence.npz") as z:
        old_rows = sorted(set(matches.values()))
        old_at = {v: i for i, v in enumerate(old_rows)}
        old = {k: z[k][old_rows] for k in ["formula", *EVIDENCE]}
    # Offline pack subformula annotations used raw float64 m/z. The release annotates its read-back float32 m/z.
    # Reuse retained peak arrays, but derive each exact release (scan, hypothesis formula) annotation only once.
    fallback = sorted(
        {(s, groups["formula"][i]) for i, bag in enumerate(ss) if i not in matches for s in bag}
    )
    missing = np.array(sorted({s for s, _ in fallback if s not in loc}), dtype=np.int64)
    extra = {}
    if fallback:
        src = SpectrumStore(DATA / "corpus/spectra_store")
        ac = Acquired.of(src, missing, vocab) if len(missing) else None
        deltas = np.load(packroot / "adduct_deltas.npy")
        for i in range(0, len(fallback), SLOTS):
            _, vals = ScoreShape(BUCKETS[0], config).empty(vocab.pad)
            forms = formula_counts([form for _, form in fallback[i : i + SLOTS]])
            for j, (s, form) in enumerate(fallback[i : i + SLOTS]):
                obj, idx = (pack, loc[s]) if s in loc else (ac, np.searchsorted(missing, s))
                copy_peaks(
                    j,
                    np.array([idx], np.int64),
                    config.peaks,
                    obj.peak_off,
                    obj.p_mz,
                    obj.p_w,
                    obj.s_adduct,
                    obj.s_ce,
                    obj.s_pmz,
                    *_acquired(vals),
                )
                annotate(vals, j, forms[j], deltas)
                mask = vals["p_slot"][j] == 0
                extra[s, form] = {
                    k: vals[k][j][mask].copy() if k.startswith("p_") else vals[k][j, 0].copy()
                    for k in EVIDENCE
                    if k.startswith(("p_", "s_"))
                }
    encoded = {k: [] for k in ["formula", *EVIDENCE]}
    for start in range(0, len(groups), SLOTS):
        _, vals = ScoreShape(BUCKETS[0], config).empty(vocab.pad)
        for j, i in enumerate(range(start, min(start + SLOTS, len(groups)))):
            bag, form = ss[i], groups["formula"][i]
            assert 0 < len(bag) <= config.spectra
            vals["formula"][j] = formulas[i]
            quota = config.peaks // len(bag)
            if i in matches:
                for k in encoded:
                    value = old[k][old_at[matches[i]]]
                    vals[k][j] = value[:, 0] if k == "s_ce" and value.ndim == 2 else value
                assert np.array_equal(vals["formula"][j], formulas[i])
                continue
            at = 0
            for slot, s in enumerate(bag):
                raw = extra[s, form]
                for k in ("s_adduct", "s_ce", "s_pmz"):
                    vals[k][j, slot] = raw[k]
                w = raw["p_w"]
                keep = np.sort(np.argsort(-w, kind="stable")[:quota]) if len(w) > quota else np.arange(len(w))
                dest = slice(at, at + len(keep))
                vals["p_slot"][j, dest] = slot
                for k in ("p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind"):
                    vals[k][j, dest] = raw[k][keep]
                at += len(keep)
        for k in encoded:
            encoded[k].append(vals[k][: min(SLOTS, len(groups) - start)].copy())
    np.savez(OUT / "q_evidence.npz", **{k: np.concatenate(v) for k, v in encoded.items()})
    return dict(
        endpoints=len(legs),
        requests=len(need),
        controls=sum(map(len, control)),
        missing_tokens=need["token_start"].null_count(),
        archived=need["q_cond"].count(),
        bag_formula_groups=len(groups),
        registered_packed_scans=len(loc),
        fresh_scan_formulas=len(extra),
    )


def fragment_rows(sids):
    # The native run sorted its physical graph-view instances by fragment row;
    # assignment.pos maps each in exactly that order into the (graph SID, scan) keys.
    # Several drawing IDs can share a graph SID, so a one-to-one drawing join is invalid.
    native = CASE / "scoring"
    wanted = np.unique(np.asarray(sids, dtype=np.int64))
    with np.load(native / "assignment.npz") as a, np.load(native / "instances.npz") as b:
        keys = a["keys"][a["pos"]]
        graph = keys >> 32
        mr = b["row"]
        use = np.isin(graph, wanted, kind="sort")
        pairs = pl.DataFrame({"sid": graph[use], "mrow": mr[use]}).unique()
    if pairs["sid"].n_unique() != len(pairs):
        raise ValueError("one native physical graph was evaluated against multiple fragment rows")
    mapping = dict(pairs.iter_rows())
    missing = sorted(set(wanted) - set(mapping))
    receipt = {
        "native_assignments": len(mapping),
        "old_index": 0,
        "existing_registered": 0,
        "requested_new_records": 0,
    }
    if missing:
        candidates = (
            pl.scan_parquet(V / "structures.parquet")
            .filter(pl.col("sid").is_in(missing))
            .select("sid", "drawing_id", "smiles")
            .unique("sid")
            .collect()
        )
        old = candidates.join(
            pl.read_parquet(native / "fragment_existing.parquet"), on="drawing_id", how="left", validate="1:1"
        )
        existing = old.drop_nulls("mrow")
        mapping.update(existing.select("sid", "mrow").iter_rows())
        receipt["old_index"] = len(existing)
        remainder = old.filter(pl.col("mrow").is_null()).select("sid", "smiles")
        if len(remainder):
            # The newer shared cache has the signed graph-row lookup and the array-backed fragment recipe.
            # Run it in its own process; the f0 model remains pinned to its historical source in this one.
            src = """
import json,sys
from pathlib import Path
import polars as pl
from casmi.molstore import GraphRecordCache,mol_cache
from casmi.structure.graph import graph_cache
task=json.load(sys.stdin)
candidates=pl.DataFrame(task["rows"])
cache=mol_cache()
assert isinstance(cache,GraphRecordCache) and cache.root.name=="molstore_k3_f8192_b370d7adc364"
existing=cache.found(candidates["smiles"])
absent=candidates.join(existing,on="smiles",how="anti")
if len(absent):
    if len(absent)>task["permitted_new"]:
        raise ValueError(f"{len(absent)} missing registered fragment rows")
    graph=graph_cache().found(absent["smiles"])
    bound=absent.join(graph,on="smiles",validate="1:1")
    assert len(bound)==len(absent) and (bound["row"]==bound["sid"]).all()
    ids=cache.rows(absent["smiles"],workers=1,chunk=max(1,len(absent)))
    existing=pl.concat([existing,absent.select("smiles").with_columns(row=pl.Series(ids))])
out=candidates.join(existing,on="smiles",validate="m:1").select("sid","row")
print(json.dumps({"mapping":out.rows(),"n_existing":len(candidates)-len(absent),"requested_new":len(absent)}))
"""
            child = subprocess.run(
                [sys.executable, "-c", src],
                cwd=MAIN,
                env={**os.environ, "PYTHONPATH": str(MAIN / "src")},
                input=json.dumps(
                    {"rows": remainder.to_dicts(), "permitted_new": 9 if PLACEBO == ORIGINAL_LEDGER else 0}
                ),
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            reply = json.loads(child.stdout.strip().splitlines()[-1])
            mapping.update(reply["mapping"])
            receipt["existing_registered"] = reply["n_existing"]
            receipt["requested_new_records"] = reply["requested_new"]
    (OUT / "f/fragment_binding.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return mapping


def shared_f():
    path = OUT / "shared_f.json"
    if not path.exists():
        return None
    other = MAIN / json.loads(path.read_text())["scoring"]
    assert other.resolve() != OUT.resolve()
    return other


def peer_slot_extent(other):
    """Recover a sibling's launch extent after its prepared instance arrays are removed."""
    receipt = other / "gpu.json"
    result = json.loads(receipt.read_text())["result"] if receipt.is_file() else {}
    extent = result.get("static_slot_extent")
    if extent is not None:
        return int(extent)
    instances = other / "f/instances.npz"
    if instances.is_file():
        with np.load(instances) as source:
            return len(source["spec"])
    return int(result.get("computed_views", 0))


def f_chunks(path, rows):
    from casmi.one import fread

    from casmi.molstore import MolStore, mol_cache

    mr = rows["row"].to_numpy()
    np.savez(path / "instances.npz", row=mr, spec=rows["spec"].to_numpy())
    jobs = fread.chunks(mr, MolStore(mol_cache()).atom_off)
    np.savez(
        path / "chunks.npz",
        index=np.concatenate([ix for _, ix in jobs]).astype(np.int32),
        offset=np.r_[0, np.cumsum([len(ix) for _, ix in jobs])],
        bucket=np.array([b for b, _ in jobs], np.int8),
        ng=[np.unique(mr[ix]).size for _, ix in jobs],
        profile=np.ones(len(jobs), bool),
    )
    prior = rows["f0_ll"].to_numpy()
    np.savez(
        path / "assignment.npz",
        archive=prior,
        pos=np.arange(len(mr)),
        control=np.flatnonzero(np.isfinite(prior)),
    )
    return len(jobs)


def prepare_f():
    import challenge_f0_score as native
    from casmi.one import fdata

    from casmi.e2s.kpack import PackedSpectra
    from casmi.spectra import SpectrumStore

    path = OUT / "f"
    path.mkdir(exist_ok=True)
    req = pl.read_parquet(PLACEBO / "f_requests.parquet")
    miss = req.filter(pl.col("f0_ll").is_null())
    if miss.is_empty():
        req.select(*FKEY, pl.lit(None, dtype=pl.Float64).alias("new_f")).head(0).write_parquet(
            OUT / "f_results.parquet"
        )
        return {"reads": 0, "cached": len(req)}
    # Six actual archived finite instances are re-read to bound reproduction error on this layout.
    old = req.drop_nulls("f0_ll").sort(FKEY)
    ctrl = old[np.linspace(0, len(old) - 1, min(6, len(old)), dtype=int).tolist()]
    allrows = pl.concat([miss, ctrl]).sort(FKEY)
    maps = fragment_rows(allrows["sid"].to_numpy())
    absent = allrows.filter(~pl.col("sid").is_in(list(maps)))
    absent.select(*FKEY).write_parquet(path / "unbound.parquet")
    if len(absent):
        raise ValueError(
            f"{len(absent)} graph-view pairs missing registered fragments; see {path / 'unbound.parquet'}"
        )
    viewids = np.unique(allrows["spectrum_row"].to_numpy())
    raw = SpectrumStore()

    class Compact:
        adducts = raw.adducts

        def peaks(self, i):
            return raw.peaks(int(viewids[i]))

    store = Compact()
    for k in ("adduct_id", "lib_id", "domain_id", "ce", "precursor_mz"):
        setattr(store, k, np.asarray(getattr(raw, k))[viewids])
    oldpack = PackedSpectra.load(CASE / "scoring/spectra")
    cached = {int(g): (oldpack, int(g)) for g in viewids if oldpack.kept[g]}
    other = shared_f()
    if other is not None:
        check = json.loads((other / "f/prepare.json").read_text())
        assert check["checkpoint"] == native.CHECKPOINT
        pp = PackedSpectra.load(other / "f/spectra")
        peerids = np.load(other / "f/corpus_scan_ids.npy")
        for ix in np.flatnonzero(np.isin(peerids, viewids)):
            cached.setdefault(int(peerids[ix]), (pp, int(ix)))
    new = np.flatnonzero(~np.isin(viewids, list(cached)))
    pack = PackedSpectra.build(store, ids=new, max_peaks=128, power=0.5)
    sp = fdata.Spectra(pack)
    peak_mz = []
    weights = []
    features = []
    offsets = [0]
    for i, g in enumerate(viewids):
        origin, j = cached.get(int(g), (pack, i))
        sl = slice(origin.off[j], origin.off[j + 1])
        peak_mz.append(origin.mz[sl])
        weights.append(origin.w[sl])
        features.append(origin.feat[sl] if origin is not pack else fdata.spectrum(sp, i).feat)
        if origin is not pack:
            for k in ("adduct_id", "charge", "carrier_mass", "carrier_h"):
                getattr(pack, k)[i] = getattr(origin, k)[j]
        offsets.append(offsets[-1] + len(weights[-1]))
    pack.mz = np.concatenate(peak_mz)
    pack.w = np.concatenate(weights)
    pack.feat = np.concatenate(features)
    pack.off = np.asarray(offsets, dtype=np.int64)
    pack.kept[:] = True
    pack.save(path / "spectra")
    np.save(path / "corpus_scan_ids.npy", viewids)
    allrows = allrows.with_columns(
        row=pl.Series([maps[s] for s in allrows["sid"]], dtype=pl.Int64),
        spec=pl.Series(np.searchsorted(viewids, allrows["spectrum_row"].to_numpy())),
    ).sort(["row", "spec"])
    allrows.write_parquet(path / "reads.parquet")
    chunks = f_chunks(path, allrows)
    (path / "prepare.json").write_text(json.dumps(dict(checkpoint=native.CHECKPOINT, step=4737)))
    return dict(
        reads=len(allrows),
        distinct_scans=len(viewids),
        reused_features=len(cached),
        graphs=len(maps),
        chunks=chunks,
        controls=len(ctrl),
    )


def read_f(*, profile=False):
    start = time.monotonic()
    import challenge_f0_score as native
    import torch

    if json.loads((OUT / "prepare-f.json").read_text())["result"]["reads"] == 0:
        return {"reads": 0, "all_cached": True}
    native.OUT = OUT / "f"
    base_acq = native.cache_acquisition
    other = shared_f()
    full = pl.read_parquet(native.OUT / "reads.parquet")
    shared = full.select(*FKEY).head(0).with_columns(new_f=pl.lit(None, dtype=pl.Float32))
    if other is not None:
        source_meta = json.loads((other / "f/prepare.json").read_text())
        assert source_meta["checkpoint"] == native.CHECKPOINT
        old = pl.read_parquet(other / "f_results.parquet").select(*FKEY, pl.col("new_f").cast(pl.Float32))
        shared = full.select(*FKEY).join(old, on=FKEY, validate="1:1")
    reads = full.join(shared.select(FKEY), on=FKEY, how="anti", maintain_order="left")
    if not len(reads):
        write_table(shared, OUT / "f_results.parquet")
        return {"imported_views": len(shared), "computed_views": 0}
    if len(shared):
        f_chunks(native.OUT, reads)
    # The compiled forward closes over the input slot lookup and two frozen acquisition buffers.
    # The sibling has already compiled identical BF16 math at larger table extents. Match its buffer
    # shapes only. The added indices are absent from every chunk and never identify a physical read.
    slot_extent = len(reads)
    acquisition_extent = 0
    if other is not None:
        slot_extent = max(slot_extent, peer_slot_extent(other))
        acquisition_extent = len(np.load(other / "f/corpus_scan_ids.npy", mmap_mode="r"))
        if slot_extent > len(reads):
            for name, fill in (("instances", 0), ("assignment", 0)):
                file = native.OUT / f"{name}.npz"
                with np.load(file) as src:
                    arrays = {k: src[k] for k in src.files}
                for k in ("row", "spec") if name == "instances" else ("pos", "archive"):
                    values = arrays[k]
                    # Map unused controls outside the real index range and keep their archival LL missing.
                    if k == "pos":
                        arrays[k] = np.arange(slot_extent)
                    else:
                        arrays[k] = np.pad(
                            values,
                            (0, slot_extent - len(values)),
                            constant_values=np.nan if k == "archive" else fill,
                        )
                np.savez(file, **arrays)
    acquisition_counts = {}

    def forward_tables(cond, noise, computed):
        pad = max(0, acquisition_extent - len(cond))
        if pad:

            def extend(array):
                return torch.cat((array, array.new_zeros((pad, *array.shape[1:]))))

            cond, noise = extend(cond), extend(noise)
        return cond, noise, computed

    def reuse(model, ids):
        path = native.OUT / "acquisition.pt"
        if path.exists():
            headers = torch.load(path, map_location="cpu", weights_only=True)
            if headers["checkpoint"] == native.CHECKPOINT and np.array_equal(headers["ids"].numpy(), ids):
                return forward_tables(*base_acq(model, ids))
            path.unlink()
        corpus = np.load(native.OUT / "corpus_scan_ids.npy")[ids]
        sources = [(V / "f0_step4737/acquisition.pt", None)]
        if other is not None:
            sources.append((other / "f/acquisition.pt", other / "f/corpus_scan_ids.npy"))
        used = np.zeros(len(ids), bool)
        saved = []
        for src, local in sources:
            archive = torch.load(src, map_location="cpu", weights_only=True)
            source_ids = archive["ids"].numpy()
            if local is not None:
                source_ids = np.load(local)[source_ids]
            assert archive["checkpoint"] == native.CHECKPOINT and (np.diff(source_ids) > 0).all()
            at = np.flatnonzero(np.isin(corpus, source_ids) & ~used)
            used[at] = True
            take = np.searchsorted(source_ids, corpus[at])
            saved.append((at, {k: archive[k][take] for k in ("cond", "noise")}))
        acquisition_counts.update(
            public=len(saved[0][0]),
            peer=len(saved[1][0]) if len(saved) > 1 else 0,
            computed=int((~used).sum()),
            all=len(ids),
        )
        if (~used).any():
            cond, noise, _ = base_acq(model, ids[~used])
            saved.append((np.flatnonzero(~used), {"cond": cond, "noise": noise}))
        outputs = {}
        for k in ("cond", "noise"):
            example = saved[0][1][k]
            out = torch.empty((len(corpus), *example.shape[1:]), dtype=example.dtype, device="cuda")
            for pos, values in saved:
                if len(pos):
                    out[torch.as_tensor(pos, device="cuda")] = values[k].to(device="cuda", dtype=out.dtype)
            outputs[k] = out
        tmp = path.with_suffix(".partial")
        torch.save(
            dict(
                checkpoint=native.CHECKPOINT,
                ids=torch.from_numpy(ids),
                **{k: v.cpu() for k, v in outputs.items()},
            ),
            tmp,
        )
        tmp.replace(path)
        return forward_tables(outputs["cond"], outputs["noise"], bool((~used).any()))

    native.cache_acquisition = reuse
    ready = time.monotonic()
    receipt = native.gpu(0, 2, profile=profile)
    scored = time.monotonic()
    with np.load(native.OUT / "ll_0.npz") as z:
        assert np.array_equal(np.flatnonzero(z["mine"]), np.arange(len(reads)))
        values = z["ll"][z["mine"]]
        assert np.isfinite(values).all()
        reads = reads.with_columns(new_f=pl.Series(values))
    write_table(pl.concat([reads.select(*FKEY, "new_f"), shared]), OUT / "f_results.parquet")
    return receipt | {
        "imported_views": len(shared),
        "computed_views": len(reads),
        "static_slot_extent": slot_extent,
        "static_acquisition_extent": max(acquisition_extent, reads["spec"].n_unique()),
        "acquisitions": acquisition_counts,
        "wrapper_s": {
            "bind_inputs": ready - start,
            "score": scored - ready,
            "publish": time.monotonic() - scored,
        },
    }


def formula_prior(model, device, tokens, gather, buckets):
    """Read residual exact canonical formula-only requests with the already loaded release."""
    import torch

    from casmi.inverse.annotate import formula_counts

    path = PLACEBO / "q_prior/missing.parquet"
    if not path.is_file():
        return {"state": "manifest absent"}
    missing = pl.read_parquet(path).sort("formula", "n_tokens", "drawing_id")
    if not len(missing):
        return {"state": "all archived", "n": 0}
    needed = len(missing)
    control_path = path.with_name("controls.parquet")
    control = (
        pl.read_parquet(control_path).select(*missing.columns, "prior") if control_path.is_file() else None
    )
    if control is not None:
        missing = pl.concat(
            [
                missing.with_columns(prior=pl.lit(None, dtype=pl.Float64)),
                control.with_columns(pl.col("prior").cast(pl.Float64)),
            ]
        )
    starts, lengths = missing["token_start"].to_numpy(), missing["n_tokens"].to_numpy().astype(np.int64)
    assert np.all(tokens[starts] == 1) and np.all(tokens[starts + lengths - 1] == 2)
    assert np.all((lengths > 1) & (lengths <= buckets[-1].length))
    forms = sorted(set(missing["formula"]))
    owners = np.searchsorted(forms, missing["formula"].to_numpy())
    form = torch.from_numpy(formula_counts(forms)).to(device)
    result = np.empty(len(missing))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        memory, mask = model.encode_formula(form)
        assigned = np.searchsorted([b.length for b in buckets], lengths)
        for b, bucket in enumerate(buckets):
            ix = np.flatnonzero(assigned == b)
            for i in range(0, len(ix), bucket.rows):
                part = ix[i : i + bucket.rows]
                tok = torch.from_numpy(gather(tokens, starts, lengths, part, bucket.length)).to(device).long()
                owner = torch.from_numpy(owners[part]).to(device)
                ll = -model.read(tok, owner, form, memory, mask)[:, 0]
                result[part] = ll.float().cpu().numpy()
    assert np.isfinite(result).all()
    write_table(
        missing.select("drawing_id", "formula").with_columns(q_prior=pl.Series(result)),
        OUT / "q0_results.parquet",
    )
    check = np.abs(result[needed:] - missing["prior"].to_numpy()[needed:]) if control is not None else []
    return {
        "n": needed,
        "controls": len(check),
        "max_control_abs": max(check) if len(check) else None,
        "formulas": len(forms),
        "state": "read",
    }


def read_q():
    import torch
    from casmi.aligned.score import BUCKETS, _cuda
    from casmi.aligned.writer import EVIDENCE

    from casmi.cuda_graph import compiled

    # Use the A' owner's KV-factored teacher read on the actual released writer's weights and tokenizer.
    # Its separate encode_rows requires six CE slots, so use the release's scalar-CE encode below.
    os.environ["CASMI_APRIME_SRC"] = str(RELEASE / "src")
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(DATA / "cache/torchinductor_q_aprime"))
    import challenge_cross_q_score as cross

    rows = pl.read_parquet(OUT / "q_plan.parquet")
    if rows.is_empty():
        write_table(
            rows.select(*QKEY, "control", "q_cond", pl.lit(None, dtype=pl.Float64).alias("new_q")),
            OUT / "q_results.parquet",
        )
        return {"requests": 0}
    with np.load(OUT / "q_evidence.npz") as src:
        z = {k: src[k] for k in src.files}
    tokens = np.concatenate([np.load(bank / "sp_tok.npy", mmap_mode="r") for bank in BANKS])
    starts, lens = (
        rows["token_start"].fill_null(0).to_numpy(),
        rows["n_tokens"].fill_null(0).to_numpy().astype(np.int64),
    )
    requests = np.flatnonzero(((rows["control"] | rows["q_cond"].is_null()).to_numpy()) & (lens > 0))
    if not len(requests) and PLACEBO != ORIGINAL_LEDGER:
        write_table(
            rows.select(*QKEY, "control", "q_cond", pl.lit(None, dtype=pl.Float64).alias("new_q")),
            OUT / "q_results.parquet",
        )
        return {"requests": 0, "archive_or_missing_spelling": len(rows)}
    assert np.all(tokens[starts[requests]] == 1) and np.all(
        tokens[starts[requests] + lens[requests] - 1] == 2
    )
    assert np.all(lens[requests] <= BUCKETS[-1].length)
    model, ck, dev = _cuda(RELEASE / "run")
    digest = json.loads((CROSS / "prepare.json").read_text())["release_c2"]
    assert cross.digest(RELEASE / "run/best.pt") == digest
    assert ck["step"] == 3000
    del ck
    bidx = np.searchsorted([b.length for b in BUCKETS], lens)
    bag = rows["bag"].to_numpy()
    groups = np.unique(bag[requests])
    config = model.config
    forward = compiled(cross.cached_decoder(model), variants=6)
    size = cross.SUBGROUP
    heavy = torch.zeros((size, len(model.heavy_columns)), device=dev)
    kv = torch.zeros(
        (config.dec_layers, 2, size, config.heads, config.memory, config.d // config.heads),
        device=dev,
        dtype=torch.bfloat16,
    )
    mask = torch.zeros((size, config.memory), device=dev, dtype=torch.bool)
    vals = np.full(len(rows), np.nan, dtype=np.float32)
    shapes = {}
    batches = [0] * len(BUCKETS)
    start = time.monotonic()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for i in range(0, len(groups), size):
            ids = groups[i : i + size]
            f = torch.as_tensor(z["formula"][ids], device=dev)
            mem, m = model.encode(f, **{k: torch.as_tensor(z[k][ids], device=dev) for k in EVIDENCE})
            heavy[: len(ids)].copy_(model.heavy(f))
            mask[: len(ids)].copy_(m)
            for depth, block in enumerate(model.decoder):
                key, value = block.project_cached_memory(mem)
                kv[depth, 0, : len(ids)].copy_(key)
                kv[depth, 1, : len(ids)].copy_(value)
            bounds = np.searchsorted(bag[requests], [ids[0], ids[-1] + 1])
            local = requests[bounds[0] : bounds[1]]
            for b, shape in enumerate(BUCKETS):
                ix = local[bidx[local] == b]
                for j in range(0, len(ix), shape.rows):
                    part = ix[j : j + shape.rows]
                    if b not in shapes:
                        shapes[b] = (
                            torch.zeros((shape.rows, shape.length), dtype=torch.uint8, device=dev),
                            torch.zeros(shape.rows, dtype=torch.int64, device=dev),
                        )
                    t, o = shapes[b]
                    t[: len(part)].copy_(
                        torch.from_numpy(cross.gather(tokens, starts, lens, part, shape.length))
                    )
                    o[: len(part)].copy_(torch.from_numpy(np.searchsorted(ids, bag[part])))
                    result = forward(t, o, heavy, kv, mask)
                    vals[part] = result[: len(part)].float().cpu().numpy()
                    batches[b] += 1
    read = rows.with_columns(new_q=pl.Series(vals, nan_to_null=True))
    assert np.isfinite(vals[requests]).all()
    controls = read.filter(pl.col("control"))
    err = (controls["q_cond"] - controls["new_q"]).abs().to_numpy()
    write_table(read.select(*QKEY, "control", "q_cond", "new_q"), OUT / "q_results.parquet")
    return dict(
        requests=len(requests),
        groups=len(groups),
        batches=batches,
        warm_and_read_s=time.monotonic() - start,
        formula_only=formula_prior(model, dev, tokens, cross.gather, BUCKETS)
        if PLACEBO == ORIGINAL_LEDGER
        else None,
        controls=len(err),
        control_abs_median=np.median(err) if len(err) else None,
        control_abs_p95=np.quantile(err, 0.95) if len(err) else None,
        control_abs_max=max(err) if len(err) else None,
        release_sha256=digest,
        maximum_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


def write_table(frame, path):
    temp = path.with_suffix(".partial")
    frame.write_parquet(temp)
    temp.replace(path)


def precision_sensitivity(each):
    # Empirical paired score perturbations, holding the native trace fixed. These are observed reproduction
    # scales on held controls, not global error bounds or confidence limits.
    f = json.loads((OUT / "gpu.json").read_text())["result"]
    q = json.loads((OUT / "q.json").read_text())["result"]
    fmax = f["control_abs_max"]
    qmax = q["control_abs_max"]
    if fmax is None or qmax is None:
        return
    x = each.filter((pl.col("k") > 0) & (pl.col("native") > 0))
    ferr = 2 * fmax * pl.col("n_views")
    tol = (
        pl.when(pl.col("reader").is_in(["F", "F_one_view"]))
        .then(ferr)
        .when(pl.col("reader") == "q")
        .then(2 * qmax)
        .otherwise(ferr + 0.2 * qmax)
    )
    x = x.with_columns(tol=tol)
    close = (pl.col("baseline").abs() <= pl.col("tol")) | (pl.col("residual").abs() <= pl.col("tol"))
    out = x.group_by("pool", "tier", "reader").agg(
        pl.len().alias("eligible_positive"),
        close.sum().alias("near_boundary"),
        pl.col("allocated_judge_loss").sum().alias("all_positive_judge"),
        pl.col("allocated_judge_loss").filter(close).sum().alias("near_boundary_judge"),
        pl.col("allocated_loss").filter(close).sum().alias("near_boundary_raw"),
    )
    out.sort("reader", "pool", "tier").write_csv(OUT / "precision_sensitivity.tsv", separator="\t")


def summary(ledger, means, categories):
    def table(frame, cols, labels):
        rows = ["| " + " | ".join(labels) + " |", "|" + "|".join("---" for _ in labels) + "|"]
        for row in frame.select(cols).iter_rows():
            rows.append("| " + " | ".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in row) + " |")
        return "\n".join(rows)

    body = [
        "# Frozen-reader margins on matched unrelated spectra",
        "",
        "The population is the 5,019 newly ahead rivals on 793 queries that lost issued RR when insertion changed. Scores always compare the actual competing drawing to the displaced true drawing. Placement selected these cases, including any with a nonpositive F or conditional q margin. A debit is divided equally among a query’s newly ahead rivals. Historical judge RR for the full population is .168213. Enveda-180 contributes raw RR and zero historical judge RR.",
        "",
    ]
    main = means.filter(
        (pl.col("tier") == "all")
        & (pl.col("support") == "any")
        & (
            ((pl.col("pool") != "e180") & (pl.col("weighting") == "allocated_judge_loss"))
            | ((pl.col("pool") == "e180") & (pl.col("weighting") == "allocated_loss"))
        )
    ).sort("pool", "reader")
    body.extend(
        [
            "The native, placebo and residual columns use the identical paired set for each row. Primary F and mixed reads exclude endpoints whose fragment records required recovery in either study. The all_including_recovered tier retains their full score sensitivity. Independent q uses every supported spelling. F, q and the mixed score need one or more complete non-copy control bags from another molecule with the same chemical formula. F one-view allows different donor identities across the native acquisition slots and requires a control at every slot. Each source row uses allocated judge RR weights except Enveda-180, whose weight is allocated raw RR.",
            "",
            table(
                main,
                [
                    "pool",
                    "reader",
                    "n",
                    "queries",
                    "weight",
                    "native",
                    "baseline",
                    "residual",
                    "baseline_larger",
                ],
                [
                    "Source",
                    "Reader",
                    "Pairs",
                    "Queries",
                    "Weight",
                    "Native",
                    "Placebo",
                    "Native − placebo",
                    "Share with larger absolute placebo",
                ],
            ),
            "",
        ]
    )
    primary = (
        categories.filter(
            (pl.col("tier") == "all") & (pl.col("pool") == "all") & (pl.col("reader") != "F_one_view")
        )
        .group_by("reader", "category")
        .agg(pl.col("n", "judge_RR", "raw_RR").sum())
        .sort("reader", "category")
    )
    body.extend(
        [
            "For positive native margins, the categories give the signs of the two additive components. Both components can favor the displacing write. Nonpositive native margins include cases that still crossed under the final placement rule. A zero baseline or residual falls on its nonpositive side.",
            "",
            table(
                primary,
                ["reader", "category", "n", "judge_RR", "raw_RR"],
                ["Reader", "Component signs", "Edges", "Judge RR", "Raw RR"],
            ),
            "",
        ]
    )
    sensitivity = means.filter(
        (pl.col("pool") == "all")
        & (pl.col("reader") == "mixed")
        & (pl.col("weighting") == "allocated_judge_loss")
    ).sort("tier", "support")
    body.extend(
        [
            "Joint mixed scores use F + 0.1 q. The fallback tier changes adduct and can change mode. The numeric-protocol subset requires matching instrument, library, domain, annotated energy sequence and units as well as exact adduct and precursor. Equal-donor gives each physical donor molecule equal weight even when it supplies multiple independent acquisitions. Counts and credit overlap between tier comparisons.",
            "",
            table(
                sensitivity,
                ["tier", "support", "n", "weight", "native", "baseline", "residual"],
                ["Tier", "Support", "Pairs", "Judge RR", "Native", "Placebo", "Residual"],
            ),
            "",
            "The placebo mean includes recurring chemical preferences and any compatibility with the donor measurement distribution. Native minus placebo measures what the recipient bag adds relative to these particular unrelated measurements. Neither component identifies the cause of a rank loss. Formula singletons, unserved pairings, and mismatched cases remain in the denominator, and conclusions about the supported fraction cannot be transferred to them. The eight-slot deterministic donor assignment does not define a random sample of spectra.",
            "",
            "The complete per-edge signs, relative absolute sizes, support and reasons for missing controls are in edge_decomposition.parquet. Physical joint and marginal readings are in donor_margins.parquet and one_view_margins.parquet. categories.tsv preserves source, tier and full-eight/partial support. means.tsv includes central and raw RR alongside judge weighting. precision_sensitivity.tsv counts positive native cases near a component sign boundary when each placebo endpoint moves by the largest absolute observed reader-control discrepancy (per view for F). These scales describe the frozen controls and are not an error bound for every donor. native_policy_signs.tsv records both reader signs and the actual placement score sign on every observed crossing.",
            "",
        ]
    )
    (OUT / "RESULT.md").write_text("\n".join(body))


def report():
    if PLACEBO != ORIGINAL_LEDGER:
        raise ValueError(
            "report uses the historical insertion-loss estimand; use the caller's own ledger evaluation"
        )
    edges = pl.read_parquet(PLACEBO / "edges.parquet")
    bags = pl.read_parquet(PLACEBO / "bags.parquet")
    legs = (
        bags.select("edge_id", "slot", "tier", "spectra")
        .join(endpoints(edges), on="edge_id")
        .with_row_index("leg")
    )
    f = (
        pl.read_parquet(PLACEBO / "f_requests.parquet")
        .join(pl.read_parquet(OUT / "f_results.parquet"), on=FKEY, how="left", validate="1:1")
        .with_columns(F=pl.coalesce("f0_ll", "new_f"))
        .select(*FKEY, "F")
    )
    q = (
        pl.read_parquet(OUT / "q_results.parquet")
        .filter(~pl.col("control"))
        .with_columns(q=pl.coalesce("q_cond", "new_q"))
        .select(*QKEY, "q")
    )
    assert f["F"].null_count() == 0
    ff = (
        legs.select("leg", "sid", "spectra")
        .explode("spectra")
        .rename({"spectra": "spectrum_row"})
        .join(f, on=FKEY, how="left", validate="m:1")
        .group_by("leg")
        .agg(pl.when(pl.col("F").is_not_null().all()).then(pl.col("F").sum()).alias("F"))
    )
    legs = legs.join(ff, on="leg", validate="1:1").join(q, on=QKEY, how="left", validate="m:1")
    terms = (
        legs.group_by("edge_id", "tier", "slot")
        .agg(
            [
                pl.col(r)
                .filter(pl.col("side") == "rival")
                .first()
                .sub(pl.col(r).filter(pl.col("side") == "truth").first())
                .alias(r)
                for r in ("F", "q")
            ]
        )
        .with_columns(mixed=pl.col("F") + 0.1 * pl.col("q"))
    )
    write_table(terms.sort(["edge_id", "slot"]), OUT / "donor_margins.parquet")
    separate = (
        pl.read_parquet(PLACEBO / "view_controls.parquet")
        .join(endpoints(edges), on="edge_id")
        .join(f, on=FKEY, how="left", validate="m:1")
        .group_by("edge_id", "native_view", "slot", "tier")
        .agg(
            pl.col("F")
            .filter(pl.col("side") == "rival")
            .first()
            .sub(pl.col("F").filter(pl.col("side") == "truth").first())
            .alias("F")
        )
    )
    assert separate["F"].null_count() == 0
    write_table(separate.sort(["edge_id", "native_view", "slot"]), OUT / "one_view_margins.parquet")
    recovery = pl.read_parquet(OUT / "f/recovery_flags.parquet")
    tags = edges.select(
        "edge_id",
        *[
            pl.any_horizontal(
                *[
                    pl.col(k + "_scored_sid").is_in(
                        recovery.filter(pl.col("origin") == origin)["sid"].implode()
                    )
                    for k in ("rival", "truth")
                ]
            ).alias(name)
            for name, origin in (
                ("peer_recovered", "listed study recovery"),
                ("own_recovered", "eight newly registered"),
            )
        ],
    )
    problematic = tags.filter(pl.col("peer_recovered") | pl.col("own_recovered")).select("edge_id")
    base = edges.select(
        "edge_id",
        "qid",
        "pool",
        "rival_source",
        "formula_relation",
        "native_F",
        "native_q",
        "native_evidence",
        "allocated_judge_loss",
        "allocated_loss",
        "allocated_central",
        "all_bags",
        "band",
        pl.col("spectra").list.len().alias("n_views"),
    ).with_columns(native_mixed=pl.col("native_F") + 0.1 * pl.col("native_q"))
    base = base.join(tags, on="edge_id", validate="1:1")
    tables = []
    donor_map = bags.select(
        "edge_id",
        "slot",
        "donor_key",
        matched_protocol=(
            (pl.col("tier") == "exact")
            & ~pl.col("changed_instrument")
            & ~pl.col("changed_domain")
            & ~pl.col("changed_lib")
            & pl.col("equal_annotated_ce")
            & pl.col("all_numeric_ce")
        ),
    )
    tagged = terms.join(donor_map, on=["edge_id", "slot"], validate="1:1")
    studies = {
        "all": terms,
        "all_including_recovered": terms,
        "exact": terms.filter(pl.col("tier") == "exact"),
        "fallback": terms.filter(pl.col("tier") == "fallback"),
        "exact_and_numeric_protocol": tagged.filter(pl.col("matched_protocol")),
        "equal_donor_identity": tagged.group_by("edge_id", "donor_key").agg(pl.col("F", "q", "mixed").mean()),
    }
    for tier, g in studies.items():
        for r in ("F", "q", "mixed"):
            if tier == "all_including_recovered" and r == "q":
                continue
            safe = (
                g.join(problematic, on="edge_id", how="anti")
                if r != "q" and tier != "all_including_recovered"
                else g
            )
            donor = safe.group_by("edge_id").agg(
                pl.col(r).mean().alias("baseline"), pl.col(r).count().alias("k"), pl.len().alias("assigned")
            )
            tables.append(
                base.join(donor, on="edge_id", how="left").with_columns(
                    reader=pl.lit(r), tier=pl.lit(tier), native=pl.col("native_" + r)
                )
            )
        if tier not in ("all", "exact", "fallback", "all_including_recovered"):
            continue
        g = (
            separate
            if tier in ("all", "all_including_recovered")
            else separate.filter(pl.col("tier") == tier)
        )
        if tier != "all_including_recovered":
            g = g.join(problematic, on="edge_id", how="anti")
        per_view = g.group_by("edge_id", "native_view").agg(
            pl.col("F").mean().alias("b"), pl.len().alias("nk")
        )
        donor = per_view.group_by("edge_id").agg(
            pl.col("b").sum().alias("baseline"),
            pl.col("nk").min().alias("k"),
            n_measured=pl.len(),
            assigned=pl.col("nk").min(),
        )
        tables.append(
            base.join(donor, on="edge_id", how="left")
            .with_columns(
                pl.when(pl.col("n_views") == pl.col("n_measured")).then(pl.col("baseline")).alias("baseline"),
                pl.when(pl.col("n_views") == pl.col("n_measured")).then(pl.col("k")).otherwise(0).alias("k"),
                reader=pl.lit("F_one_view"),
                tier=pl.lit(tier),
                native=pl.col("native_F"),
            )
            .drop("n_measured")
        )
    each = (
        pl.concat(tables, how="diagonal_relaxed")
        .with_columns(pl.col("k").fill_null(0), residual=pl.col("native") - pl.col("baseline"))
        .with_columns(
            pl.when(pl.col("baseline").is_null())
            .then(pl.lit("no placebo estimate"))
            .when(pl.col("native") <= 0)
            .then(pl.lit("native nonpositive"))
            .when(pl.col("baseline") <= 0)
            .then(pl.lit("residual only"))
            .when(pl.col("residual") <= 0)
            .then(pl.lit("baseline only"))
            .otherwise(pl.lit("both positive"))
            .alias("category"),
            relative=pl.when(pl.col("baseline").abs() + pl.col("residual").abs() > 0).then(
                pl.col("baseline").abs() / (pl.col("baseline").abs() + pl.col("residual").abs())
            ),
            # The raw F and q have different units. Compare components within reader.
            baseline_positive=(pl.col("baseline") > 0),
            residual_positive=(pl.col("residual") > 0),
            baseline_larger=pl.col("baseline").abs() >= pl.col("residual").abs(),
            support=pl.when(pl.col("k") == 0)
            .then(pl.lit("none"))
            .when(pl.col("k") == 8)
            .then(pl.lit("8"))
            .otherwise(pl.lit("1-7")),
            unsupported_reason=pl.when(pl.col("rival_source") != "written")
            .then(pl.lit("listed rival"))
            .when(pl.col("formula_relation") != "same")
            .then(pl.lit("formula mismatch or unknown"))
            .when(
                (pl.col("reader") != "q")
                & (pl.col("tier") != "all_including_recovered")
                & pl.col("peer_recovered")
            )
            .then(pl.lit("peer recovered fragments"))
            .when(
                (pl.col("reader") != "q")
                & (pl.col("tier") != "all_including_recovered")
                & pl.col("own_recovered")
            )
            .then(pl.lit("own recovered fragments"))
            .when(pl.col("k") > 0)
            .then(pl.lit("scored"))
            .otherwise(pl.lit("no complete matched control")),
        )
    )
    write_table(each.sort(["reader", "tier", "edge_id"]), OUT / "edge_decomposition.parquet")
    # Marginal exact/fallback reports overlap edges. Only groups within one reader/tier are additive.
    each = pl.concat([each, each.with_columns(pool=pl.lit("all"))])
    precision_sensitivity(each)
    totals = each.group_by("reader", "tier", "pool", "support", "category", "unsupported_reason").agg(
        n=pl.len(),
        queries=pl.col("qid").n_unique(),
        raw_RR=pl.col("allocated_loss").sum(),
        judge_RR=pl.col("allocated_judge_loss").sum(),
        central_RR=pl.col("allocated_central").sum(),
        baseline_larger_judge=pl.col("allocated_judge_loss").filter(pl.col("baseline_larger")).sum(),
        baseline_larger_raw=pl.col("allocated_loss").filter(pl.col("baseline_larger")).sum(),
    )
    totals.sort(["reader", "tier", "pool", "support", "category"]).write_csv(
        OUT / "categories.tsv", separator="\t"
    )
    groups = ["reader", "tier", "pool", "support"]
    entries = []
    for weight in ("allocated_judge_loss", "allocated_loss", "allocated_central"):
        for subset, x in (
            ("any", each.filter(pl.col("k") > 0)),
            ("full_eight", each.filter(pl.col("k") == 8)),
        ):
            vals = [
                (pl.col(k) * pl.col(weight)).sum().truediv(pl.col(weight).sum()).alias(k)
                for k in (
                    "native",
                    "baseline",
                    "residual",
                    "relative",
                    "baseline_positive",
                    "residual_positive",
                    "baseline_larger",
                )
            ]
            entries.append(
                x.group_by(groups[:-1])
                .agg(
                    pl.len().alias("n"),
                    pl.col("qid").n_unique().alias("queries"),
                    pl.col(weight).sum().alias("weight"),
                    *vals,
                )
                .with_columns(weighting=pl.lit(weight), support=pl.lit(subset))
            )
    pl.concat(entries).sort(["reader", "tier", "pool", "support", "weighting"]).write_csv(
        OUT / "means.tsv", separator="\t"
    )
    signs = base.group_by(
        "pool",
        (pl.col("native_F") > 0).alias("F_positive"),
        (pl.col("native_q") > 0).alias("q_positive"),
        (pl.col("native_mixed") > 0).alias("mixed_positive"),
        (pl.col("native_evidence") > 0).alias("placement_positive"),
    ).agg(
        pl.len().alias("n"),
        pl.col("qid").n_unique().alias("queries"),
        raw_RR=pl.col("allocated_loss").sum(),
        judge_RR=pl.col("allocated_judge_loss").sum(),
    )
    signs.write_csv(OUT / "native_policy_signs.tsv", separator="\t")
    summary(base, pl.concat(entries), totals)
    return dict(
        newly_ahead=len(edges),
        donor_bags=len(terms),
        missing_F=terms["F"].null_count(),
        missing_q=terms["q"].null_count(),
        historical_gross=base["allocated_judge_loss"].sum(),
        independent_view_controls=len(separate),
    )


def reader_source(phase):
    if phase == "gpu" and os.environ.get("CASMI_F0_CHECKOUT") == "1":
        return WORK / "src"
    if phase in ("gpu", "prepare-f"):
        return SNAP
    if phase in ("q", "prepare-q"):
        return RELEASE / "src"
    return MAIN / "src"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare-f", "prepare-q", "gpu", "q", "report"))
    parser.add_argument("--profile", action="store_true", help="collect per-bucket f0 timing for gpu")
    args = parser.parse_args()
    phase = args.phase
    if phase in ("q", "gpu"):
        # The current host's NVML/kernel pair rejects the expandable-segments allocator.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    sys.path.insert(0, str(reader_source(phase)))
    from casmi.usage import Scope

    OUT.mkdir(parents=True, exist_ok=True)
    with Scope(whole=True, interval=0.1) as scope:
        fn = {"prepare-f": prepare_f, "prepare-q": prepare_q, "gpu": lambda: read_f(profile=args.profile), "q": read_q}
        receipt = report() if phase == "report" else fn[phase]()
    dest = OUT / f"{phase}.json"
    tmp = dest.with_suffix(".partial")
    tmp.write_text(
        json.dumps(
            dict(phase=phase, result=receipt, scope=scope.report()), indent=2, default=lambda x: x.item()
        )
        + "\n"
    )
    tmp.replace(dest)


if __name__ == "__main__":
    main()
