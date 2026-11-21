"""F's score of a candidate table (`casmi.aligned.score`'s layout: rows (qid, ik14), one parquet per score with
columns qid, ik14, score, null where unscored), from a checkpoint of `casmi.one.ftrain`.

    python -m casmi.one.fread prepare --cands data/aligned/cands_holdout --queries Q.parquet --out OUT [--drop QID ...]
    python -m casmi.one.fread read --run runs/one/forward/f0 --out OUT --shard I --shards N
    python -m casmi.one.fread finish --run runs/one/forward/f0 --out OUT [--label TEXT]
    python -m casmi.one.fread fill --out OUT --part PART   (PART: a read prepared with --only OUT's unscored)

Structures. Each candidate is read through its canonical spelling in the candidate store (the drawing the writer
read: `casmi.chem.canonical_drawing` for a hold-out's lists), never another source's SMILES. A candidate the store
could not spell (a token outside the writer's vocabulary, e.g. a radical or charged carbon, or a spelling past its
length: 172 of cands_holdout's 3.87M) is drawn here the same way from the database's drawing (`respell`): F needs
a graph, not a vocabulary. `prepare` resolves the
spellings to rows of the shared drawn-graph store (`casmi.structure.graph.graph_cache`: RDKit once per distinct
spelling, appended there), and the read workers make each record from those graph arrays (`casmi.molstore.
record_from_graph`, no RDKit), formulas in mass order as `casmi.e2s.kpack.pack_store` lays them out, so a record
is the one a `PackedStore` of the same structure gives (tests/test_one_fread.py). Records are not stored: at
~23 kB each a store of a list's millions would cost far more disk than the ~0.2 ms a structure the workers spend
making them (0.47 ms a structure in all, as wire batches: the read is GPU-bound at 4 workers, job 21377).

Spectra. `--queries` gives each query's spectra (qid, spec_id: the corpus spectrum store's ids). `prepare` packs
exactly those (`PackedSpectra.build` with fwd-v2's peak settings, as kgroups packs its members').

A row's score is the sum of its structure's log-likelihoods over its query's spectra. A row is unscored (null; a
read counts it level with the truth) when it has no structure source, its graph is outside the trunk's support or its
record is unusable. Queries in `--drop` leave the output (and `finish`'s record says so).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi.one import fdata

ROOT = Path(__file__).resolve().parents[3]
SPECIALS = ("<bos>", "<eos>", "<pad>")


def spellings(cands: Path) -> pl.DataFrame:
    """Per candidate of a candidate store (`casmi.aligned.score.Candidates`' files): ik14 and its canonical
    spelling as SMILES (null: none)."""
    tokens = json.loads((cands / "vocab.json").read_text())["tokens"]
    skip = np.array([t in SPECIALS for t in tokens])
    sp_tok, sp_off, c_sp = np.load(cands / "sp_tok.npy"), np.load(cands / "sp_off.npy"), np.load(cands / "c_sp.npy")
    c = pl.read_parquet(cands / "cands.parquet", columns=["ik14", "canonical"])
    can = c["canonical"].to_numpy()
    out = []
    for i in range(c.height):
        if not can[i] or c_sp[i + 1] == c_sp[i]:
            out.append(None)
            continue
        ids = sp_tok[sp_off[c_sp[i]]:sp_off[c_sp[i] + 1]]
        out.append("".join(tokens[t] for t in ids[~skip[ids]]))
    return c.select("ik14").with_columns(smiles=pl.Series(out, dtype=pl.String))


def drawing_smiles(smiles: list[str]) -> list[str | None]:
    """Each structure's canonical SMILES, stereo removed, of its `casmi.chem.canonical_drawing`: the string
    `casmi.aligned.pack._spell` makes a canonical spelling of, here without the writer's vocabulary or length
    limit (None: RDKit refuses the SMILES)."""
    from rdkit import Chem

    from casmi.chem import canonical_drawing

    out = []
    for x in smiles:
        mol = Chem.MolFromSmiles(x) if x else None
        if mol is not None:
            mol = canonical_drawing(mol)
            Chem.RemoveStereochemistry(mol)
        out.append(Chem.MolToSmiles(mol) if mol is not None else None)
    return out


def respell(sp: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    """`spellings` with the candidates the store left unspelled (a token outside the writer's vocabulary or a
    spelling past its length) drawn here (`drawing_smiles`) from the database's drawing at the table's `row`;
    `respelled` marks them. A candidate the database lacks (`row` -1: a truth outside the store) has no source here
    and stays null."""
    from casmi.e2s.isomers import IsomerStore

    miss = sp.filter(pl.col("smiles").is_null()).select("ik14").join(
        table.filter(pl.col("row") >= 0).unique("ik14", keep="first", maintain_order=True).select("ik14", "row"), on="ik14")
    if miss.height:
        db = IsomerStore.open(unmasked=True).smiles(miss["row"].to_numpy())
        miss = miss.with_columns(drawn=pl.Series(drawing_smiles(db), dtype=pl.String))
    else:
        miss = miss.with_columns(drawn=pl.lit(None, pl.String))
    return (sp.join(miss.select("ik14", "drawn"), on="ik14", how="left", maintain_order="left")
            .with_columns(respelled=pl.col("smiles").is_null() & pl.col("drawn").is_not_null(),
                          smiles=pl.coalesce("smiles", "drawn")).drop("drawn"))


def graph_supported(cols: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
    """Per drawn-graph store row: a graph the trunk reads in some bucket (atoms 1..the largest bucket's, at most
    `fdata.MAX_HS` hydrogens and charge within +-1 on every atom; the checks `fdata.record` and `ftrain.supported`
    make on a packed record). Reads only these rows' atoms."""
    from casmi.structure.graph import CHARGE, HS, OK

    off = np.asarray(cols["atom_off"])
    n = off[rows + 1] - off[rows]
    ok = (np.asarray(cols["status"])[rows] == OK) & (n > 0) & (n <= fdata.SHAPES[-1].atoms)
    return ok & _atoms_supported(np.asarray(cols["atom"]), off, rows, HS, CHARGE, fdata.MAX_HS)


@njit(cache=True)
def _atoms_supported(atom, off, rows, hs, charge, max_hs):
    ok = np.ones(len(rows), np.bool_)
    for i in range(len(rows)):
        for j in range(off[rows[i]], off[rows[i] + 1]):
            if atom[j, hs] > max_hs or abs(np.int64(atom[j, charge])) > 1:
                ok[i] = False
                break
    return ok


class GraphRecords:
    """`fdata.record`'s store interface over a drawn-graph store's rows: each row's `casmi.molstore.MolRecord`
    from its graph (`record_from_graph`), formulas sorted by mass (stable) as a `PackedStore` holds them. The last
    row asked for is kept, since `fdata.record` reads one row several times."""

    def __init__(self, cols: dict[str, np.ndarray]):
        self.cols = cols
        self._i, self._r = -1, None
        self.status = _Status(self)  # `fdata.record` indexes `store.status[i]`

    def _rec(self, i: int):
        if i != self._i:
            from casmi.molstore import record_from_graph
            from casmi.structure.graph import HS, clipped

            c = self.cols
            a = np.asarray(c["atom"][c["atom_off"][i]:c["atom_off"][i + 1]])
            b = slice(int(c["bond_off"][i]), int(c["bond_off"][i + 1]))
            r = record_from_graph(clipped(a), np.asarray(c["bond"][b]), np.asarray(c["bond_feat"][b]), a[:, HS])
            order = np.argsort(r.formula_mass, kind="mergesort")
            rank = np.empty(len(order), np.int64)
            rank[order] = np.arange(len(order))
            r.formulas, r.formula_mass = r.formulas[order], r.formula_mass[order]
            r.frag_formula = rank[r.frag_formula].astype(np.int32)
            self._i, self._r = i, r
        return self._r

    def atoms(self, i: int) -> np.ndarray:
        return self._rec(i).atom_feat

    def bond_arrays(self, i: int):
        r = self._rec(i)
        return r.bonds, r.bond_feat

    def fragments(self, i: int):
        r = self._rec(i)
        return r.frag_lo, r.frag_hi, r.frag_cuts, r.frag_cut_bonds, r.frag_formula

    def formula_table(self, i: int):
        r = self._rec(i)
        return r.formulas, r.formula_mass


class _Status:
    """`fdata.record` reads `store.status[i]`."""

    def __init__(self, recs: GraphRecords):
        self.recs = recs

    def __getitem__(self, i: int) -> int:
        return int(self.recs._rec(int(i)).status)


class RegisteredRecords:
    """Committed molstore records addressed by original graph SID, in F's stable mass order."""

    def __init__(self, store, rows):
        self.store, self.rows = store, rows
        self.status = {sid: int(store.status[row]) for sid, row in rows.items()}
        self.cached = None

    def atoms(self, sid):
        return self.store.atoms(self.rows[sid])

    def bond_arrays(self, sid):
        return self.store.bond_arrays(self.rows[sid])

    def _ordered(self, sid):
        if sid != self.cached:
            formulas, masses = self.store.formula_table(self.rows[sid])
            order = np.argsort(masses, kind="stable")
            self.rank = np.empty(len(order), np.int32)
            self.rank[order] = np.arange(len(order), dtype=np.int32)
            self.formulas, self.masses = formulas[order], masses[order]
            self.cached = sid

    def fragments(self, sid):
        self._ordered(sid)
        lo, hi, cuts, bonds, formula = self.store.fragments(self.rows[sid])
        return lo, hi, cuts, bonds, self.rank[formula]

    def formula_table(self, sid):
        self._ordered(sid)
        return self.formulas, self.masses


# --------------------------------------------------------------------------------------------------- prepare


def prepare(cands: Path, queries: Path, out: Path, drop: list[int], workers: int, only: Path | None = None) -> None:
    """The read's inputs at `out` (module docstring). `only`: a parquet of ik14, the table's rows restricted to those
    candidates (a read that fills another's unscored rows, `fill`)."""
    from casmi import usage
    from casmi.e2s.kgroups import FWD_V2
    from casmi.e2s.kpack import PackedSpectra
    from casmi.forward.score import load_model
    from casmi.spectra import SpectrumStore
    from casmi.structure.graph import graph_cache

    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        from casmi.one.ftrain import HOLDOUT_V3

        build = json.loads((cands / "build.json").read_text())
        if build["lists"] in ("holdout", "proposals"):  # a hold-out read (its bucket or its proposals) binds the hold-out F's recipe names
            assert build["lists_sha256"] == HOLDOUT_V3, f"{cands} was built from lists {build['lists_sha256']}, not the bound hold-out"
        table = pl.read_parquet(cands / "table.parquet", columns=["qid", "ik14", "is_true", "row"])
        q = pl.read_parquet(queries).select(pl.col("qid").cast(pl.UInt32), "spec_id")
        assert set(table["qid"].unique().to_list()) == set(q["qid"].to_list()), "the queries are not the table's"
        assert set(drop) <= set(q["qid"].to_list()), "a dropped query the table lacks"
        sp = respell(spellings(cands), table)
        unspelled = int(sp["respelled"].sum()) + int(sp["smiles"].null_count())
        if only is not None:
            keep = pl.read_parquet(only, columns=["ik14"])["ik14"].implode()
            sp, table = sp.filter(pl.col("ik14").is_in(keep)), table.filter(pl.col("ik14").is_in(keep))
        g = graph_cache()
        have = sp.filter(pl.col("smiles").is_not_null())
        grow = g.rows(have["smiles"], workers=min(workers, 8))
        sp = sp.join(have.select("ik14", graph=pl.Series(grow, dtype=pl.Int64)), on="ik14", how="left", maintain_order="left")
        cols = g.columns()
        ok = np.zeros(sp.height, bool)
        at = sp["graph"].is_not_null().to_numpy()
        ok[at] = graph_supported(cols, sp["graph"].drop_nulls().to_numpy())
        sp = sp.with_columns(supported=pl.Series(ok))
        t = (table.drop("row").with_row_index("t").filter(~pl.col("qid").is_in(pl.Series(drop, dtype=pl.UInt32).implode()))
             .join(sp, on="ik14", how="left", maintain_order="left").join(q, on="qid", how="left", maintain_order="left"))
        assert t["spec_id"].null_count() == 0
        read = t.filter("supported")
        inst = read.select("graph", "spec_id").explode("spec_id").unique().sort("graph", "spec_id")
        ids = np.unique(np.concatenate([np.asarray(x, np.int64) for x in q["spec_id"].to_list()]))
        _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
        packed = PackedSpectra.build(SpectrumStore(), ids, max_peaks=fwd_cfg.max_peaks, power=fwd_cfg.intensity_power)
        packed.save(out / "spectra")
        assert packed.kept[ids].all(), "a query spectrum the packing refused"
        np.savez(out / "instances.npz", row=inst["graph"].to_numpy(), spec=inst["spec_id"].to_numpy())
        t.select("t", "qid", "ik14", "is_true", "graph", "supported", "spec_id").write_parquet(out / "rows.parquet")
        report = {"cands": str(cands), "cands_lists_sha256": build["lists_sha256"],
                  "queries": q.height, "dropped": drop, "rows": t.height, "structures": sp.height,
                  "only": str(only) if only else None, "store_unspelled": unspelled,
                  "respelled": int(sp["respelled"].sum()), "unspelled": int(sp["smiles"].null_count()),
                  "unsupported": int((~ok).sum() - sp["smiles"].null_count()),
                  "rows_unscored_before_read": int((~t["supported"].fill_null(False)).sum()),
                  "read_structures": int(inst["graph"].n_unique()), "instances": inst.height,
                  "spectra": len(ids), "graph_store_rows": len(g), "seconds": time.monotonic() - start,
                  "main": usage.process()}
    report["scope"] = scope.report()
    (out / "prepare.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


# ------------------------------------------------------------------------------------------------------ read


def chunks(rows: np.ndarray, atom_off: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Instances (sorted by row) as (bucket, instance indices) chunks of at most a bucket's rows structures."""
    urow, start = np.unique(rows, return_index=True)
    ends = np.r_[start[1:], len(rows)]
    n = atom_off[urow + 1] - atom_off[urow]
    bk = np.searchsorted(np.array([s.atoms for s in fdata.SHAPES]), n, side="left")
    out = []
    for k, sh in enumerate(fdata.SHAPES):
        sel = np.flatnonzero(bk == k)
        for lo in range(0, len(sel), sh.rows):
            part = sel[lo:lo + sh.rows]
            out.append((k, np.concatenate([np.arange(start[i], ends[i]) for i in part])))
    return out


class Stream(torch.utils.data.IterableDataset):
    """Collated batches of a shard's chunks, round-robin over workers (as `ftrain.ReadStream`, over graph rows):
    each the `fdata.Batch` fields, `inst` (the instance per spectrum slot, -1 none) and `bucket`; `wire`: each
    `buf`, a wire batch's flat buffer (`fdata.Wire`, the instances its `slot`), and `bucket`. A structure whose
    record is unusable is left out (its instances stay unread)."""

    molstore_rows = False
    packed: Path | None = None  # a `kpack.PackedStore` whose rows the instances name (`casmi.one.fserve`'s pack)
    view_cache = 4096
    profile_batches = False
    read_ahead_fragments = True
    # Custom streams pass their shape table to _out when emitting the wire.
    shapes = fdata.SHAPES

    def __init__(self, out: Path, jobs: list[tuple[int, np.ndarray]], wire: bool = False):
        self.out, self.jobs, self.wire = out, jobs, wire
        self.cursor = None

    def __iter__(self):
        from casmi.one.fread_runtime import SortedRecords, assigned_jobs, instance_arrays
        from casmi.structure.graph import graph_cache

        self.sections = Counter()

        def timed(key, fn, *args):
            if not self.profile_batches:
                return fn(*args)
            start = time.monotonic()
            value = fn(*args)
            self.sections[key] += time.monotonic() - start
            return value

        info = torch.utils.data.get_worker_info()
        w, workers = (0, 1) if info is None else (info.id, info.num_workers)
        rows, specs = map(np.asarray, instance_arrays(self.out / "instances.npz", "row", "spec"))
        fragment_rows = self.out / "fragment_rows.npz"
        sid = mrow = mols = None
        with np.load(self.out / "instances.npz") as archive:
            registered = archive["mol_row"] if "mol_row" in archive.files else None
        if self.packed is not None:
            from casmi.e2s.kpack import PackedStore

            mols = recs = PackedStore(self.packed)  # formulas already in mass order: `fdata.record` reads it as is
        elif self.molstore_rows or fragment_rows.is_file():
            from casmi.molstore import MolStore, mol_cache

            mols = MolStore(mol_cache())
            recs = SortedRecords(mols)
            if not self.molstore_rows:
                sid, mrow = instance_arrays(fragment_rows, "sid", "mrow")
                if len(rows):
                    needed = np.unique(rows)
                    at = np.searchsorted(sid, needed)
                    if (at >= len(sid)).any() or not np.array_equal(sid[at], needed):
                        raise ValueError("The fragment manifest is missing a requested graph")
        else:
            recs = GraphRecords(graph_cache().columns())
            if registered is not None:
                from casmi.molstore import MolStore, mol_cache

                recs = RegisteredRecords(MolStore(mol_cache()), dict(zip(
                    rows.tolist(), registered.tolist(), strict=True)))

        from casmi.e2s.kpack import PackedSpectra

        sp = fdata.Spectra(PackedSpectra.load(self.out / "spectra"))
        features = np.asarray(sp.packed.feat) if mols is not None else None

        @lru_cache(maxsize=self.view_cache)
        def spectrum(s):
            if features is None:
                return fdata.spectrum(sp, s)
            view = slice(*sp.off[s:s + 2])
            return fdata.Spectrum(
                sp.mz[view], sp.w[view], features[view], int(sp.lib_id[s]), int(sp.domain_id[s]),
                int(sp.adduct_id[s]), sp.ce[s], float(sp.precursor_mz[s]), int(sp.charge[s]),
                float(sp.carrier_mass[s]), int(sp.carrier_h[s]),
            )

        for k, inst in assigned_jobs(self.jobs, self.cursor, w, workers):
            sh = self.shapes[k]
            urow, first = np.unique(rows[inst], return_index=True)
            last = np.r_[first[1:], len(inst)]
            records = urow if mrow is None else mrow[np.searchsorted(sid, urow)]
            if mols is not None and self.read_ahead_fragments:
                timed("read_ahead_s", mols.read_ahead, records)
            b, slots = timed("empty_buffer_s", fdata.Batch.empty, sh, self.wire), []
            for r, row, a, e in zip(urow, records, first, last, strict=True):
                rec = timed("record_s", fdata.record, recs, int(row), sh.frags)
                if rec is None:
                    continue
                while a < e:
                    stop = min(a + sh.spectra, e)
                    while not timed(
                        "match_and_pack_s", b.add, int(r), rec, [spectrum(int(s)) for s in specs[inst[a:stop]]],
                    ):
                        if b.rows:
                            yield self._out(b, slots)
                            b, slots = timed("empty_buffer_s", fdata.Batch.empty, sh, self.wire), []
                        elif stop - a > 1:
                            stop = a + (stop - a) // 2
                        else:
                            raise ValueError(f"row {r} overflows an empty {sh} for spectrum {specs[inst[a]]}")
                    slots.extend(inst[a:stop].tolist())
                    a = stop
            if b.rows:
                yield self._out(b, slots)

    @staticmethod
    def _out(b: fdata.Batch, slots: list[int], shapes=fdata.SHAPES) -> dict[str, np.ndarray]:
        k = np.array(shapes.index(b.shape))
        if b.wire:
            b.v["slot"][:len(slots)] = slots
            return {"buf": b.buf, "bucket": k}
        inst = np.full(b.shape.spectra, -1, np.int64)
        inst[:len(slots)] = slots
        return b.v | {"inst": inst, "bucket": k}


def load(run: Path, device) -> tuple[torch.nn.Module, dict]:
    """A run's last.pt with its EMA weights loaded (the weights `ftrain`'s reads use)."""
    from casmi.one.forward import ForwardConfig
    from casmi.one.ftrain import FModel, restore
    from casmi.one.trunk import TrunkConfig
    from casmi.training import EMA

    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    recipe = restore(saved)
    model = FModel(TrunkConfig(**recipe.model), ForwardConfig(**recipe.forward)).to(device)
    model.load_state_dict(saved["model"])
    ema = EMA(model.trained(), 1 - 1 / recipe.ema_steps)
    ema.load_state_dict(saved["ema"])
    with torch.no_grad():
        torch._foreach_copy_(ema.params, ema.avg)
    return model.eval(), saved


_DEFAULT_LOAD = load


def read(run: Path, out: Path, shard: int, shards: int, workers: int, wire: bool = True) -> None:
    """Shard `shard` of `shards`' instance log-likelihoods. `wire` (the default): wire batches, each one flat buffer
    copied into a bucket's static device buffer and read by a CUDA graph of `fdata.on_device` and F's forward
    (`casmi.cuda_graph.GraphedForward`, one memory pool for the buckets), so the main process pins and copies one
    tensor a batch and launches one graph. Plain batches use compiled F, launched kernel by kernel."""
    _read(run, out, shard, shards, workers, wire)


def frozen_cache_dir() -> Path:
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir

    cache = (ROOT / "data/cache/torchinductor_f0_step4737").resolve()
    # An earlier ftrain import can populate the environment with Torch's general default.
    configured = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if configured is None or Path(configured).resolve() == Path(default_cache_dir()).resolve():
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache)
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    return cache


def fp32_wire_reader(model: torch.nn.Module, device: torch.device):
    """Read the normal wire in IEEE FP32 for paired reference measurements."""
    from casmi.device import require_fp32_matmul

    def read(bucket, batch):
        require_fp32_matmul(device)
        wire = fdata.wire_of(fdata.SHAPES[bucket])
        values = wire.views(batch["buf"].to(device, non_blocking=True))
        with torch.autocast(device.type, enabled=False):
            return model(fdata.on_device(values)), values["slot"]

    return read


@torch.no_grad()
def score_batches(batches, n, device, *, graphs=None, plain=None, sample_every=32, on_first_batch=None):
    """Execute native batches and scatter likelihoods back into the original instance slots."""
    result = torch.full((n + 1,), torch.nan, device=device)
    counts = defaultdict(Counter)
    events = defaultdict(list)
    first_call, capture = {}, {}
    ready = submitted = time.monotonic()
    first_input = first_output = None
    wait = 0.0
    for batch in batches:
        arrived = time.monotonic()
        wait += arrived - submitted
        if first_input is None:
            first_input = arrived
            if on_first_batch is not None:
                on_first_batch()
        bucket = int(batch.pop("bucket"))
        stats = counts[bucket]
        stats.update({key: float(value) for key, value in batch.pop("sections", {}).items()})
        count = stats["batches"]
        timed = count >= 2 and (count == 2 or count % sample_every == 0)
        if timed:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
        start = time.monotonic()
        if graphs is None:
            output, slot = plain(bucket, batch)
        else:
            graph = graphs[bucket]
            output = graph(batch["buf"])
            slot = graph.batch.views["slot"]
        result[torch.where(slot >= 0, slot, n)] = output["ll"].float()
        if timed:
            end.record()
            events[bucket].append((begin, end))
        if count == 0 or (graphs is not None and count == 1):
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            (first_call if count == 0 else capture)[bucket] = elapsed
            stats["first_two_s"] += elapsed
            if count == 0:
                print(f"bucket {bucket}: first batch {elapsed:.3f} s", flush=True)
        stats["batches"] += 1
        if "n_instances" in batch:
            stats.update(trunks=int(batch["n_graphs"]), repeated_graphs=int(batch["repeated_graphs"]),
                         views=int(batch["n_instances"]), edges=int(batch["n_edges"]))
        submitted = time.monotonic()
        if first_output is None:
            first_output = submitted
    values = result[:-1].cpu().numpy()
    finished = time.monotonic()
    service = {k: [begin.elapsed_time(end) for begin, end in pairs] for k, pairs in events.items()}
    return {
        "values": values, "counts": counts, "service": service, "first_call": first_call, "capture": capture,
        "ready": ready, "first_input": first_input, "first_output": first_output, "submitted": submitted,
        "finished": finished, "wait": wait,
    }


@torch.no_grad()
def _read(run, out, shard, shards, workers, wire, *, package_root=None):
    from casmi import usage
    from casmi.f0_runtime import F0_SHA256, F0_STEP, load_ema
    from casmi.one.fread_runtime import batch_loader, instance_arrays, raw_functions, wire_graphs
    from casmi.structure.graph import graph_cache

    start = time.monotonic()
    checkpoint = run / "last.pt"
    frozen_path = ROOT / "runs/one/forward/f0/step4737/last.pt"
    frozen = wire and load is _DEFAULT_LOAD and checkpoint.resolve() == frozen_path.resolve()
    if frozen:
        cache = frozen_cache_dir()
        if Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).resolve() != cache:
            package_root = None
        elif package_root is None:
            package_root = cache / "aoti"
    from casmi.one.ftrain import cap_compile_pool, read_fn, to_device

    cap_compile_pool()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    with usage.Scope(whole=True) as scope:
        (rows,) = instance_arrays(out / "instances.npz", "row")
        jobs = chunks(rows, np.asarray(graph_cache().columns()["atom_off"]))[shard::shards]
        n = len(rows)
        del rows
        buckets = sorted({k for k, _ in jobs})
        mine = np.zeros(n, bool)
        for _, inst in jobs:
            mine[inst] = True
        planned = time.monotonic()
        loader = iter(batch_loader(Stream(out, jobs, wire=wire), workers, optimized=frozen, coalesce=frozen))
        del jobs
        launched = time.monotonic()
        if frozen:
            with checkpoint.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != F0_SHA256:
                    raise ValueError("frozen step-4737 checkpoint digest mismatch")
            torch.set_num_threads(2)
            model, step = load_ema(run, device).requires_grad_(True), F0_STEP
        else:
            model, saved = load(run, device)
            step = saved["step"]
            del saved
        loaded = time.monotonic()
        packaged, graphed, read_plain = {}, None, None
        if wire:
            functions, packaged = raw_functions(model, buckets, device, package_root)
            graphed = wire_graphs(functions, device)
        else:
            compiled = {k: torch.compile(read_fn, dynamic=False) for k in buckets}

            def read_plain(bucket, batch):
                inst = batch.pop("inst").to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    values = compiled[bucket](model, to_device(batch, device))
                return values, inst

        read = score_batches(loader, n, device, graphs=graphed, plain=read_plain)
        res = read["values"]
        counts = {k: read["counts"][k]["batches"] for k in buckets}
        service = {k: read["service"].get(k, []) for k in buckets}
    np.savez(out / f"ll_{shard}.npz", ll=res, mine=mine)
    report = {"run": str(run), "step": step, "shard": shard, "shards": shards, "batches": sum(counts.values()),
              "instances": int(mine.sum()), "unread": int((mine & ~np.isfinite(res)).sum()),
              "seconds": time.monotonic() - start, "after_first_batch_s": time.monotonic() - (read["first_output"] or start),
              "packaged_buckets": list(packaged), "packaged_files": packaged,
              "bucket_batches": counts, "gpu_batch_ms": service,
              "stages_s": {"plan": planned - start, "launch_loader": launched - planned,
                           "model": loaded - launched, "setup": read["ready"] - loaded, "input_wait": read["wait"],
                           "first_call": read["first_call"], "capture": read["capture"]},
              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "main": usage.process(), "scope": scope.report()}
    (out / f"read_{shard}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------------------------------------------- finish


def row_scores(t: pl.DataFrame, rows: np.ndarray, specs: np.ndarray, ll: np.ndarray) -> pl.Series:
    """Per table row (`t`: graph, supported, spec_id list), the sum of its instances' log-likelihoods (instances
    (rows, specs) sorted by (row, spec), `ll` NaN where unread); null where it has no graph, is unsupported or any
    of its instances is unread."""
    key = (rows.astype(np.int64) << 32) | specs.astype(np.int64)
    e = t.with_row_index("i").select("i", "graph", "supported", "spec_id").explode("spec_id", empty_as_null=False)
    k = (e["graph"].fill_null(-1).to_numpy().astype(np.int64) << 32) | e["spec_id"].to_numpy().astype(np.int64)
    at = np.clip(np.searchsorted(key, k), 0, max(len(key) - 1, 0))
    hit = e["supported"].fill_null(False).to_numpy() & (key[at] == k) if len(key) else np.zeros(e.height, bool)
    v = np.where(hit, ll[at] if len(key) else np.nan, np.nan)
    s = (e.select("i").with_columns(v=pl.Series(v)).group_by("i", maintain_order=True)
         .agg(score=pl.when(pl.col("v").is_nan().any()).then(None).otherwise(pl.col("v").sum())))
    return t.with_row_index("i").join(s, on="i", how="left", maintain_order="left")["score"]


def finish(run: Path, out: Path, label: str) -> None:
    """The shards' instance log-likelihoods summed per table row into scores/f_ll.parquet (qid, ik14, score), and
    scores/f.json with the run's step, the hold-out binding and the unscored counts per query."""
    d = np.load(out / "instances.npz")
    parts = sorted(out.glob("ll_*.npz"))
    shards = json.loads((out / "read_0.json").read_text())["shards"]
    assert len(parts) == shards, f"{len(parts)} of {shards} shards read"
    ll = np.full(len(d["row"]), np.nan)
    for p in parts:
        x = np.load(p)
        ll[x["mine"]] = x["ll"][x["mine"]]
    t = pl.read_parquet(out / "rows.parquet")
    t = t.with_columns(score=row_scores(t, d["row"], d["spec"], ll))
    (out / "scores").mkdir(exist_ok=True)
    t.select("qid", "ik14", "score").write_parquet(out / "scores" / "f_ll.parquet")
    reads = [json.loads((out / f"read_{i}.json").read_text()) for i in range(shards)]
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    assert {r["step"] for r in reads} == {saved["step"]}, "the shards read different checkpoints"
    prep = json.loads((out / "prepare.json").read_text())
    per_q = t.group_by("qid").agg(unscored=pl.col("score").is_null().sum(), truth_unscored=(pl.col("is_true") & pl.col("score").is_null()).any())
    record = {"run": str(run.resolve()), "step": saved["step"], "weights": "EMA of last.pt", "score": "sum over the query's spectra of log p(spectrum | structure); higher ranks first",
              "recipe_holdout": saved["recipe"].get("holdout"), "label": label, "dropped_queries": prep["dropped"],
              "rows": t.height, "unscored_rows": int(t["score"].null_count()),
              "queries_with_unscored": int((per_q["unscored"] > 0).sum()), "truths_unscored": int(per_q["truth_unscored"].sum()),
              "unscored_per_query": dict(zip(per_q["qid"].cast(pl.Int64).to_list(), per_q["unscored"].to_list(), strict=True)),
              "prepare": prep, "reads": reads}
    (out / "scores" / "f.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("unscored_per_query", "prepare", "reads")}, indent=1))


def fill(out: Path, part: Path) -> None:
    """`out`'s unscored rows (scores/f_ll.parquet null) scored from `part`, a read of the same run and table
    restricted to them (`prepare --only`): each filled row must be null in `out` and scored in `part`; scores/f.json
    records the fill."""
    main_rec, part_rec = (json.loads((d / "scores" / "f.json").read_text()) for d in (out, part))
    # Steps, not paths: a run's last.pt moves on, so a fill may read a frozen copy of the same checkpoint.
    assert main_rec["step"] == part_rec["step"], "the fill read another checkpoint"
    assert main_rec["prepare"]["cands"] == part_rec["prepare"]["cands"], "the fill read another table"
    s = pl.read_parquet(out / "scores" / "f_ll.parquet")
    f = pl.read_parquet(part / "scores" / "f_ll.parquet").rename({"score": "fill"})
    j = s.join(f, on=["qid", "ik14"], how="left", maintain_order="left")
    assert j.height == s.height
    clash = j.filter(pl.col("score").is_not_null() & pl.col("fill").is_not_null()).height
    assert clash == 0, f"{clash} rows scored in both reads"
    j = j.with_columns(score=pl.coalesce("score", "fill"))
    j.select("qid", "ik14", "score").write_parquet(out / "scores" / "f_ll.parquet")
    main_rec.setdefault("fills", []).append({"from": str(part), "rows": int(j["fill"].is_not_null().sum()),
                                             "prepare": part_rec["prepare"], "reads": part_rec["reads"]})
    main_rec["unscored_rows"] = int(j["score"].null_count())
    per_q = j.group_by("qid").agg(unscored=pl.col("score").is_null().sum())
    main_rec["queries_with_unscored"] = int((per_q["unscored"] > 0).sum())
    main_rec["unscored_per_query"] = dict(zip(per_q["qid"].cast(pl.Int64).to_list(), per_q["unscored"].to_list(), strict=True))
    (out / "scores" / "f.json").write_text(json.dumps(main_rec, indent=1) + "\n")
    print(json.dumps({"filled": main_rec["fills"][-1]["rows"], "unscored_rows": main_rec["unscored_rows"]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("prepare", "read", "finish", "fill"))
    ap.add_argument("--cands", type=Path)
    ap.add_argument("--queries", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drop", type=int, nargs="*", default=[])
    ap.add_argument("--run", type=Path)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--label", default="")
    ap.add_argument("--only", type=Path, help="prepare: restrict the table to these candidates (parquet of ik14)")
    ap.add_argument("--part", type=Path, help="fill: the restricted read whose scores fill --out's unscored rows")
    ap.add_argument("--plain", action="store_true", help="read: plain batches, no CUDA graphs (`read`'s wire)")
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare(a.cands, a.queries, a.out, a.drop, a.workers, a.only)
    elif a.stage == "read":
        read(a.run, a.out, a.shard, a.shards, min(a.workers, 8), wire=not a.plain)
    elif a.stage == "finish":
        finish(a.run, a.out, a.label)
    else:
        fill(a.out, a.part)


if __name__ == "__main__":
    main()
