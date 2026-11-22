"""Train the forward readout F with the trunk (`casmi.one.forward`, `casmi.one.trunk`), from scratch, on the
likelihood alone; invoke through an mlq GPU allocation.

    python -m casmi.one.ftrain --out runs/one/forward/NAME [--recipe JSON] [--minutes 11]

Model. `FModel`: the trunk at t = 0 with no condition (T(G), query-free: its fragment states are what a structure's
cache holds) and F on top. The trunk's evidence encoder is not trained here (F never reads a spectrum's peaks into
the structure side).

Data. kgroups' members (`casmi.e2s.ktrain.Groups`; S1's keys are kept out of kgroups at its build: its build.json
`leak` counts, checked at start), S2's members left out (they train in no arm, so S2 is a held-out read), members
the trunk cannot read (over 96 atoms, more than four hydrogens or a charge beyond +-1 on an atom) left out and
counted. `member_frac` keeps a fixed nested subset (the same uniform draw for every fraction: 1/4 within 1/2 within
1): the learning curve. A step is one batch of one atom bucket (`casmi.one.fdata.SHAPES`), the bucket drawn with
probability proportional to its members, so every member weighs the same in expectation (its draws per step scale
with the bucket's rows, its weight in the step's mean inversely); `rows` members drawn with replacement, each with up to `spectra_per_mol` of its spectra (a fixed function of the step: resumable).
A share `lib_dropout` of the spectra train under library "unknown" (also a function of the step), the row F reads
for every library without training spectra (`casmi.one.forward.Acquisition`); the competition test's spectra carry
one (`casmi.data.test_set.PROXY_LIB`), whose own row would be its random initialisation.
Records and peaks are read ahead into the page cache a batch before they are collated.

Loss: the mean per-spectrum NLL of the batch's instances (each a member's spectrum), nats. bf16 autocast (the
likelihood's sums in fp32, `casmi.one.forward`); each bucket's step compiled once (static shapes); NorMuon on the
trunk blocks' matrices, AdamW on the rest (`casmi.training.make_optimizers`); an EMA of the weights for reads.

Reads (on the EMA weights): "own" at `read_every` multiples and the end of each invocation; "full" at the end of
the first invocation past each `full_every` multiple (0: none inside training) and at the last step, or as a job
of its own on last.pt (`--read-full`: a chain's full reads need not sit inside its slices). Cells and their
order of `casmi.e2s.ktrain.Reader` so `casmi.e2s.kread` and fwd-v2's base read (runs/e2s/ktrain/base) apply as they
are, each cell's score its summed log-likelihood over its spectra:
  s1    ksel's S1 lists (truth, slice and generated rows; not the window) under each query's own spectra (`s1_u`
        (cells, 1)); each own term's log-likelihood (`s1_term_ll`, the per-spectrum read of E0).
  s1 donor (full) S1 lists under each donor's spectra (kread's swap: what the structure alone earns).
  s1 test lib (full) S1's own read with every spectrum labelled as the competition test's library (`s1_test_lib_u`):
        the condition every hidden spectrum is read in, against the own read.
  s2    (full) S2's lists under each member's spectra (S2's members train in no role; fwd-v2 trained on them, so its
        S2 read is in-sample; 649 of 34,035 S2 rivals are other members' truths whose spectra train).
  memo  (full) training members' lists under their spectra: the truth's margin against S2's measures memorisation.
Selection (`best.pt`): S2's mean own RR at full reads (optimistic for best.pt itself); S1 is never selected on.
reads/<step>.npz holds the raw read, reads.jsonl the summary, TensorBoard (OUT/tb) both.

An invocation runs for `--minutes` of training, reads, and saves last.pt; the same command resumes it (weights,
moments, average, step), so a run is a chain of 15-minute jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi.checkpoint import save_atomic
from casmi.one import fdata
from casmi.one.forward import Forward, ForwardConfig
from casmi.one.trunk import Graph, Trunk, TrunkConfig
from casmi.training import EMA, lr_at, make_optimizers, require_saved_order, set_lr_scale

ROOT = Path(__file__).resolve().parents[3]
GROUPS = ROOT / "data/e2s/kgroups"
SEL = ROOT / "data/e2s/ksel"
BASE = ROOT / "runs/e2s/ktrain/base"
BASELINES = ROOT / "runs/one/forward/baselines.npz"  # fwd-v2 and writer c per S1 query (built by agents/forward/baselines.py)
HOLDOUT_V3 = "0dd228c5a627d31e4a41eba951837e7188504938d6cd03b67b58c9f9d3d1f0c6"  # novel_z v3 (2026-11-18 20:08)
FRAC_SEED = 20261118  # the member-fraction draw: fixed, so fractions nest
GRAPH_FIELDS = ("element", "node", "edge", "formula", "charge")


@dataclass
class Recipe:
    steps: int = 40_000
    lr: float = 3e-4
    min_lr_frac: float = 0.0
    weight_decay: float = 0.01
    optimizer: str = "normuon"
    muon_lr: float = 0.005
    muon_wd: float = 0.05
    warmup: int = 500
    schedule: str = "wsd"
    decay: int = 4000
    seed: int = 0
    ema_steps: int = 1000
    read_every: int = 2500  # an own read (S1 under its own spectra)
    full_every: int = 10_000  # a full read at the end of the first invocation past each multiple (0: none), and at the end
    log_every: int = 50
    workers: int = 4
    read_workers: int = 4
    spectra_per_mol: int = 4
    # Each training spectrum's library is relabelled "unknown" with this probability (`lib_drops`), which trains the
    # row every library without training spectra reads (`casmi.one.forward.Acquisition`; the competition test's
    # among them). 1.0 conditions on no library at all: one shared row.
    lib_dropout: float = 0.1
    member_frac: float = 1.0
    rows_scale: list = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])  # per bucket: x `fdata.SHAPES`' rows, spectra, edges
    compile_mode: str = "default"  # torch.compile's mode for the training step ("reduce-overhead": CUDA graphs)
    holdout: str = "data/aligned/holdouts/novel_z.parquet"  # every key in it trains in no role
    holdout_sha256: str = HOLDOUT_V3  # the table's content, checked at every start (`check_holdout`)
    model: dict = field(default_factory=dict)  # TrunkConfig overrides
    forward: dict = field(default_factory=dict)  # ForwardConfig overrides


# Recipe fields a checkpoint's saved recipe can lack, at the value its run trained under.
PREDATES = {"lib_dropout": 0.0}


def restore(saved: dict) -> Recipe:
    """A checkpoint's recipe, the fields its run predates at the values it ran under (`PREDATES`)."""
    return Recipe(**(PREDATES | saved["recipe"]))


class FModel(nn.Module):
    """T(G) at t = 0, unconditioned, and F reading it."""

    def __init__(self, tc: TrunkConfig, fc: ForwardConfig):
        super().__init__()
        self.trunk = Trunk(tc)
        self.f = Forward(fc)

    def trained(self) -> list[nn.Parameter]:
        skip = {id(p) for p in self.trunk.evidence.parameters()}
        return [p for p in self.parameters() if id(p) not in skip]

    def hidden_matrices(self) -> list[nn.Parameter]:
        return [m.weight for m in self.trunk.blocks.modules() if isinstance(m, nn.Linear) and min(m.weight.shape) >= 16]

    def states(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        g = Graph(*(b[k] for k in GRAPH_FIELDS))
        out = self.trunk(g, torch.zeros(g.element.shape[0], device=g.element.device))
        return self.f.states(out.atoms, out.pairs, out.molecule, b)

    def forward(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.f.spectrum_ll(self.states(b), b)


def to_device(v: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    """A batch on the device, a wire batch made whole there (`fdata.on_device`)."""
    return fdata.on_device({k: torch.as_tensor(x).to(device, non_blocking=True) for k, x in v.items()})


# ---------------------------------------------------------------------------------------------------------- data


def supported(store, rows: np.ndarray) -> np.ndarray:
    """Per store row: whether the trunk can read it and a bucket holds it (vectorised over the atom columns)."""
    off = np.asarray(store.atom_off)
    a, b = off[rows], off[rows + 1]
    n = b - a
    feat = np.asarray(store.atom_feat)
    ok = (np.asarray(store.status)[rows] != 2) & (n > 0) & (n <= fdata.SHAPES[-1].atoms)
    idx = np.concatenate([np.arange(x, y) for x, y in zip(a[ok], b[ok], strict=True)]) if ok.any() else np.zeros(0, np.int64)
    bad = (feat[idx, 2] > fdata.MAX_HS) | (np.abs(feat[idx, 3].astype(np.int64) - 2) > 1)
    owner = np.repeat(np.flatnonzero(ok), n[ok])
    ok[np.unique(owner[bad])] = False
    return ok


def cap_compile_pool() -> None:
    """Inductor's compile pool at 2 workers unless the job sets TORCHINDUCTOR_COMPILE_THREADS: its default is one
    worker a core, and beside other jobs' builds that took the shared machine into swap (2026-11-18 22:01, mlqd
    killed by systemd-oomd). scripts/omni/snap_submit.py sets the variable too."""
    if "TORCHINDUCTOR_COMPILE_THREADS" not in os.environ:
        import torch._inductor.config

        torch._inductor.config.compile_threads = 2


def check_holdout(recipe: Recipe) -> None:
    """The hold-out table at the recipe's path is the one it names by content: a run binds a table, not a path
    (f0's first slice read v2 at the same path, 2026-11-18)."""
    from casmi.receipt import file_digest

    got = file_digest(ROOT / recipe.holdout)["sha256"]
    assert got == recipe.holdout_sha256, f"hold-out {recipe.holdout}: sha256 {got}, the recipe binds {recipe.holdout_sha256}"


def full_due(step: int, last_full: int, recipe: Recipe) -> bool:
    """Whether an invocation ending at `step` makes a full read: it crossed a `full_every` multiple since the last
    one (never inside training with `full_every` 0), or it is the run's last step; never twice at one step."""
    crossed = recipe.full_every > 0 and step // recipe.full_every > last_full // recipe.full_every
    return (crossed or step >= recipe.steps) and last_full != step


def held_out(mol_id: np.ndarray, holdout: Path) -> np.ndarray:
    """Per member: whether its structure's key is any key of the hold-out table (`casmi.aligned.holdout`: the
    novel-z structures, their twins and the prior rows near them), so no held-out structure's spectra train F."""
    keys = pl.read_parquet(holdout, columns=["key"])["key"].unique().implode()
    corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key"])
    held = corpus.filter(pl.col("key").is_in(keys))["mol_id"].to_numpy()
    return np.isin(mol_id, held)


def lib_drops(recipe: Recipe, n: int, count: int) -> np.ndarray:
    """Batch n's (count,) spectra, in collation order: whether each trains as library "unknown" (a function of
    (seed, n) alone, like `TrainStream.plan`)."""
    return np.random.default_rng([recipe.seed, 11, n]).random(count) < recipe.lib_dropout


def seen_libraries(recipe: Recipe) -> np.ndarray:
    """(N_LIBS,) bool: the libraries with spectra in the training pool, and "unknown" if dropout trains it."""
    from casmi.one.forward import N_LIBS, UNKNOWN_LIB

    s = TrainStream(recipe)
    s._prepare()
    specs = np.concatenate([s.g.spec[s.g.spec_off[m]:s.g.spec_off[m + 1]] for m in s.pool])
    seen = np.bincount(s.spectra.lib_id[specs], minlength=N_LIBS) > 0
    seen[UNKNOWN_LIB] |= recipe.lib_dropout > 0
    return seen


def buckets_of(store, rows: np.ndarray) -> np.ndarray:
    n = np.diff(np.asarray(store.atom_off))[rows]
    return np.searchsorted(np.array([s.atoms for s in fdata.SHAPES]), n, side="left")


class TrainStream(torch.utils.data.IterableDataset):
    """Training batches from batch `start` on (module docstring), each the `fdata.Batch` fields plus `bucket` and
    `dropped` (members refused for lack of edge room)."""

    def __init__(self, recipe: Recipe, start: int = 0):
        self.recipe, self.start = recipe, start
        self._ready = False

    def __getstate__(self) -> dict:
        return {"recipe": self.recipe, "start": self.start, "_ready": False}

    def _prepare(self) -> None:
        from casmi.e2s.kpack import PackedSpectra, PackedStore
        from casmi.e2s.ktrain import Groups, held_groups

        leak = json.loads((GROUPS / "build.json").read_text())["leak"]
        assert leak["a3_key"] == 0 and leak["held_out_key"] == 0 and leak["member_identity"] == 0, leak
        g = Groups.load(held_groups(SEL, GROUPS), GROUPS)
        self.store = PackedStore(GROUPS / "packed")
        self.spectra = fdata.Spectra(PackedSpectra.load(GROUPS / "spectra"))
        keep = np.random.default_rng(FRAC_SEED).random(len(g.row)) < self.recipe.member_frac
        pool = np.flatnonzero(~g.held & keep & (np.diff(g.spec_off) > 0) & ~held_out(g.mol_id, ROOT / self.recipe.holdout))
        pool = pool[supported(self.store, g.row[pool])]
        self.g, self.pool = g, pool
        b = buckets_of(self.store, g.row[pool])
        self.shapes = fdata.scaled(self.recipe.rows_scale)
        self.by_bucket = [pool[b == k] for k in range(len(self.shapes))]
        # A bucket's share of the steps is its share of the members: a member of bucket k is then drawn rows_k / n_k
        # x p_k ~ rows_k times a step and weighs 1 / spectra_k ~ 1 / rows_k in its step's mean, the same for all.
        w = np.array([len(p) for p in self.by_bucket], np.float64)
        self.bucket_p = w / w.sum()
        self._ready = True

    def plan(self, n: int) -> tuple[int, np.ndarray, list[np.ndarray]]:
        """Batch n's bucket, members and spectra: a function of (seed, n) alone."""
        rng = np.random.default_rng([self.recipe.seed, 7, n])
        k = int(rng.choice(len(self.shapes), p=self.bucket_p))
        members = self.by_bucket[k][rng.integers(len(self.by_bucket[k]), size=self.shapes[k].rows)]
        g, out = self.g, []
        for m in members:
            own = g.spec[g.spec_off[m]:g.spec_off[m + 1]]
            out.append(np.sort(rng.choice(own, min(len(own), self.recipe.spectra_per_mol), replace=False)))
        return k, members, out

    def read_ahead(self, n: int) -> None:
        _, members, specs = self.plan(n)
        self.store.read_ahead(self.g.row[members])
        self.spectra.read_ahead(np.concatenate(specs))

    def batch(self, n: int) -> dict[str, np.ndarray]:
        from casmi.one.forward import UNKNOWN_LIB

        k, members, specs = self.plan(n)
        sh = self.shapes[k]
        b = fdata.Batch.empty(sh)
        dropped = 0
        drops = iter(lib_drops(self.recipe, n, sum(len(ss) for ss in specs)))
        for m, ss in zip(members, specs, strict=True):
            rec = fdata.record(self.store, int(self.g.row[m]), sh.frags)
            sps = [fdata.spectrum(self.spectra, int(s)) for s in ss]
            for sp in sps:
                if next(drops):
                    sp.lib = UNKNOWN_LIB
            if not b.add(int(m), rec, sps):
                dropped += 1
        return b.v | {"bucket": np.array(k), "dropped": np.array(dropped)}

    def __iter__(self):
        if not self._ready:
            self._prepare()
        info = torch.utils.data.get_worker_info()
        w, workers = (0, 1) if info is None else (info.id, info.num_workers)
        n = self.start + w
        self.read_ahead(n)
        while True:
            self.read_ahead(n + workers)
            yield self.batch(n)
            n += workers


# --------------------------------------------------------------------------------------------------------- reads


@dataclass
class ReadSet:
    """One store's read instances: unique (row, spectrum) pairs sorted by row (`rows`, `specs`), and the chunks
    (instance ranges of one bucket, whole rows) the workers collate."""

    name: str
    store_dir: Path
    rows: np.ndarray
    specs: np.ndarray
    chunks: list[tuple[int, np.ndarray]]  # (bucket, instance indices)
    lib: int = -1  # every spectrum read under this library (-1: its own)

    def index(self, rows: np.ndarray, specs: np.ndarray) -> np.ndarray:
        key = (self.rows.astype(np.int64) << 32) | self.specs
        k = (np.asarray(rows, np.int64) << 32) | np.asarray(specs, np.int64)
        at = np.searchsorted(key, k)
        assert (key[np.minimum(at, len(key) - 1)] == k).all()
        return at


def read_set(name: str, store_dir: Path, rows: np.ndarray, specs: np.ndarray) -> ReadSet:
    from casmi.e2s.kpack import PackedStore

    key = np.unique((np.asarray(rows, np.int64) << 32) | np.asarray(specs, np.int64))
    rows, specs = key >> 32, key & 0xFFFFFFFF
    store = PackedStore(store_dir)
    urow, start = np.unique(rows, return_index=True)
    ok = supported(store, urow)
    assert ok.all(), f"{name}: {int((~ok).sum())} rows the trunk cannot read"
    bk = buckets_of(store, urow)
    ends = np.r_[start[1:], len(rows)]
    chunks = []
    for k, sh in enumerate(fdata.SHAPES):
        sel = np.flatnonzero(bk == k)
        for lo in range(0, len(sel), sh.rows):
            part = sel[lo:lo + sh.rows]
            chunks.append((k, np.concatenate([np.arange(start[i], ends[i]) for i in part])))
    return ReadSet(name, store_dir, rows, specs, chunks)


class ReadStream(torch.utils.data.IterableDataset):
    """Collated batches of the read sets' chunks, round-robin over workers; a chunk that overflows a batch's edges
    continues in another. Each batch also carries `inst` (spectra,) its instance per spectrum slot (-1: none) and
    `set`."""

    def __init__(self, sets: list[ReadSet]):
        self.sets = sets

    def __iter__(self):
        from casmi.e2s.kpack import PackedSpectra, PackedStore

        info = torch.utils.data.get_worker_info()
        w, workers = (0, 1) if info is None else (info.id, info.num_workers)
        jobs = [(si, k, inst) for si, rs in enumerate(self.sets) for k, inst in rs.chunks][w::workers]
        stores, spectra = {}, {}
        for si, k, inst in jobs:
            rs = self.sets[si]
            if rs.store_dir not in stores:
                stores[rs.store_dir] = PackedStore(rs.store_dir)
                spectra[rs.store_dir] = fdata.Spectra(PackedSpectra.load(rs.store_dir.parent / "spectra"))
            store, sp = stores[rs.store_dir], spectra[rs.store_dir]
            sh = fdata.SHAPES[k]
            urow, first = np.unique(rs.rows[inst], return_index=True)
            last = np.r_[first[1:], len(inst)]
            b = fdata.Batch.empty(sh)
            slots: list[int] = []
            for r, a, e in zip(urow, first, last, strict=True):
                rec = fdata.record(store, int(r), sh.frags)
                specs = [fdata.spectrum(sp, int(s)) for s in rs.specs[inst[a:e]]]
                if rs.lib >= 0:
                    for x in specs:
                        x.lib = rs.lib
                if not b.add(int(r), rec, specs):
                    yield self._out(b, slots, si)
                    b, slots = fdata.Batch.empty(sh), []
                    assert b.add(int(r), rec, specs), f"{rs.name}: row {r} overflows an empty {sh}"
                slots += inst[a:e].tolist()
            if b.rows:
                yield self._out(b, slots, si)

    @staticmethod
    def _out(b: fdata.Batch, slots: list[int], si: int) -> dict[str, np.ndarray]:
        inst = np.full(b.shape.spectra, -1, np.int64)
        inst[:len(slots)] = slots
        return b.v | {"inst": inst, "set": np.array(si), "bucket": np.array(fdata.SHAPES.index(b.shape))}


class Reads:
    """S1, S2 and memo reads in `casmi.e2s.ktrain.Reader`'s cell order (module docstring). A read is "own" (S1 under
    the queries' own spectra) or "full" (also S1 under the donors' spectra, S2 and memo)."""

    def __init__(self, workers: int, holdout: Path):
        from casmi.e2s.ktrain import Groups, group_terms, held_groups, s1_tables, s1_terms

        self.workers = workers
        g = Groups.load(held_groups(SEL, GROUPS), GROUPS)
        lists, queries, self.n_reads = s1_tables(SEL)
        kinds = lists.with_row_index("cell").select("cell", "kind")
        t = s1_terms(lists, queries, self.n_reads).join(kinds, on="cell").filter(pl.col("kind") != "window")
        self.s1_terms = {"own": t.filter(pl.col("read") == 0).sort("cell", "spectrum"),
                         "donor": t.filter(pl.col("read") > 0).sort("cell", "read", "spectrum")}
        self.n_s1 = lists.height
        mid = {m: i for i, m in enumerate(g.mol_id.tolist())}
        self.group_terms, self.group_held = {}, {}
        for name in ("s2", "memo"):
            d = pl.read_parquet(SEL / f"{name}.parquet").sort("mol_id")
            self.group_terms[name] = group_terms(g, np.array([mid[m] for m in d["mol_id"].to_list()], np.int64),
                                                 d["spectra"].to_list())
            self.group_held[name] = held_out(d["mol_id"].to_numpy(), holdout)  # per member (kread's m)
        kg = pl.concat([self.group_terms[n].select("row", "spectrum") for n in ("s2", "memo")])
        st = self.s1_terms
        self.sets = {"s1": read_set("s1", SEL / "packed", st["own"]["row"].to_numpy(), st["own"]["spectrum"].to_numpy()),
                     "s1_donor": read_set("s1_donor", SEL / "packed", st["donor"]["row"].to_numpy(), st["donor"]["spectrum"].to_numpy()),
                     "kg": read_set("kg", GROUPS / "packed", kg["row"].to_numpy(), kg["spectrum"].to_numpy())}
        # S1's own reads under the competition test's library label: the condition every hidden spectrum is read in.
        from dataclasses import replace

        from casmi.data.test_set import PROXY_LIB
        from casmi.spectra import LIB_INDEX

        self.sets["s1_test_lib"] = replace(self.sets["s1"], name="s1_test_lib", lib=LIB_INDEX[PROXY_LIB])
        # The base read's index must describe these very cells.
        base = np.load(BASE / "index.npz")
        for name, terms in self.group_terms.items():
            cells = terms.unique("cell", keep="first").sort("cell")
            assert (cells["row"].to_numpy() == base[f"{name}_row"]).all(), f"{name} cells differ from the base read's"
        assert len(base["s1_q"]) == self.n_s1 and base["s1_donor_row"].shape[1] == self.n_reads
        self.index = {k: base[k] for k in base.files}

    def _instances(self, model: FModel, compiled, device, names: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Per read set: (log-likelihood, noise gate) of each instance. Results stay on the device until the end."""
        sets = [self.sets[n] for n in names]
        # One spare slot past the end takes the padding instances, so the scatter needs no mask (and no host sync).
        out = {n: (torch.full((len(rs.rows) + 1,), torch.nan, device=device), torch.full((len(rs.rows) + 1,), torch.nan, device=device))
               for n, rs in zip(names, sets, strict=True)}
        loader = torch.utils.data.DataLoader(ReadStream(sets), batch_size=None, num_workers=self.workers,
                                             pin_memory=True, prefetch_factor=4, multiprocessing_context="forkserver")
        for batch in loader:
            name, inst = names[int(batch.pop("set"))], batch.pop("inst").to(device, non_blocking=True)
            k = int(batch.pop("bucket"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = compiled[k](model, to_device(batch, device))
            ll, gate = out[name]
            at = torch.where(inst >= 0, inst, len(ll) - 1)
            ll[at] = o["ll"].float()
            gate[at] = o["noise_gate"].float()
        res = {n: (ll[:-1].cpu().numpy().astype(np.float64), g[:-1].cpu().numpy().astype(np.float64)) for n, (ll, g) in out.items()}
        for n, (ll, _) in res.items():
            assert np.isfinite(ll).all(), f"{n}: {int((~np.isfinite(ll)).sum())} instances unread"
        return res

    @torch.no_grad()
    def __call__(self, model: FModel, compiled, device, full: bool) -> dict[str, np.ndarray]:
        t0 = time.monotonic()
        names = ["s1", "s1_test_lib", "s1_donor", "kg"] if full else ["s1"]
        inst = self._instances(model, compiled, device, names)
        n = self.n_s1
        u = np.full((n, self.n_reads if full else 1), np.nan)
        st = self.s1_terms["own"]
        cell = st["cell"].to_numpy()
        ll0, g0 = inst["s1"]
        at = self.sets["s1"].index(st["row"].to_numpy(), st["spectrum"].to_numpy())
        has = np.zeros(n, bool)
        has[cell] = True
        u[has, 0] = 0.0
        np.add.at(u[:, 0], cell, ll0[at])
        g = np.bincount(cell, weights=g0[at], minlength=n) / np.maximum(np.bincount(cell, minlength=n), 1)
        raw = {"s1_gate": np.where(has, g, np.nan).astype(np.float32), "s1_prior": np.zeros(n, np.float32),
               "s1_term_cell": cell, "s1_term_spectrum": st["spectrum"].to_numpy(), "s1_term_ll": ll0[at].astype(np.float32)}
        if full:
            raw["s1_test_lib_u"] = np.where(has, np.bincount(cell, weights=inst["s1_test_lib"][0][at], minlength=n), np.nan).astype(np.float32)
            dt = self.s1_terms["donor"]
            c, r = dt["cell"].to_numpy(), dt["read"].to_numpy()
            at = self.sets["s1_donor"].index(dt["row"].to_numpy(), dt["spectrum"].to_numpy())
            flat = c * self.n_reads + r
            hit = np.zeros(n * self.n_reads, bool)
            hit[flat] = True
            v = np.bincount(flat, weights=inst["s1_donor"][0][at], minlength=n * self.n_reads).reshape(n, -1)
            u[:, 1:] = np.where(hit.reshape(n, -1), v, np.nan)[:, 1:]
            ll1, g1 = inst["kg"]
            for name, terms in self.group_terms.items():
                at = self.sets["kg"].index(terms["row"].to_numpy(), terms["spectrum"].to_numpy())
                c = terms["cell"].to_numpy()
                nc = int(c.max()) + 1
                raw[f"{name}_u"] = np.bincount(c, weights=ll1[at], minlength=nc).astype(np.float32)
                raw[f"{name}_gate"] = (np.bincount(c, weights=g1[at], minlength=nc) / np.maximum(np.bincount(c, minlength=nc), 1)).astype(np.float32)
            raw["s2_prior"] = np.zeros(len(raw["s2_u"]), np.float32)
        raw["s1_u"] = u.astype(np.float32)
        raw["seconds"] = np.array(time.monotonic() - t0)
        return raw


def summarise(reads: Reads, raw: dict, base: dict, baselines: dict) -> dict:
    """The read against fwd-v2's base read and writer c (`baselines`: per S1 query in `kread.S1`'s order), each
    comparison paired on the same queries, rows and spectra.

    S1: fwd-v2 never trained on S1's structures. S2: kgroups' members are fwd-v2's training molecules, so fwd-v2's S2
    read is in-sample (an upper reference), while F never saw S2's members; some of S2's (649 of 34,035) and S1's
    (1,423 slice rows) rivals are other training members' truths (a rival's spectra trained, never as a rival).
    Memo margins leave out members in the hold-out (they train in no role here)."""
    from casmi.e2s.kread import S1, group_reads, margins, paired, paired_sel, s2_reads, split

    index = reads.index
    s = S1(index, raw)
    b = S1(index, base)
    out: dict = {}
    for rivals in ("slice", "all", "generated"):
        a, r = s.own(rivals), b.own(rivals)
        out[f"s1_{rivals}"] = split(a["rr"], s.e180) | {"top1": split(a["top1"], s.e180)["sel"],
                                                         "vs_fwd": paired_sel(a["rr"], r["rr"], s.e180)}
    out["s1_slice"]["vs_c"] = paired_sel(s.own("slice")["rr"], baselines["c_rr"], s.e180)  # c was read on the slice rows
    truth = index["s1_true"]
    n_spec = np.bincount(raw["s1_term_cell"], minlength=len(truth))
    out["s1_truth_nll"] = float(-raw["s1_u"][truth, 0].sum() / n_spec[truth].sum())
    out["s1_truth_nll_base"] = float(base["nll"].mean())  # fwd-v2 on the same spectra (the guard's: S1 truths' own)
    if "s2_u" not in raw:
        return out
    if "s1_test_lib_u" in raw:  # a read that predates it lacks it
        t = S1(index, raw | {"s1_u": raw["s1_test_lib_u"][:, None]}).own("all")["rr"]
        out["s1_test_lib"] = {"rr": split(t, s.e180)["sel"], "vs_own": paired_sel(t, s.own("all")["rr"], s.e180)}
    sw, swb = s.swap("all"), b.swap("all")
    out["s1_swap"] = {"rr": split(sw["rr"], s.e180)["sel"], "base_rr": split(swb["rr"], s.e180)["sel"],
                      "vs_fwd": paired_sel(sw["rr"], swb["rr"], s.e180),
                      "dep": split(s.own("all")["rr"] - sw["rr"], s.e180)["sel"],
                      "base_dep": split(b.own("all")["rr"] - swb["rr"], s.e180)["sel"]}
    keep = ~reads.group_held["s2"]  # S2's members in the hold-out leave every S2 number (per member, kread's order)
    s2, s2b = ({k: v[keep] for k, v in s2_reads(index, r).items()} for r in (raw, base))
    out["s2"] = {"own_rr": float(np.mean(s2["own_rr"])), "base_own_rr_in_sample": float(np.mean(s2b["own_rr"])),
                 "vs_fwd_in_sample": paired(s2["own_rr"], s2b["own_rr"]), "swap_rr": float(np.nanmean(s2["swap_rr"])),
                 "base_swap_rr": float(np.nanmean(s2b["swap_rr"])), "members": int(keep.sum())}
    def kept_margins(name: str) -> np.ndarray:
        """`kread.margins` (truth minus best rival, per spectrum), members of the hold-out left out."""
        df = group_reads(index, raw, name)
        df = df.filter(~pl.col("m").is_in(pl.Series(np.flatnonzero(reads.group_held[name])).implode()))
        return margins(df)

    m_s2, m_memo = kept_margins("s2"), kept_margins("memo")
    out["memo"] = {"margin_memo": float(m_memo.mean()), "margin_s2": float(m_s2.mean()), "gap": float(m_memo.mean() - m_s2.mean())}
    return out


# ------------------------------------------------------------------------------------------------------- train


def step_fn(model: FModel, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    out = model(b)
    valid = b["spec_valid"].float()
    n = valid.sum().clamp(min=1)
    loss = -(out["ll"] * valid).sum() / n
    stats = torch.stack([loss.detach(), (out["explained"] * valid).sum() / n, (out["noise_gate"] * valid).sum() / n, n])
    return loss, stats


def read_fn(model: FModel, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return model(b)


def warm_up(model: FModel, recipe: Recipe, train_step, device, board) -> None:
    """One real batch of each bucket forward and backward (no update: the gradients are zeroed), so every training
    graph is compiled before the clock matters and each bucket's step time and peak memory are on record."""
    stream = TrainStream(recipe)
    stream._prepare()
    seen: dict[int, dict] = {}
    for n in range(1_000_000, 1_000_000 + 10_000):  # batch numbers the run never draws
        k = stream.plan(n)[0]
        if k in seen:
            continue
        v = stream.batch(n)
        v.pop("bucket"), v.pop("dropped")
        b = to_device(v, device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(3):
            t0 = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = train_step(model, b)
            loss.backward()
            torch.cuda.synchronize()
            times.append(time.monotonic() - t0)
        model.zero_grad(set_to_none=False)
        seen[k] = {"compile_s": times[0], "step_s": min(times[1:]), "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                   "spectra": int(v["spec_valid"].sum()), "nll": float(loss)}
        print(f"warm-up bucket {k}: {seen[k]}", flush=True)
        board.add_scalar(f"warmup/step_s_{k}", seen[k]["step_s"], 0)
        board.add_scalar(f"warmup/peak_gb_{k}", seen[k]["peak_gb"], 0)
        if len(seen) == len(fdata.SHAPES):
            break
    torch.cuda.reset_peak_memory_stats()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipe", default="{}")
    ap.add_argument("--minutes", type=float, default=11.0, help="training minutes (the read and save come after)")
    ap.add_argument("--read-full", action="store_true", help="no training: a full read of last.pt (its EMA weights)")
    ap.add_argument("--until", type=int, default=0)
    args = ap.parse_args()
    train(args.out, json.loads(args.recipe), args.minutes, args.until, read_only=args.read_full)


def train(out: Path, overrides: dict, minutes: float, until: int = 0, read_only: bool = False) -> None:
    from torch.utils.tensorboard import SummaryWriter

    start = time.monotonic()
    cap_compile_pool()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    last = out / "last.pt"
    saved = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    recipe = restore(saved) if saved else Recipe(**overrides)
    check_holdout(recipe)
    tc, fc = TrunkConfig(**recipe.model), ForwardConfig(**recipe.forward)
    model = FModel(tc, fc).to(device)
    params = model.trained()
    opts = make_optimizers(model, model.hidden_matrices(), recipe, params=params)
    ema = EMA(params, 1 - 1 / recipe.ema_steps)
    step, best, last_full = 0, -float("inf"), 0
    if saved:
        model.load_state_dict(saved["model"])
        require_saved_order(model, params, saved["model"])  # EMA and optimiser state are positional
        for o, s in zip(opts, saved["opts"], strict=True):
            o.load_state_dict(s)
        from casmi.training import device_lrs

        device_lrs(opts)
        ema.load_state_dict(saved["ema"])
        step, best, last_full = saved["step"], saved["best"], saved.get("last_full", 0)
    else:
        model.f.acquisition.lib_seen.copy_(torch.from_numpy(seen_libraries(recipe)))
    print(f"model {sum(p.numel() for p in params) / 1e6:.1f}M trained parameters, step {step}", flush=True)
    stream = TrainStream(recipe, start=step)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=recipe.workers, pin_memory=True,
                                         prefetch_factor=4, multiprocessing_context="forkserver")
    train_step = torch.compile(step_fn, dynamic=False, mode=recipe.compile_mode)
    read_step = torch.compile(read_fn, dynamic=False)
    reads = Reads(recipe.read_workers, ROOT / recipe.holdout)
    base = dict(np.load(BASE / "read.npz"))
    baselines = dict(np.load(BASELINES))
    board = SummaryWriter(out / "tb")
    deadline = start + 60 * minutes
    stop = min(recipe.steps, until) if until else recipe.steps

    def read(full: bool) -> None:
        nonlocal best, last_full
        with ema.applied():
            model.eval()
            raw = reads(model, [read_step] * len(fdata.SHAPES), device, full)
            model.train()
        (out / "reads").mkdir(exist_ok=True)
        np.savez(out / "reads" / f"{step}{'_full' if full else ''}.npz", **raw)
        s = summarise(reads, raw, base, baselines) | {"full": full}
        for k, v in s.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    if isinstance(vv, (int, float)):
                        board.add_scalar(f"read/{k}/{kk}", vv, step)
                    elif isinstance(vv, dict) and "mean" in vv:
                        board.add_scalar(f"read/{k}/{kk}", vv["mean"], step)
            else:
                board.add_scalar(f"read/{k}", v, step)
        with (out / "reads.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, "seconds": float(raw["seconds"]), **s}) + "\n")
        print(f"read at {step} ({float(raw['seconds']):.0f} s): S1 slice sel {s['s1_slice']['sel']:.4f} "
              f"(vs fwd-v2 {s['s1_slice']['vs_fwd']['mean']:+.4f} se {s['s1_slice']['vs_fwd']['se']:.4f}; vs c "
              f"{s['s1_slice']['vs_c']['mean']:+.4f} se {s['s1_slice']['vs_c']['se']:.4f}), all sel {s['s1_all']['sel']:.4f}; "
              f"S1 truth NLL {s['s1_truth_nll']:.3f} (fwd-v2 {s['s1_truth_nll_base']:.3f})", flush=True)
        if not full:
            return
        last_full = step
        print(f"  full: S1 swap RR {s['s1_swap']['rr']:.4f} (fwd-v2 {s['s1_swap']['base_rr']:.4f}), dep {s['s1_swap']['dep']:.4f} "
              f"(fwd-v2 {s['s1_swap']['base_dep']:.4f}); S2 own RR {s['s2']['own_rr']:.4f} (fwd-v2 in-sample "
              f"{s['s2']['base_own_rr_in_sample']:.4f}); memorisation gap {s['memo']['gap']:+.3f}; S1 under the test's "
              f"library RR {s['s1_test_lib']['rr']:.4f} (own {s['s1_test_lib']['vs_own']['mean']:+.4f})", flush=True)
        if s["s2"]["own_rr"] > best:
            best = s["s2"]["own_rr"]
            with ema.applied():
                save_atomic({"model": model.state_dict(), "trunk": asdict(tc), "forward": asdict(fc),
                             "recipe": asdict(recipe), "step": step, "s2_own_rr": best}, out / "best.pt")

    def save() -> None:
        save_atomic({"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "ema": ema.state_dict(),
                     "recipe": asdict(recipe), "step": step, "best": best, "last_full": last_full}, last)
        (out / "status.json").write_text(json.dumps({"step": step, "best": best, "done": step >= recipe.steps,
                                                     "seconds": time.monotonic() - start}) + "\n")

    if read_only:
        assert saved, "--read-full reads an existing last.pt"
        if last_full != step:
            read(full=True)
            save()
        board.flush()
        return
    model.train()
    it = iter(loader)  # the workers start (and collate ahead) while the warm-up compiles
    t_warm = time.monotonic()
    warm_up(model, recipe, train_step, device, board)  # every invocation: a resumed slice compiles here, not in its steps
    t_warm = time.monotonic() - t_warm
    print(f"warm-up {t_warm:.1f} s (start to warm {time.monotonic() - start:.1f} s)", flush=True)
    board.add_scalar("warmup/seconds", t_warm, step)
    stats, t_log, waited, dropped = [], time.monotonic(), 0.0, 0
    read_at = step
    while step < stop and time.monotonic() < deadline:
        t0 = time.monotonic()
        batch = next(it)
        waited += time.monotonic() - t0
        batch.pop("bucket")
        dropped += int(batch.pop("dropped"))
        b = to_device(batch, device)
        set_lr_scale(opts, lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, st = train_step(model, b)
        loss.backward()
        for o in opts:
            o.step()
        for o in opts:
            o.zero_grad(set_to_none=False)
        ema.update()
        step += 1
        stats.append(st.detach())
        if step % recipe.log_every == 0:
            s = torch.stack(stats).cpu().numpy()
            dt = time.monotonic() - t_log
            w = s[:, 3] / s[:, 3].sum()
            board.add_scalar("train/nll", float((s[:, 0] * w).sum()), step)
            board.add_scalar("train/explained", float((s[:, 1] * w).sum()), step)
            board.add_scalar("train/noise_gate", float((s[:, 2] * w).sum()), step)
            board.add_scalar("train/spectra_per_step", float(s[:, 3].mean()), step)
            board.add_scalar("train/steps_per_s", recipe.log_every / dt, step)
            board.add_scalar("train/loader_wait_share", waited / dt, step)
            board.add_scalar("train/dropped_members", dropped, step)
            board.add_scalar("train/lr", lr_at(step, recipe.steps, recipe.warmup, recipe), step)
            print(f"step {step}: nll {(s[:, 0] * w).sum():.4f}, explained {(s[:, 1] * w).sum():.3f}, "
                  f"{recipe.log_every / dt:.2f} steps/s, wait {waited / dt:.2f}, dropped {dropped}", flush=True)
            stats, t_log, waited, dropped = [], time.monotonic(), 0.0, 0
        if step % recipe.read_every == 0 and step < stop:
            read(full=False)
            read_at = step
    full = full_due(step, last_full, recipe)
    if full or read_at != step:
        read(full=full)
    save()
    board.flush()
    print(json.dumps({"step": step, "best": best, "seconds": time.monotonic() - start,
                      "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}), flush=True)


if __name__ == "__main__":
    main()
