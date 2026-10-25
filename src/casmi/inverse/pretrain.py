"""LeJEPA pretraining of the inverse model's graph tower on unlabelled structures: masked-subgraph
prediction with SIGReg in place of a teacher.

Every training structure, same-formula, near-mass and hard decoy (`casmi.inverse.train.MoleculeData`;
millions of database structures, all already featurised) is a pretraining example, once per metric
key, except the held-out validation and evaluation structures (by metric key, as decoys are kept from
training), so C3-like evaluation stays novel to the tower.

Each molecule is encoded twice by the same tower (`GraphTower.tokens`), from its structure alone:
  target   the whole molecule;
  context  a connected subgraph of about `mask_rate` of its atoms masked: their features are hidden
           (each replaced by a learned "unknown" vector), every bond touching one loses its type, and
           so do the bond-revealing features of the unmasked atoms bonded to one (hydrogens, charge,
           aromaticity, hybridisation, valence: from those and its visible bonds, an edge atom's
           hidden bond order follows by arithmetic). Distances, elements and degrees outside the
           region stay visible, the masked atoms' positions among them (`context_view`); the region's
           elements, hydrogens, unsaturation and aromaticity are what is left to predict.
One predictor maps the context states of the masked atoms to the target's projections of them, another
the context's global token to the target's (the global token is what fine-tuning reads). With bond
types visible the task was nearly solved (validation error 0.0006 against unit-variance projections:
masked atoms were mostly told apart by their bond patterns alone). A predictive objective, not view invariance: masked views of two isomers that differ only in the masked
part are identical, so invariance to masking would merge exactly the isomers the inverse model has
to separate, while prediction keeps the target's information. Neither view sees the fingerprint: it
would leak the masked atoms into the context, and in the target alone it would be information the
context cannot predict, which the shared tower would learn to suppress. Fine-tuning trains the
fingerprint MLP that starts the global tokens.

Nothing stops gradients: as in LeJEPA (Balestriero and LeCun, 2025, arXiv:2511.08544), SIGReg keeps
the projections from collapsing by pulling them towards an isotropic Gaussian (an Epps-Pulley test
of the characteristic function along random directions), on sampled atom tokens and on molecules'
global tokens. The loss is (1 - lambda) prediction (squared error per projection dimension, atoms and
molecules weighted by `mol_pred_weight`) + lambda SIGReg; validation also reports the effective rank of
the projections. No dropout: on the target it would add noise to the regression target that no
prediction can remove.

The pretrained tower initialises the joint model (`casmi.inverse.train`, `init_tower`).

    uv run python -m casmi.inverse.pretrain --set run_dir=runs/pretrain/jepa
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from numba import njit
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torch.utils.tensorboard import SummaryWriter

from casmi.batchbuf import Fields, Layout, layout, views
from casmi.checkpoint import save_atomic
from casmi.config import parse_config
from casmi.cuda_graph import GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.forward.data import N_BOND_CODES
from casmi.holdout import STRUCTURES, split_binding
from casmi.inverse.data import pack_first_fit
from casmi.inverse.model import TOWER_TOKENS, GraphTower, InverseConfig, hidden_matrices
from casmi.inverse.train import DECOY, FOREIGN, HARD, OWNER, MoleculeData
from casmi.molgraph import HEADER, GraphStore, pack_graphs, reset_graphs
from casmi.molstore import N_ATOM_FEAT
from casmi.training import GradNorms, lr_at, make_optimizers, set_lr_scale

ROOT = Path(__file__).resolve().parents[3]


@dataclass
class PretrainConfig:
    model: InverseConfig = field(default_factory=lambda: InverseConfig(mol_tower="graph", dropout=0.0))
    splits: str = "data/splits"
    run_dir: str = "runs/pretrain/base"
    epochs: float = 4.0
    batch_mols: int = 4096
    graph_row_len: int = 136
    mask_rate: float = 0.4  # share of each molecule's atoms masked, as one connected subgraph
    hide_bonds: bool = True  # bonds touching a masked atom lose their type in the context view
    mol_pred_weight: float = 0.5  # share of the prediction loss on molecules' global tokens
    proj_dim: int = 64
    hidden: int = 1024  # projector and predictor MLP width
    # lambda. SIGReg grows with the sample count (it is the test statistic), so its weight relative to
    # the per-dimension prediction error is about lambda N / 2 per sample set: ~41 for the atom tokens
    # and ~21 for the molecules here, around LeJEPA's 20 (lambda 0.02, N 1024).
    sigreg_weight: float = 0.01
    sigreg_slices: int = 256
    sigreg_atoms: int = 8192  # atom tokens sampled per batch for SIGReg
    val_batches: int = 32  # held-out batches of the pool, for the validation loss
    lr: float = 5e-4
    weight_decay: float = 0.05
    optimizer: str = "normuon"
    muon_lr: float = 0.005
    muon_wd: float = 0.05
    warmup_epochs: float = 0.25
    min_lr_frac: float = 0.05
    max_grad_norm: float = 1.0
    workers: int = 12
    seed: int = 0
    compile_mode: str = "default"
    activation_memory_budget: float = 0.9


@dataclass(frozen=True)
class TowerShape:
    """Static dimensions of a pretraining batch: `mols` molecule slots (the last a dummy that is never
    valid) packed into `graph_rows` token rows of `graph_row_len` (`casmi.molgraph`); `atoms` atom
    tokens sampled for SIGReg."""

    mols: int
    graph_rows: int
    graph_row_len: int
    atoms: int

    def fields(self) -> Fields:
        M, G, GL = self.mols, self.graph_rows, self.graph_row_len
        return {
            "mol_valid": (np.bool_, (M,)),
            "g_feat": (np.uint8, (G * GL, N_ATOM_FEAT)),
            "g_kind": (np.uint8, (G * GL,)),
            "g_mol": (np.int16, (G * GL,)),
            "g_pair": (np.uint8, (G, GL, GL)),
            "g_mol_tok": (np.int32, (M,)),
            "g_tok": (np.int32, (M, TOWER_TOKENS)),
            "g_len": (np.int16, (M,)),
            "g_masked": (np.bool_, (G * GL,)),  # atom tokens hidden in the context view
            "sig_atoms": (np.int32, (self.atoms,)),  # atom tokens sampled for SIGReg
            "sig_mols": (np.int32, (M - 1,)),  # global tokens of the valid molecules
        }

    def layout(self) -> tuple[Layout, int]:
        return layout(self.fields())

    def views(self, buf):
        return views(buf, self.layout()[0])

    def collate(self, graphs: GraphStore, rows: np.ndarray, mask_rate: float, seed: int) -> tuple[torch.Tensor, int]:
        """One flat uint8 batch of the molecules of graph `rows` (into slots 0 .. n - 1), masks and SIGReg
        samples drawn from `seed`, and how many molecules fit no graph row (left out). The SIGReg
        samples are permutations, cycled to their static sizes where there are fewer."""
        assert len(rows) < self.mols, "molecules exceed the batch shape"
        buf = np.zeros(self.layout()[1], np.uint8)
        v = self.views(buf)
        reset_graphs(v, self.mols - 1)
        slots = np.arange(len(rows))
        fit = pack_graphs(graphs, rows, slots, v, pack_first_fit)
        v["mol_valid"][slots[fit]] = True
        data, off = graphs.gather(rows[fit])
        atom_tok = _mask_subgraphs(data, off, v["g_tok"][slots[fit]], mask_rate, seed, v["g_masked"])
        rng = np.random.default_rng(seed)
        v["sig_atoms"][:] = np.resize(rng.permutation(atom_tok), self.atoms)
        v["sig_mols"][:] = np.resize(rng.permutation(v["g_mol_tok"][slots[fit]]), self.mols - 1)
        return torch.from_numpy(buf), int((~fit).sum())


@njit(cache=True)
def _mask_subgraphs(data, off, tok, rate, seed, masked):
    """Marks in `masked` the tokens of a connected subgraph of round(rate * atoms) (at least 1, unless it
    has none) atoms of each gathered molecule i (token of atom a: tok[i, 1 + a]), grown breadth-first
    from a random atom, restarting at a random unvisited atom when a component is exhausted. Returns
    every atom token."""
    np.random.seed(seed)
    n_tok = 0
    for i in range(len(off) - 1):
        n_tok += data[off[i]]
    atom_tok = np.empty(n_tok, np.int64)
    t = 0
    for i in range(len(off) - 1):
        o = off[i]
        n = np.int64(data[o])
        m = np.int64(data[o + 1]) + 256 * np.int64(data[o + 2])
        bd = o + HEADER + n * N_ATOM_FEAT
        deg = np.zeros(n + 1, np.int64)
        for b in range(m):
            deg[data[bd + 2 * b] + 1] += 1
            deg[data[bd + 2 * b + 1] + 1] += 1
        start = np.cumsum(deg)
        nbr = np.empty(2 * m, np.int64)
        fill = start[:-1].copy()
        for b in range(m):
            u, w = data[bd + 2 * b], data[bd + 2 * b + 1]
            nbr[fill[u]] = w
            fill[u] += 1
            nbr[fill[w]] = u
            fill[w] += 1
        k = max(1, round(rate * n)) if n else 0
        seen = np.zeros(n, np.bool_)
        queue = np.empty(n, np.int64)
        head = tail = taken = 0
        while taken < k:
            if head == tail:  # a new component (or the first): a random unvisited atom
                free = np.nonzero(~seen)[0]
                a = free[np.random.randint(len(free))]
                seen[a] = True
                queue[tail] = a
                tail += 1
            a = queue[head]
            head += 1
            masked[tok[i, 1 + a]] = True
            taken += 1
            nb = nbr[start[a] : start[a + 1]].copy()
            np.random.shuffle(nb)
            for w in nb:
                if not seen[w]:
                    seen[w] = True
                    queue[tail] = w
                    tail += 1
        for a in range(n):
            atom_tok[t] = tok[i, 1 + a]
            t += 1
    return atom_tok


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regulariser (LeJEPA): along `slices` random unit directions, the
    Epps-Pulley distance between the empirical characteristic function of the projected samples and
    the standard normal's, by trapezoidal quadrature over t in [0, 3] weighted by exp(-t^2 / 2)
    (the integrand is even in t, so half the range, doubled). Scaled by the sample count, as the test
    statistic is; the mean over slices."""

    def __init__(self, slices: int, knots: int = 17):
        super().__init__()
        self.slices = slices
        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[[0, -1]] = dt
        phi = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("w", w * phi)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z (N, D) float32."""
        a = torch.randn(z.shape[-1], self.slices, device=z.device)
        a = a / a.norm(dim=0)
        x = (z @ a)[..., None] * self.t  # (N, slices, knots)
        err = (x.cos().mean(0) - self.phi).square() + x.sin().mean(0).square()
        return (err @ self.w * z.shape[0]).mean()


# Atom features (`casmi.molstore.atom_features`) from which, with its visible bonds, an atom's bond to a
# masked neighbour could be read: hydrogens, charge, aromaticity, hybridisation, total valence.
BOND_REVEALING = (2, 3, 4, 7, 8)


def context_view(pair: torch.Tensor, masked: torch.Tensor, hide_bonds: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The context view of pair codes `pair` (rows, L, L) under the flat atom-token mask `masked`: its
    pair codes and which atom features (flat tokens, N_ATOM_FEAT) are hidden. Masked atoms hide every
    feature. With `hide_bonds`, bonded pairs (shortest-path distance 1) touching a masked atom take bond
    code 0, a combination no real pair has, so they read as bonded with the type hidden, and their
    unmasked ends hide `BOND_REVEALING`."""
    rows, L, _ = pair.shape
    code = pair.long()
    hide = masked[:, None].expand(-1, N_ATOM_FEAT)
    if not hide_bonds:
        return code, hide
    m = masked.view(rows, L)
    bonded = code // N_BOND_CODES == 1
    edge = ((bonded & m[:, None, :]).any(-1) & ~m).view(-1)
    revealing = torch.tensor([f in BOND_REVEALING for f in range(N_ATOM_FEAT)], device=pair.device)
    hide = hide | (edge[:, None] & revealing)
    return torch.where((m[:, :, None] | m[:, None, :]) & bonded, code - code % N_BOND_CODES, code), hide


def mlp(d_in: int, hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, d_out))


def effective_rank(z: torch.Tensor) -> float:
    """exp of the entropy of the normalised covariance spectrum of z (N, D): D for isotropic samples, 1
    for samples on a line."""
    ev = torch.linalg.eigvalsh(torch.cov(z.double().T)).clamp(min=0)
    p = ev / ev.sum()
    return math.exp(-(p * p.clamp(min=1e-30).log()).sum().item())


class TowerJEPA(nn.Module):
    """The graph tower with the pretraining heads: the hidden-feature vectors, a projector of target states and
    predictors of the projections from context states (atoms, molecules' global tokens)."""

    def __init__(self, cfg: PretrainConfig):
        super().__init__()
        d = cfg.model.graph_d
        self.tower = GraphTower(cfg.model)
        self.unknown = nn.Parameter(torch.randn(N_ATOM_FEAT, d) * 0.02)  # per hidden atom feature
        self.proj = mlp(d, cfg.hidden, cfg.proj_dim)
        self.pred = mlp(d, cfg.hidden, cfg.proj_dim)
        self.pred_mol = mlp(d, cfg.hidden, cfg.proj_dim)
        self.sigreg = SIGReg(cfg.sigreg_slices)
        self.sigreg_weight, self.mol_pred_weight, self.hide_bonds = cfg.sigreg_weight, cfg.mol_pred_weight, cfg.hide_bonds

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The loss, its parts (STATS) and the projections SIGReg saw (atom tokens, molecules)."""
        valid = batch["mol_valid"]
        masked = batch["g_masked"]
        target, _ = self.tower.tokens(batch, len(valid), fingerprint=False)
        pair, hide = context_view(batch["g_pair"], masked, self.hide_bonds)
        context, context_mols = self.tower.tokens(batch | {"g_pair": pair}, len(valid), fingerprint=False, hide=hide,
                                                  unknown=self.unknown)
        z, p = self.proj(target).float(), self.pred(context).float()
        w = masked.float() / masked.sum().clamp(min=1)
        pred_atoms = (w * (p - z).square().mean(-1)).sum()
        p_mols, z_mol_tok = self.pred_mol(context_mols).float(), z[batch["g_mol_tok"].long()]
        w_mols = valid.float() / valid.sum().clamp(min=1)
        pred_mols = (w_mols * (p_mols - z_mol_tok).square().mean(-1)).sum()
        pred = (1 - self.mol_pred_weight) * pred_atoms + self.mol_pred_weight * pred_mols
        z_atoms, z_mols = z[batch["sig_atoms"].long()], z[batch["sig_mols"].long()]
        sig_atoms, sig_mols = self.sigreg(z_atoms), self.sigreg(z_mols)
        lam = self.sigreg_weight
        loss = (1 - lam) * pred + lam * (sig_atoms + sig_mols) / 2
        return loss, torch.stack([loss, pred_atoms, pred_mols, sig_atoms, sig_mols]), z_atoms, z_mols


STATS = ["loss", "pred_atoms", "pred_mols", "sigreg_atoms", "sigreg_mols"]


def pretrain_pool(mols: MoleculeData, held_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(source, row) of every metric key with a graph that is not a held-out structure's: corpus
    structures outside `held_out`, then decoys of every kind kept from training (`decoy_ok`,
    `foreign_ok`, `hard_ok`), the first row of each key (the decoy tables repeat corpus structures and
    one another)."""
    owner = mols.usable[OWNER].copy()
    owner[held_out] = False
    parts = [(OWNER, owner), (DECOY, mols.decoy_ok), (FOREIGN, mols.foreign_ok), (HARD, mols.hard_ok)]
    src = np.concatenate([np.full(int(ok.sum()), k) for k, ok in parts])
    rows = np.concatenate([np.nonzero(ok)[0] for _, ok in parts]).astype(np.int64)
    _, first = np.unique(np.concatenate([mols.hashes[k][ok] for k, ok in parts]), return_index=True)
    first.sort()
    return src[first], rows[first]


class PretrainBatches(IterableDataset):
    """Pretraining molecules (graph rows), shuffled each epoch into batches of `batch_mols`; batch b of
    epoch e and its masks come from the stream (seed, e, b), whatever the worker count. Iterating yields
    `steps` batches, epoch after epoch (one loader, its workers alive for the whole run). The first
    `val_batches` batches' worth of a fixed shuffle are held out for validation: one pass, in a fixed
    order (epoch -1)."""

    def __init__(self, graph_rows: np.ndarray, cfg: PretrainConfig, train: bool):
        perm = np.random.default_rng((cfg.seed, 1 << 20)).permutation(len(graph_rows))
        n_val = cfg.val_batches * cfg.batch_mols
        self.rows = graph_rows[perm[n_val:] if train else perm[:n_val]]
        self.cfg, self.train = cfg, train
        self.graphs: GraphStore | None = None
        self.shape: TowerShape | None = None
        self.steps = len(self)
        self._order: tuple[int, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.rows) // self.cfg.batch_mols

    def order(self, epoch: int) -> np.ndarray:
        if self._order is None or self._order[0] != epoch:
            order = (np.random.default_rng((self.cfg.seed, epoch)).permutation(len(self.rows)) if self.train
                     else np.arange(len(self.rows)))
            self._order = (epoch, order)
        return self._order[1]

    def plan(self, g: int) -> tuple[np.ndarray, int]:
        """Rows and mask seed of the `g`-th batch of the stream."""
        epoch, b = divmod(g, len(self)) if self.train else (-1, g)
        B = self.cfg.batch_mols
        seed = hash((self.cfg.seed, epoch, b)) & 0x7FFFFFFF
        return self.rows[self.order(epoch)[b * B : (b + 1) * B]], seed

    def build(self, g: int) -> tuple[torch.Tensor, int]:
        rows, seed = self.plan(g)
        return self.shape.collate(self.graphs, rows, self.cfg.mask_rate, seed)

    def __iter__(self):
        info = get_worker_info()
        for g in range(self.steps if self.train else len(self)):
            if info is None or g % info.num_workers == info.id:
                buf, dropped = self.build(g)
                yield {"buf": buf, "dropped": dropped}


def fit_shape(ds: PretrainBatches, n: int = 64) -> TowerShape:
    """Graph rows the fullest of the first `n` batches of epoch 0 needs, plus 3 % (molecules of a batch
    that still fit none are left out, and counted)."""
    cfg = ds.cfg
    graph_rows = 0
    for b in range(min(n, len(ds))):
        sizes = ds.graphs.atoms(ds.plan(b)[0]) + 1
        graph_rows = max(graph_rows, int(pack_first_fit(sizes, cfg.graph_row_len, len(sizes))[0].max()) + 1)
    return TowerShape(mols=cfg.batch_mols + 1, graph_rows=graph_rows + -(-graph_rows * 3 // 100),
                      graph_row_len=cfg.graph_row_len, atoms=cfg.sigreg_atoms)


class PretrainStep(GraphedStep):
    """One optimisation step on a batch buffer (after `warmup` eager steps, a CUDA graph replay); sums
    the loss parts (STATS) and steps into `totals`."""

    def __init__(self, model: TowerJEPA, fwd, opts: list[torch.optim.Optimizer], batch: StaticBatch,
                 max_grad_norm: float, warmup: int = 3):
        super().__init__(batch, warmup)
        self.model, self.fwd, self.opts, self.max_grad_norm = model, fwd, opts, max_grad_norm
        self.params = list(model.parameters())
        device = self.params[0].device
        self.grad_norms = GradNorms(model.tower)
        self.diag_names = self.grad_norms.names
        self.diag = torch.zeros(len(self.diag_names), device=device)
        self.grad_norm = torch.zeros((), device=device)
        self.totals = torch.zeros(len(STATS) + 1, device=device, dtype=torch.float64)

    def _prepare(self) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, stats, _, _ = self.fwd(self.batch.views)
        loss.backward()
        with torch.no_grad():
            self.diag.copy_(torch.stack(self.grad_norms()))
            self.grad_norm.copy_(torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm, foreach=True))
            for opt in self.opts:
                opt.step()
            self.totals += torch.cat([stats.detach(), stats.new_ones(1)]).double()


@torch.no_grad()
def validate(fwd, model: TowerJEPA, ds: PretrainBatches, batch: StaticBatch, seed: int) -> dict[str, float]:
    """Mean loss parts over the validation batches (eval mode, fixed SIGReg directions) and the
    effective rank of the projections SIGReg sees."""
    model.eval()
    device = batch.buf.device
    totals = torch.zeros(len(STATS), device=device, dtype=torch.float64)
    atoms, mols = [], []
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed)
        for b in range(len(ds)):
            batch.load(ds.build(b)[0].to(device))
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                _, stats, z_atoms, z_mols = fwd(batch.views)
            totals += stats.double()
            atoms.append(z_atoms.clone())
            mols.append(z_mols.clone())
    model.train()
    metrics = {f"val_{k}": v / len(ds) for k, v in zip(STATS, totals.tolist(), strict=True)}
    return metrics | {"val_rank_atoms": effective_rank(torch.cat(atoms)), "val_rank_mols": effective_rank(torch.cat(mols))}


def kept_from(cfg: PretrainConfig, structures: Path = STRUCTURES) -> dict:
    """The split binding of a pretraining run of `cfg` (`casmi.holdout`): its decoys are drawn under
    MoleculeData's held-out-key masks, and it picks its weights on held-out batches of its own pool."""
    return split_binding(ROOT / cfg.splits, structures=structures)


def tower_record(model: TowerJEPA, cfg: PretrainConfig, binding: dict, step: int, metrics: dict[str, float]) -> dict:
    """A pretraining checkpoint. The tower initialises fine-tuning (`casmi.inverse.train.init_graph_tower`, which
    checks `split_binding`); the whole model (heads, hidden-feature vectors) is kept for inspection."""
    return {"tower": model.tower.state_dict(), "jepa": model.state_dict(), "config": asdict(cfg),
            "split_binding": binding, "step": step, "metrics": metrics}


def main(argv: list[str] | None = None) -> None:
    cfg = parse_config(PretrainConfig(), argv)
    assert cfg.model.mol_tower == "graph", "pretraining is for the graph tower"
    use_expandable_segments()
    torch._functorch.config.activation_memory_budget = cfg.activation_memory_budget
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    run = ROOT / cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)

    held_out = np.load(ROOT / cfg.splits / "train_excluded_mols.npy")
    mols = MoleculeData(held_out, graphs=True)
    src, rows = pretrain_pool(mols, held_out)
    graph_rows = np.concatenate([mols.graph_rows[k][rows[src == k]] for k in (OWNER, DECOY, FOREIGN, HARD)])
    ds = PretrainBatches(graph_rows, cfg, train=True)
    val = PretrainBatches(graph_rows, cfg, train=False)
    ds.graphs = val.graphs = mols.graphs
    shape = ds.shape = val.shape = fit_shape(ds)
    (run / "config.json").write_text(json.dumps(asdict(cfg) | {"shape": asdict(shape)}, indent=2))
    steps_per_epoch = len(ds)
    total = int(cfg.epochs * steps_per_epoch)
    warmup = max(1, round(cfg.warmup_epochs * steps_per_epoch))
    print(f"pool {len(src)} structures ({np.bincount(src, minlength=3).tolist()} corpus/decoy/near-mass); "
          f"{steps_per_epoch} steps/epoch, {total} total; {shape}", flush=True)

    model = TowerJEPA(cfg).to(device)
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    fwd = compile_static(model, cfg.compile_mode)
    batch = StaticBatch(shape, device)
    step_fn = PretrainStep(model, fwd, opts, batch, cfg.max_grad_norm)
    writer = SummaryWriter(run / "tb")
    print(f"{sum(p.numel() for p in model.tower.parameters()) / 1e6:.2f}M tower parameters", flush=True)

    binding = kept_from(cfg)

    def save(name: str, metrics: dict[str, float]) -> None:
        save_atomic(tower_record(model, cfg, binding, step, metrics), run / name)

    ds.steps = total
    loader = DataLoader(ds, batch_size=None, num_workers=cfg.workers, pin_memory=True, prefetch_factor=4)
    step, best, dropped = 0, math.inf, 0
    t0, s0 = time.time(), 0  # throughput window: time and step at its start (validation excluded)
    for item in loader:
        set_lr_scale(opts, lr_at(step, total, warmup, cfg) / cfg.lr)
        step_fn(item["buf"])
        dropped += item["dropped"]
        step += 1
        if step % 100 == 0:
            rate = (step - s0) / (time.time() - t0)
            *totals, n = step_fn.totals.tolist()
            step_fn.totals.zero_()
            for name, v in zip(STATS, totals, strict=True):
                writer.add_scalar(f"train/{name}", v / n, step)
            writer.add_scalar("train/grad_norm", step_fn.grad_norm.item(), step)
            writer.add_scalar("train/dropped_mols", dropped, step)
            for name, v in zip(step_fn.diag_names, step_fn.diag.tolist(), strict=True):
                writer.add_scalar(name, v, step)
            writer.add_scalar("perf/steps_per_s", rate, step)
            if step % 1000 == 0:
                print(f"step {step} " + " ".join(f"{k} {v / n:.4f}" for k, v in zip(STATS, totals, strict=True))
                      + f" dropped {dropped} {rate:.1f} steps/s", flush=True)
            t0, s0 = time.time(), step
        if step % steps_per_epoch == 0 or step == total:
            metrics = validate(fwd, model, val, batch, cfg.seed)
            for k, v in metrics.items():
                writer.add_scalar(f"val/{k}", v, step)
            writer.flush()
            print(f"eval step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
            save("last.pt", metrics)
            if metrics["val_loss"] < best:
                best = metrics["val_loss"]
                save("best.pt", metrics)
            t0, s0 = time.time(), step
    assert step == total, f"the loader ended at step {step} of {total}"
    print(f"done step {step}, best val_loss {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
