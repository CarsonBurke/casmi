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

from casmi.nn.batchbuf import Fields, Layout, layout, views
from casmi.nn.checkpoint import save_atomic
from casmi.core.config import parse_config
from casmi.nn.cuda_graph import GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.models.forward.data import N_BOND_CODES
from casmi.core.holdout import STRUCTURES, split_binding
from casmi.models.inverse.data import pack_first_fit
from casmi.models.inverse.model import TOWER_TOKENS, GraphTower, InverseConfig, hidden_matrices
from casmi.models.inverse.objectives import SIGReg
from casmi.models.inverse.train import DECOY, FOREIGN, HARD, OWNER, MoleculeData
from casmi.core.molgraph import HEADER, GraphStore, graph_fields, graph_pairs, pack_graphs, reset_graphs
from casmi.core.molstore import N_ATOM_FEAT
from casmi.nn.tb import SummaryWriter
from casmi.nn.training import GradNorms, lr_at, make_optimizers, set_lr_scale

ROOT = Path(__file__).resolve().parents[4]


@dataclass
class PretrainConfig:
    model: InverseConfig = field(default_factory=lambda: InverseConfig(mol_tower="graph", dropout=0.0))
    splits: str = "data/splits"
    run_dir: str = "runs/pretrain/base"
    epochs: float = 4.0
    batch_mols: int = 4096
    graph_row_len: int = 136
    mask_rate: float = 0.4
    hide_bonds: bool = True
    mol_pred_weight: float = 0.5
    proj_dim: int = 64
    hidden: int = 1024
    sigreg_weight: float = 0.01
    sigreg_slices: int = 256
    sigreg_atoms: int = 8192
    val_batches: int = 32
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
    mols: int
    graph_rows: int
    graph_row_len: int
    atoms: int

    def fields(self) -> Fields:
        M, G, GL = self.mols, self.graph_rows, self.graph_row_len
        return {
            "mol_valid": (np.bool_, (M,)),
            **graph_fields(G, GL, M, TOWER_TOKENS),
            "g_masked": (np.bool_, (G * GL,)),
            "sig_atoms": (np.int32, (self.atoms,)),
            "sig_mols": (np.int32, (M - 1,)),
        }

    def layout(self) -> tuple[Layout, int]:
        return layout(self.fields())

    def views(self, buf):
        return views(buf, self.layout()[0])

    def collate(self, graphs: GraphStore, rows: np.ndarray, mask_rate: float, seed: int) -> tuple[torch.Tensor, int]:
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
            if head == tail:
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


BOND_REVEALING = (2, 3, 4, 7, 8)


def context_view(pair: torch.Tensor, masked: torch.Tensor, hide_bonds: bool) -> tuple[torch.Tensor, torch.Tensor]:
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
    ev = torch.linalg.eigvalsh(torch.cov(z.double().T)).clamp(min=0)
    p = ev / ev.sum()
    return math.exp(-(p * p.clamp(min=1e-30).log()).sum().item())


class TowerJEPA(nn.Module):
    def __init__(self, cfg: PretrainConfig):
        super().__init__()
        d = cfg.model.graph_d
        self.tower = GraphTower(cfg.model)
        self.unknown = nn.Parameter(torch.randn(N_ATOM_FEAT, d) * 0.02)
        self.proj = mlp(d, cfg.hidden, cfg.proj_dim)
        self.pred = mlp(d, cfg.hidden, cfg.proj_dim)
        self.pred_mol = mlp(d, cfg.hidden, cfg.proj_dim)
        self.sigreg = SIGReg(cfg.sigreg_slices)
        self.sigreg_weight, self.mol_pred_weight, self.hide_bonds = cfg.sigreg_weight, cfg.mol_pred_weight, cfg.hide_bonds

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = batch["mol_valid"]
        masked = batch["g_masked"]
        pair = graph_pairs(batch)
        target, _ = self.tower.tokens(batch, len(valid), fingerprint=False, pair=pair)
        context_pair, hide = context_view(pair, masked, self.hide_bonds)
        context, context_mols = self.tower.tokens(batch, len(valid), fingerprint=False, hide=hide,
                                                  unknown=self.unknown, pair=context_pair)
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
    owner = mols.usable[OWNER].copy()
    owner[held_out] = False
    parts = [(OWNER, owner), (DECOY, mols.decoy_ok), (FOREIGN, mols.foreign_ok), (HARD, mols.hard_ok)]
    src = np.concatenate([np.full(int(ok.sum()), k) for k, ok in parts])
    rows = np.concatenate([np.nonzero(ok)[0] for _, ok in parts]).astype(np.int64)
    _, first = np.unique(np.concatenate([mols.hashes[k][ok] for k, ok in parts]), return_index=True)
    first.sort()
    return src[first], rows[first]


class PretrainBatches(IterableDataset):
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
    cfg = ds.cfg
    graph_rows = 0
    for b in range(min(n, len(ds))):
        sizes = ds.graphs.atoms(ds.plan(b)[0]) + 1
        graph_rows = max(graph_rows, int(pack_first_fit(sizes, cfg.graph_row_len, len(sizes))[0].max()) + 1)
    return TowerShape(mols=cfg.batch_mols + 1, graph_rows=graph_rows + -(-graph_rows * 3 // 100),
                      graph_row_len=cfg.graph_row_len, atoms=cfg.sigreg_atoms)


class PretrainStep(GraphedStep):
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
    return split_binding(ROOT / cfg.splits, structures=structures)


def tower_record(model: TowerJEPA, cfg: PretrainConfig, binding: dict, step: int, metrics: dict[str, float]) -> dict:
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
    t0, s0 = time.time(), 0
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
