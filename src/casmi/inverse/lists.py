"""Same-formula list objective of the inverse model (`casmi.inverse.train`, `objective="lists"`).

A test query is decided among a few hundred candidates of its formula, most of them generated near-isomers, by
the retrieval score plus the cross head. The contrastive objective trains each spectrum against random
same-formula decoys inside a batch of mostly other formulas; this one trains the decision itself. Each batch
holds `list_groups` formula groups. A group is an anchor training structure, sampled with a novelty-balanced
weight, and up to `group_spectra - 1` other training structures of its formula, with up to `group_spectra`
spectra between them. The group shares one list of `list_size` molecules: its own structures, then same-formula
rivals of the kinds a test shortlist holds:

  mined     the current model's top-ranked rivals of each group structure (`mine_rivals`, re-mined every
            `refresh_steps` steps: ANCE), a `list_hard` share of the rival slots;
  generated the candidate generator's same-formula near-isomers of the group's structures (`casmi.data.generated`),
            a `list_generated` share of the rest;
  database  the rest: their hard isomers (`casmi.data.hard`), same-formula rows of the mined decoy table
            (`casmi.data.mined`), formula decoys and other training structures of the formula.

Every spectrum ranks its own structure against the whole list, the other group structures included. Those are
training structures as near to the rest of training as the truth, so being a familiar structure earns nothing.
The loss is the list cross-entropy of the joint score (retrieval + cross head, what serving ranks by), plus
those of each part alone (`list_inv_weight`, `list_cross_weight`), plus the in-batch retrieval cross-entropy
against every molecule of the batch (`batch_weight`), which keeps the embedding a retrieval embedding across
formulas. Shared lists (`InverseShape.pairs`) encode each molecule once for the group's spectra.

Rivals are never held-out structures: every source passes `MoleculeData`'s training masks (held-out metric keys and,
with a manifest, its audited exclusion masks), and other training structures are training structures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from casmi.cuda_graph import compiled
from casmi.device import cuda_autocast
from casmi.input_digest import plan_key
from casmi.inverse.data import InverseShape, MolBatch, pack_first_fit, pack_spectra, spectrum_sizes
from casmi.inverse.novelty import novelty_bin
from casmi.inverse.train import DECOY, GENERATED, HARD, MINED, OWNER, InverseTrainConfig, MoleculeData
from casmi.spectra import MAX_CE_VALUES, SpectrumStore

# Rival kinds sampled into a list, in the order their slots are filled.
ANCE, GENERATOR, DATABASE = 0, 1, 2
# Mining pool per structure: at most this many rivals of each kind, scored by the current model.
MINE_POOL = {GENERATED: 32, MINED: 16, HARD: 8, DECOY: 16, OWNER: 16}
STATS = ["loss", "list_loss", "list_acc", "list_inv_loss", "list_cross_loss", "batch_loss", "list_len"]


def anchor_weights(mol_ids: np.ndarray, cfg: InverseTrainConfig, downsampled: np.ndarray, root: Path) -> np.ndarray:
    """Each training structure's chance of anchoring a group: (1 - b) uniform plus b uniform over the novelty
    bin of its training proximity (`casmi.inverse.novelty`), b = `novelty_balance`, times `e180_share` for the
    structures with enveda-180 spectra alone."""
    w = np.ones(len(mol_ids))
    if cfg.novelty_balance:
        table = pl.read_parquet(root / cfg.novelty, columns=["mol_id", "maxsim_train"])
        maxsim = np.full(int(table["mol_id"].max()) + 1, np.nan)
        maxsim[table["mol_id"].to_numpy()] = table["maxsim_train"].to_numpy()
        bins = novelty_bin(maxsim[mol_ids])
        assert not np.isnan(maxsim[mol_ids]).any(), f"{cfg.novelty} lacks training structures"
        counts = np.bincount(bins)
        w = (1 - cfg.novelty_balance) / len(mol_ids) + cfg.novelty_balance / ((counts > 0).sum() * counts[bins])
    w = w * np.where(np.isin(mol_ids, downsampled), cfg.e180_share, 1.0)
    return w / w.sum()


class Rivals:
    """Each training structure's mined rivals, best first: rows `lo[m]:hi[m]` of (`src`, `row`)."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, src: np.ndarray, row: np.ndarray, step: int):
        self.lo, self.hi, self.src, self.row, self.step = lo, hi, src, row, step

    def of(self, m: int) -> tuple[np.ndarray, np.ndarray]:
        return self.src[self.lo[m] : self.hi[m]], self.row[self.lo[m] : self.hi[m]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp.npz")
        np.savez(temporary, lo=self.lo, hi=self.hi, src=self.src, row=self.row, step=self.step)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> Rivals:
        z = np.load(path)
        return cls(z["lo"], z["hi"], z["src"], z["row"], int(z["step"]))

    @staticmethod
    def path(run: Path, attempt: str, step: int) -> Path:
        """A round of one attempt of the run (a fresh start is a new attempt, which never reads another's rounds:
        they may have been mined under other exclusions or by other weights)."""
        return run / "rivals" / attempt / f"round_{step:07d}.npz"

    @classmethod
    def latest(cls, run: Path, attempt: str, step: int) -> Rivals | None:
        """The attempt's last round mined at or before `step`."""
        rounds = sorted(p for p in (run / "rivals" / attempt).glob("round_*.npz") if int(p.stem.split("_")[1]) <= step)
        return cls.load(rounds[-1]) if rounds else None


class _Draw:
    """Rivals of one kind drawn without replacement in a random order, skipping metric keys already listed."""

    def __init__(self, src: np.ndarray, row: np.ndarray, order: np.ndarray, hashes: list[int]):
        self.src, self.row, self.order, self.hashes = src, row, order, hashes
        self.cursor, self.picked = 0, []

    def take(self, n: int, taken: set[int]) -> None:
        while n > 0 and self.cursor < len(self.order):
            i = self.order[self.cursor]
            self.cursor += 1
            if self.hashes[i] not in taken:
                taken.add(self.hashes[i])
                self.picked.append((int(self.src[i]), int(self.row[i])))
                n -= 1


class ListBatches(IterableDataset):
    """Batches of `list_groups` formula groups with their shared rival lists (module docstring). Every batch draws
    from its own random stream (seed, epoch, 1 + index), so loader workers build only their own batches, and the
    training loop sets `epoch`, `skip` and `stop` (batches already consumed and the bound, for exact resumption),
    `shape` and `rivals` (the latest mined round)."""

    def __init__(self, groups: dict[int, np.ndarray], mols: MoleculeData, spectra: SpectrumStore,
                 cfg: InverseTrainConfig, seed: int, weights: np.ndarray):
        self.mol_ids = np.array(sorted(groups))
        self.weights = weights
        self.groups, self.mols, self.spectra, self.cfg, self.seed = groups, mols, spectra, cfg, seed
        # Training structures by formula: members of class k are by_class[class_lo[k]:class_hi[k]].
        _, cls = np.unique(mols.formula[self.mol_ids], axis=0, return_inverse=True)
        order = np.argsort(cls, kind="stable")
        self.by_class = self.mol_ids[order]
        counts = np.bincount(cls)
        self.class_hi = np.cumsum(counts)
        self.class_lo = self.class_hi - counts
        self.class_of = np.full(len(mols.formula), -1, np.int64)
        self.class_of[self.mol_ids] = cls
        self.shape: InverseShape | None = None
        self.rivals: Rivals | None = None
        self.epoch = 0
        self.skip = 0
        self.stop: int | None = None
        self._order: tuple[int, np.ndarray] | None = None

    def __len__(self) -> int:
        """Batches per epoch: as many anchors as training structures."""
        return len(self.mol_ids) // self.cfg.list_groups

    def order(self) -> np.ndarray:
        """The epoch's anchors, drawn independently by their weights."""
        if self._order is None or self._order[0] != self.epoch:
            rng = np.random.default_rng((self.seed, self.epoch))
            self._order = (self.epoch, rng.choice(self.mol_ids, len(self) * self.cfg.list_groups, p=self.weights))
        return self._order[1]

    def classmates(self, m: int) -> np.ndarray:
        k = self.class_of[m]
        return self.by_class[self.class_lo[k] : self.class_hi[k]]

    def trainable(self, src: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Whether molecules (source, row) may be trained as negatives now: training structures, decoys passing the
        training masks (mined rounds are filtered again, whatever masks they were mined under)."""
        out = np.zeros(len(src), bool)
        for k in np.unique(src).tolist():
            mask = src == k
            out[mask] = self.class_of[rows[mask]] >= 0 if k == OWNER else self.mols.ok[k][rows[mask]]
        return out

    def _hash(self, src: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return self.mols._per_source(self.mols.hashes, src, rows)

    def rival_pools(self, members: list[int], anchor: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """(source, row) of each kind of rival of a group (ANCE, GENERATOR, DATABASE), before deduplication."""
        mols, empty = self.mols, np.zeros(0, np.int64)

        def pool(parts: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
            parts = [(s, r) for s, r in parts if len(r)]
            if not parts:
                return empty, empty
            return np.concatenate([np.full(len(r), s) for s, r in parts]), np.concatenate([r for _, r in parts])

        ance = [self.rivals.of(m) for m in members] if self.rivals is not None else []
        ance = (np.concatenate([s for s, _ in ance]).astype(np.int64), np.concatenate([r for _, r in ance])) if ance \
            else (empty, empty)
        ance = tuple(x[self.trainable(*ance)] for x in ance)
        generated = pool([(GENERATED, mols.owned_rows(GENERATED, m, same_formula=True)) for m in members])
        database = pool([*((HARD, mols.hard_rows(m)) for m in members),
                         *((MINED, mols.owned_rows(MINED, m, same_formula=True)) for m in members),
                         (DECOY, mols.decoy_rows(anchor)), (OWNER, self.classmates(anchor))])
        return [ance, generated, database]

    def plan(self, b: int) -> dict:
        """Batch `b` of the current epoch: its spectra, molecules (source, row, slot) and lists."""
        cfg, mols = self.cfg, self.mols
        A, G, C = cfg.list_groups, cfg.group_spectra, cfg.list_size
        anchors = self.order()[b * A : (b + 1) * A]
        rng = np.random.default_rng((self.seed, self.epoch, 1 + b))
        spec, target, pair_pos, pair_mol, group_of = [], [], [], [], []
        src, rows, slots = [], [], []
        for a, anchor in enumerate(anchors.tolist()):
            members, taken = [anchor], {int(mols.hashes[OWNER][anchor])}
            for m in rng.permutation(self.classmates(anchor)).tolist():
                if len(members) == G:
                    break
                if int(mols.hashes[OWNER][m]) not in taken:
                    members.append(m)
                    taken.add(int(mols.hashes[OWNER][m]))
            # A spectrum of each member, then more of theirs up to G.
            chosen = [(j, int(rng.choice(self.groups[m]))) for j, m in enumerate(members)]
            rest = [(j, s) for j, m in enumerate(members) for s in self.groups[m].tolist() if (j, s) not in chosen]
            for k in rng.permutation(len(rest))[: G - len(chosen)].tolist():
                chosen.append(rest[k])
            # Rivals: each kind's share of the slots left, then any shortfall from the others.
            R = C - len(members)
            pools = self.rival_pools(members, anchor)
            n_ance = round(cfg.list_hard * R) if len(pools[ANCE][0]) else 0
            n_gen = round(cfg.list_generated * (R - n_ance))
            want = [n_ance, n_gen, R - n_ance - n_gen]
            draws = [_Draw(*p, rng.permutation(len(p[0])), self._hash(*p).tolist()) for p in pools]
            for kind in (ANCE, GENERATOR, DATABASE):
                draws[kind].take(want[kind], taken)
            for kind in (DATABASE, GENERATOR, ANCE):
                draws[kind].take(R - sum(len(d.picked) for d in draws), taken)
            listed = [(OWNER, m) for m in members] + [x for d in draws for x in d.picked]
            for c, (s, r) in enumerate(listed):
                src.append(s)
                rows.append(r)
                slots.append(a * C + c)
            mol_slots = np.full(C, -1, np.int64)
            mol_slots[: len(listed)] = a * C + np.arange(len(listed))
            for j, s in chosen:
                spec.append(s)
                target.append(int(mols.hashes[OWNER][members[j]]))
                pair_pos.append(j)
                pair_mol.append(mol_slots)
                group_of.append(anchor)
        return {"spec": spec, "target": np.array(target, np.int64), "pair_pos": np.array(pair_pos, np.int64),
                "pair_mol": np.array(pair_mol, np.int64), "anchor": np.array(group_of, np.int64),
                "src": np.array(src, np.int64), "rows": np.array(rows, np.int64), "slots": np.array(slots, np.int64)}

    def plan_key(self, b: int, plan: dict) -> bytes:
        """Batch `b`'s sampling decisions (its `plan`'s arrays) for the run's input proof (`casmi.input_digest`)."""
        return plan_key(self.epoch, b, (np.asarray(plan[k]) for k in sorted(plan)))

    def build(self, plan: dict) -> torch.Tensor:
        mols, shape = self.mols, self.shape
        src, rows, slots = plan["src"], plan["rows"], plan["slots"]
        # Beyond the entry capacity (rare): fewer rivals, the group structures (each list's first slots) first.
        own = np.isin(slots, plan["pair_mol"][np.arange(len(plan["spec"])), plan["pair_pos"]])
        order = np.argsort(~own, kind="stable")
        fit = np.cumsum(mols.fp_lengths(src[order], rows[order])) <= shape.entries
        keep = np.sort(order[fit])
        formulas = np.repeat(mols.formula[plan["anchor"]][:, None], shape.pairs, 1)
        buf, _ = shape.collate(self.spectra, plan["spec"], mols.batch(src[keep], rows[keep], slots[keep]),
                               target_hash=plan["target"], formulas=formulas, pair_mol=plan["pair_mol"],
                               pair_pos=plan["pair_pos"])
        return buf

    def __iter__(self):
        info = get_worker_info()
        for b in range(self.skip, len(self) if self.stop is None else self.stop):
            if info is None or (b - self.skip) % info.num_workers == info.id:
                plan = self.plan(b)
                yield {"index": b, "buf": self.build(plan), "key": self.plan_key(b, plan)}


def fit_list_capacity(ds: ListBatches, n: int = 256) -> tuple[int, int, int]:
    """Batch capacity from the first `n` batches of epoch 0 without mined rivals (deterministic, so a resumed run
    gets the same shape): fingerprint entries (the `entry_quantile`, rounded up to 1024), spectrum rows and graph
    rows (with a 3 % margin), as `casmi.inverse.train.fit_capacity`."""
    cfg, mols = ds.cfg, ds.mols
    epoch, rivals, ds.epoch, ds.rivals = ds.epoch, ds.rivals, 0, None
    plans = [ds.plan(b) for b in range(min(n, len(ds)))]
    ds.epoch, ds.rivals = epoch, rivals
    entries = np.quantile([mols.fp_lengths(p["src"], p["rows"]).sum() for p in plans], cfg.entry_quantile)
    rows_needed = graph_rows = 0
    for p in plans:
        sizes = spectrum_sizes(ds.spectra, np.asarray(p["spec"]), cfg.max_peaks)
        rows_needed = max(rows_needed, int(pack_first_fit(sizes, cfg.row_len, len(sizes))[0].max()) + 1)
        atoms = mols.atoms(p["src"], p["rows"])
        graph_rows = max(graph_rows, int(pack_first_fit(atoms + 1, cfg.graph_row_len, len(atoms))[0].max()) + 1)
    return -(-int(np.ceil(entries)) // 1024) * 1024, rows_needed, graph_rows + -(-graph_rows * 3 // 100)


def list_shape(cfg: InverseTrainConfig, entries: int, rows: int, graph_rows: int) -> InverseShape:
    """`list_groups` lists of `list_size` molecule slots (+ the dummy), `batch_mols` spectra."""
    return InverseShape(spectra=cfg.batch_mols, rows=rows, row_len=cfg.row_len, peaks=cfg.max_peaks,
                        mols=cfg.list_groups * cfg.list_size + 1, entries=entries, ce_values=MAX_CE_VALUES,
                        graph_rows=graph_rows, graph_row_len=cfg.graph_row_len,
                        cross_peaks=cfg.model.cross_peaks if cfg.model.cross_layers else 0,
                        fragment_cuts=cfg.model.fragment_cuts, fragment_alternatives=cfg.model.fragment_alternatives,
                        pairs=cfg.list_size)


def list_loss(out: dict[str, torch.Tensor], scale: torch.Tensor, batch: dict[str, torch.Tensor], inv_weight: float,
              cross_weight: float, batch_weight: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The loss and its parts (`STATS`, averaged over counted spectra).

    List: cross-entropy of each spectrum's own structure (`pair_pos`) among its list's valid molecules not sharing
    its metric key, by the joint score (retrieval + cross head), plus `inv_weight` times that by the retrieval
    score alone and `cross_weight` times that by the cross head alone. Batch: `batch_weight` times the retrieval
    cross-entropy against every valid molecule of the batch not sharing its key. A spectrum counts when it and its
    structure are valid and its list holds a rival. Logits are float32 (as `contrastive_loss`)."""
    spec, mol = out["spec"], out["mol"]
    pair_mol, pos = batch["pair_mol"].long(), batch["pair_pos"].long()
    S, C = pair_mol.shape
    valid, mol_hash, target_hash = batch["mol_valid"], batch["mol_hash"], batch["target_hash"]
    with torch.autocast("cuda", enabled=False):
        full = scale * spec.float() @ mol.float().T  # (S, M)
    inv = full.gather(1, pair_mol)  # (S, C)
    own = torch.arange(C, device=spec.device)[None, :] == pos[:, None]
    exclude = (~valid[pair_mol] | (mol_hash[pair_mol] == target_hash[:, None])) & ~own
    target_slot = pair_mol.gather(1, pos[:, None]).squeeze(1)
    counted = batch["spec_valid"] & valid[target_slot] & ((~exclude).sum(1) > 1)
    w = counted.float() / counted.sum().clamp(min=1)

    def ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (w * torch.where(counted, F.cross_entropy(logits, target, reduction="none"), 0.0)).sum()

    cross = out["cross"].float() if "cross" in out else torch.zeros_like(inv)
    joint = (inv + cross).masked_fill(exclude, -torch.inf)
    list_ce = ce(joint, pos)
    inv_ce = ce(inv.masked_fill(exclude, -torch.inf), pos)
    cross_ce = ce(cross.masked_fill(exclude, -torch.inf), pos) if "cross" in out else torch.zeros_like(list_ce)
    positive = torch.arange(full.shape[1], device=spec.device)[None, :] == target_slot[:, None]
    full_exclude = ((mol_hash[None, :] == target_hash[:, None]) | ~valid[None, :]) & ~positive
    batch_ce = ce(full.masked_fill(full_exclude, -torch.inf), target_slot)
    loss = list_ce + inv_weight * inv_ce + cross_weight * cross_ce + batch_weight * batch_ce
    acc = (w * (joint.argmax(1) == pos)).sum()
    length = (w * (~exclude).sum(1)).sum()
    return loss, torch.stack([loss, list_ce, acc, inv_ce, cross_ce, batch_ce, length])


class _MiningBlocks(Dataset):
    """Training structures in blocks (formula order, so formula decoys and classmates are shared within a block),
    each with its mining pool (`MINE_POOL`) and the pool's distinct molecules collated into molecule-only batches."""

    def __init__(self, ds: ListBatches, shape: InverseShape, block: int, seed: int):
        self.ds, self.shape, self.seed = ds, shape, seed
        self.owners = ds.by_class
        self.blocks = [(a, min(a + block, len(self.owners))) for a in range(0, len(self.owners), block)]

    def __len__(self) -> int:
        return len(self.blocks)

    def pool(self, m: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        mols, ds = self.ds.mols, self.ds
        parts = [(GENERATED, mols.owned_rows(GENERATED, m, same_formula=True)),
                 (MINED, mols.owned_rows(MINED, m, same_formula=True)[: MINE_POOL[MINED]]),
                 (HARD, mols.hard_rows(m)[: MINE_POOL[HARD]]), (DECOY, mols.decoy_rows(m))]
        mates = ds.classmates(m)
        parts.append((OWNER, mates[mols.hashes[OWNER][mates] != mols.hashes[OWNER][m]]))
        src, rows = [], []
        for s, r in parts:
            cap = MINE_POOL[s]
            r = r if len(r) <= cap or s in (MINED, HARD) else rng.choice(r, cap, replace=False)
            src.append(np.full(len(r), s))
            rows.append(r)
        return np.concatenate(src), np.concatenate(rows).astype(np.int64)

    def __getitem__(self, i: int) -> dict:
        lo, hi = self.blocks[i]
        rng = np.random.default_rng((self.seed, i))
        mols = self.ds.mols
        owner, src, rows = [], [], []
        for k, m in enumerate(self.owners[lo:hi].tolist()):
            s, r = self.pool(m, rng)
            owner.append(np.full(len(s), k))
            src.append(s)
            rows.append(r)
        owner, src, rows = np.concatenate(owner), np.concatenate(src), np.concatenate(rows)
        graph = mols._per_source(mols.graph_rows, src, rows)
        uniq, first, cand_mol = np.unique(graph, return_index=True, return_inverse=True)  # cache order
        chunks, a, sh = [], 0, self.shape
        tokens = mols.atoms(src[first], rows[first]) + 1
        entries = mols.fp_lengths(src[first], rows[first])
        while a < len(uniq):
            b = min(a + sh.mols - 1, len(uniq))
            b = a + max(1, min(np.searchsorted(np.cumsum(tokens[a:b]), sh.graph_rows * sh.graph_row_len, side="right"),
                               np.searchsorted(np.cumsum(entries[a:b]), sh.entries, side="right")))
            while (pack_first_fit(tokens[a:b], sh.graph_row_len, sh.graph_rows)[0] < 0).any():
                b = a + max(1, (b - a) * 15 // 16)
            idx = first[a:b]
            batch = mols.batch(src[idx], rows[idx], np.arange(b - a))
            buf, dropped = sh.collate(None, [], MolBatch(batch.fps, batch.slots, None, batch.graphs, batch.graph_rows))
            assert dropped == 0
            chunks.append((buf, b - a))
            a = b
        return {"index": i, "chunks": chunks, "owner": owner, "src": src, "rows": rows, "cand_mol": cand_mol,
                "hash": mols._per_source(mols.hashes, src, rows)}


def _as_built(item: dict) -> dict:
    """A mining block as its worker built it (the default conversion would turn its arrays into tensors)."""
    return item


@torch.no_grad()
def mine_rivals(model, ds: ListBatches, cfg: InverseTrainConfig, device, step: int, workers: int) -> Rivals:
    """Each training structure's `refresh_keep` best rivals of its mining pool by the current model's retrieval
    score against the mean embedding of up to `refresh_spectra` of its training spectra (own-library
    conditioning, as trained), in evaluation mode with bf16 autocast and compiled static shapes."""
    from casmi.inverse.score import GRAPH_ROW_LEN, GRAPH_ROWS, MOL_CHUNK, MOL_ENTRIES

    was_training = model.training
    model.eval()
    try:
        spectrum_fn, molecule_fn = _mining_functions(model)
        mols, spectra = ds.mols, ds.spectra
        rng = np.random.default_rng((cfg.seed, step))
        owners = ds.by_class
        chosen = [rng.choice(ds.groups[m], min(cfg.refresh_spectra, len(ds.groups[m])), replace=False) for m in owners]
        spec_ids = np.concatenate(chosen)
        spec_owner = np.repeat(np.arange(len(owners)), [len(c) for c in chosen])
        emb = _embed_spectra(spectrum_fn, spectra, spec_ids, cfg.max_peaks, device)
        query = torch.zeros(len(owners), emb.shape[1], device=device).index_add_(
            0, torch.from_numpy(spec_owner).to(device), emb)
        query = F.normalize(query, dim=-1)
        shape = InverseShape(spectra=1, rows=1, row_len=8, peaks=1, mols=MOL_CHUNK + 1, entries=MOL_ENTRIES,
                             ce_values=1, graph_rows=GRAPH_ROWS, graph_row_len=GRAPH_ROW_LEN)
        blocks = _MiningBlocks(ds, shape, 2048, cfg.seed * 1_000_003 + step)
        keep = cfg.refresh_keep
        n = len(mols.formula)
        out_src, out_row, out_owner = [], [], []
        loader = DataLoader(blocks, batch_size=None, shuffle=False, num_workers=workers, pin_memory=False,
                            collate_fn=_as_built)
        for item in loader:
            lo, _ = blocks.blocks[item["index"]]
            n_mols = sum(c for _, c in item["chunks"])
            mol_emb = torch.empty(n_mols, query.shape[1], device=device)
            a = 0
            for buf, c in item["chunks"]:
                mol_emb[a : a + c] = molecule_fn(shape.views(buf.to(device, non_blocking=True)))[:c]
                a += c
            owner = torch.from_numpy(item["owner"]).to(device)
            score = (query[lo + owner] * mol_emb[torch.from_numpy(item["cand_mol"]).to(device)]).sum(-1)
            # Best first per structure, one candidate per metric key.
            order = np.lexsort((-score.cpu().numpy(), item["owner"]))
            o, h = item["owner"][order], item["hash"][order]
            frame = pl.DataFrame({"o": o, "h": h, "i": order}).unique(["o", "h"], keep="first", maintain_order=True)
            frame = frame.with_columns(pl.int_range(pl.len()).over("o").alias("r")).filter(pl.col("r") < keep)
            i = frame["i"].to_numpy()
            out_src.append(item["src"][i].astype(np.int8))
            out_row.append(item["rows"][i])
            out_owner.append(owners[lo + item["owner"][i]])
        src, row, owner = np.concatenate(out_src), np.concatenate(out_row), np.concatenate(out_owner)
        order = np.argsort(owner, kind="stable")
        counts = np.bincount(owner, minlength=n)
        hi = np.cumsum(counts)
        return Rivals(hi - counts, hi, src[order], row[order], step)
    finally:
        model.train(was_training)


def _mining_functions(model):
    cache = getattr(model, "_mining_functions", None)
    if cache is None:
        # Fixed shapes: spectra padded to 1024 rows (`_embed_spectra`), molecules in `InverseShape` chunks.
        def spectrum(batch):
            with cuda_autocast(next(iter(batch.values())).device, torch.bfloat16):
                return model.spec.encode(batch)[0].float()

        def molecules(batch):
            with cuda_autocast(next(iter(batch.values())).device, torch.bfloat16):
                return model.molecules(batch)[0].float()

        cache = model._mining_functions = (compiled(spectrum, variants=2), compiled(molecules, variants=2))
    return cache


def _embed_spectra(fn, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device, chunk: int = 1024) -> torch.Tensor:
    """Unit embeddings of these spectra, a static chunk of one spectrum per token row at a time."""
    row_len = -(-(1 + max_peaks) // 8) * 8
    out = []
    for a in range(0, len(ids), chunk):
        part = ids[a : a + chunk].tolist()
        padded = part + [part[-1]] * (chunk - len(part))
        batch = {k: torch.from_numpy(v).to(device) for k, v in pack_spectra(spectra, padded, max_peaks, row_len, rows=chunk).items()}
        out.append(fn(batch)[: len(part)].clone())
    return torch.cat(out)
