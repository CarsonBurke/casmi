"""Discrete flow matching on a molecule's graph: what is corrupted, by what, and the likelihood it scores.

A molecule of n heavy atoms (`casmi.e2s.graphs`) has n (n - 1) / 2 pair entries (the bond type of atoms i < j)
and n node entries (the atom's hydrogen count and formal charge, corrupted and scored together). Elements are
never corrupted: a candidate's formula is given. The path is a mixture path: an entry keeps its clean value or
takes its source's, and the model predicts the clean value of every corrupted entry from the rest.

Sources (`FlowConfig.source`):
  mask      an absorbing MASK state (`MASK_BOND`, `MASK_HS`, `MASK_CHARGE`). The default: a masked entry says
            nothing, so the spectrum is all that separates two completions the visible rest allows.
  marginal  a draw from the marginal prior of the entry given the atom count (`Prior`): generation from nothing.
  A seed source (a retrieved same-formula molecule aligned to the target, `casmi.e2s.coupling`) plugs in as
  `Corruption.seed`: the values corrupted entries take, in the target's atom order.

Which entries (a mask): chosen by atoms, not entry by entry. Under any source about 97 % of pair entries are
"none", and with one bond hidden among visible neighbours valence alone restores it, so entry-wise corruption
gives the spectrum nothing to decide (red-team change C). A region mask hides, for an atom set A and a set B
of other atoms, every pair inside A, every pair between A and B, and the node entries of A:
  rival    A = the atoms where a real same-formula rival differs from the truth under an atom alignment
           (`Regions`), grown by a random margin: exactly the completions a ranker must separate;
  ball     A = a random connected set of atoms, sized so that the masked entries follow the measured
           truth-to-rival edit sizes (`FlowConfig.edit_sizes`): the stand-in where no aligned rival is stored;
  block    the atoms partitioned into `parts` connected blocks in a grow order (`ordered_blocks`), A = block b
           and every block after it, B = the blocks before: everything that touches an atom not yet placed.
           b is uniform, so the hidden share runs from about 1 / `parts` to all of the molecule (the structure
           from the spectrum alone): the levels of the scoring masks (below);
  iid      entries drawn one by one, the same number: the entry-wise control.
A training copy is trained on every entry it hides.
Masks are made on the molecule in its canonical atom order (`casmi.e2s.graphs.canonical`) and carried back
(`Mask.of_atoms`): region growth breaks ties by atom index, and a truth's SMILES is more often written the way
the corpus writes it than a candidate's is, so a mask made in the SMILES's order would say which it is.

Score (`partition`, `log_likelihood`): the chain rule over the blocks. Step b hides block b and every later
block as above and scores block b's own entries (its nodes, its pairs, its pairs to the earlier blocks): every
entry is scored exactly once, each from the blocks before its own, so the log-probabilities of the candidate's
own values sum to its log-likelihood under the model (the entries of one block factorised), with no Monte Carlo
over corruption. A step hides more than it scores: a copy carries the two masks apart (`Corruption.write`).
With the spectrum minus without it (the same network, spectrum dropped) it is the pointwise mutual information
of structure and spectrum, which E2S ranks by. `FlowConfig.partition` "block" and "iid" are the pseudo-likelihoods
this replaced (each mask from all the rest of the candidate), kept as controls.

Contrast (`contrast`): two candidates of one formula, atom coupled to atom (`casmi.e2s.coupling`), differ in the
entries R. With the entries they share ordered first, log p(a) - log p(b) = log p(R_a | shared) - log p(R_b |
shared): one copy of a with the atoms of R hidden gives both terms from the same logits (`pair_alt`, `atom_alt`:
b's values at R), exactly antisymmetric in a and b.

Wrong structures (`wrong_entries`, `edit_mask`): a real structure of the truth's formula that is not the truth,
coupled to it atom by atom. On its own atoms, the entries in which it differs from the truth are what a judge
copy is told (`WRONG`, nothing hidden); in the truth's atom order it is a seed: an edit copy shows its values
and hides the atoms where it differs (all of them, or with `FlowConfig.edit_miss` only some: then the visible
rest is wrong in places, as the rest of a seed is when the judge misses an error), the truth's values the targets.

Input classes. Bonds: `casmi.e2s.graphs.BOND_TYPES` then MASK. Hydrogens: 0..`MAX_HS` (clipped) then MASK.
Charge: -`MAX_CHARGE`..`MAX_CHARGE` (clipped, offset to 0) then MASK. Clipped values lose the exact round trip
(methane, charges beyond +-2); `casmi.e2s.graphs` keeps them exact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi.e2s.coupling import permuted
from casmi.e2s.graphs import N_BOND_TYPES, READING, MolTensors, check_reading

MASK_BOND = N_BOND_TYPES
MAX_HS, MAX_CHARGE = 4, 2
N_HS, N_CHARGE = MAX_HS + 1, 2 * MAX_CHARGE + 1
MASK_HS, MASK_CHARGE = N_HS, N_CHARGE
# Ring classes of a visible bond (`ring_classes`): 0 not in a ring (or no bond), 1..6 smallest ring of 3..8, 7 larger.
N_RING = 8
# `pair_in` = bond input class + PAIR_RING * ring class; `pair_out` = clean bond + SCORED where the entry is
# predicted and counted (a corrupted one); `atom_out` = hydrogens + HS_RADIX * charge class + SCORED likewise.
# `pair_alt`, `atom_alt`: another molecule's values in the same code, SCORED at the same entries (`contrast`).
# WRONG, on a wrong structure's whole copy (the judge's targets): on `pair_out` where the entry differs from the
# truth's, on `atom_out` where the atom touches an entry that does (`Corruption.write_wrong`).
PAIR_RING, HS_RADIX, SCORED, WRONG = 8, 8, 64, 128
SOURCES = ("mask", "marginal")
KINDS = ("rival", "ball", "block", "iid")
PARTITIONS = ("nested", "block", "iid")
RIVAL, BALL, BLOCK, IID = range(len(KINDS))


@dataclass
class FlowConfig:
    source: str = "mask"
    # Training masks: the share of each of `KINDS`; a molecule without a stored rival region takes a ball instead.
    kinds: tuple[float, float, float, float] = (0.4, 0.1, 0.45, 0.05)
    # What ball and iid masks are sized by: rows (atoms, deciles), the deciles (0, 10, .., 100 %) of the number of
    # entries in which a truth of at most `atoms` heavy atoms (and more than the row before) differs from a mined
    # rival of its formula under the best coupling; a larger molecule takes the last row. Measured by
    # `casmi.e2s.coupling` on 101,821 pairs without held-out keys (`coupling/mined_ndiff.parquet`).
    edit_sizes: tuple[tuple[int, tuple[int, ...]], ...] = (
        (12, (2, 4, 6, 6, 7, 8, 8, 10, 11, 13, 25)), (18, (2, 6, 8, 8, 10, 10, 12, 14, 16, 19, 35)),
        (24, (2, 8, 11, 12, 14, 16, 18, 20, 21, 24, 39)), (32, (2, 10, 14, 16, 18, 20, 21, 23, 25, 28, 53)),
        (48, (4, 6, 8, 12, 17, 24, 28, 33, 37, 42, 65)), (96, (4, 4, 6, 6, 8, 10, 10, 12, 15, 22, 79)))
    # The share of ball and iid masks sized instead uniformly within `small_sizes` entries: the edits between a
    # truth and the nearest rows of a served list (one moved substituent is 4 entries), which the mined lists'
    # deciles reach only at their low end.
    small: float = 0.25
    small_sizes: tuple[int, int] = (4, 8)
    # Each atom bonded to a rival region joins it with this probability.
    margin: float = 0.3
    # Pairs from the region to other atoms are masked too for a random share of them (uniform), with this probability.
    cross: float = 0.5
    # Edit copies (`edit_mask`): each atom where the seed differs from the truth is left out of the hidden region
    # with probability `edit_miss` (one is always kept), and each atom bonded to the region in the seed joins it
    # with probability `edit_margin`.
    edit_miss: float = 0.0
    edit_margin: float = 1.0
    # Steps a candidate's entries are scored in, and how: "nested" (the chain rule), or the pseudo-likelihoods
    # "block" and "iid".
    parts: int = 8
    partition: str = "nested"

    def __post_init__(self):
        assert self.source in SOURCES, f"unknown source {self.source}"
        assert self.partition in PARTITIONS, f"unknown partition {self.partition}"
        assert len(self.kinds) == len(KINDS) and abs(sum(self.kinds) - 1) < 1e-6, "kinds are shares of KINDS"


def n_entries(n: int) -> int:
    """Entries of a molecule of n atoms: its pairs and its nodes."""
    return n * (n - 1) // 2 + n


def hs_class(hs: np.ndarray) -> np.ndarray:
    return np.clip(hs, 0, MAX_HS).astype(np.uint8)


def charge_class(charge: np.ndarray) -> np.ndarray:
    return (np.clip(charge, -MAX_CHARGE, MAX_CHARGE) + MAX_CHARGE).astype(np.uint8)


@dataclass
class Prior:
    """Marginal priors of the entries by atom count n: `bond` (n_max + 1, N_BOND_TYPES) over the pairs of
    molecules of n atoms, `hs` (N_HS,) and `charge` (N_CHARGE,) over all atoms."""

    bond: np.ndarray
    hs: np.ndarray
    charge: np.ndarray

    @classmethod
    def fit(cls, dense: dict[str, np.ndarray]) -> Prior:
        """From molecules as `casmi.e2s.graphs.Graphs.dense` gives them. Atom counts without a molecule take
        the pooled bond prior."""
        atoms = dense["atoms"].astype(np.int64)
        n_max = dense["bonds"].shape[1]
        real = np.arange(n_max) < atoms[:, None]
        counts = np.zeros((n_max + 1, N_BOND_TYPES))
        for t in range(1, N_BOND_TYPES):
            np.add.at(counts[:, t], atoms, (dense["bonds"] == t).sum((1, 2)) / 2)
        np.add.at(counts[:, 0], atoms, atoms * (atoms - 1) / 2)
        counts[:, 0] -= counts[:, 1:].sum(1)
        pooled = counts.sum(0)
        bond = np.where(counts.sum(1, keepdims=True) > 0, counts, pooled)
        return cls(bond / bond.sum(1, keepdims=True),
                   np.bincount(hs_class(dense["hs"][real]), minlength=N_HS) / real.sum(),
                   np.bincount(charge_class(dense["charge"][real]), minlength=N_CHARGE) / real.sum())


@dataclass
class Mask:
    """Corrupted entries of one molecule: `pair` (n, n) bool, symmetric, False on the diagonal, and `node` (n,)."""

    pair: np.ndarray
    node: np.ndarray

    def __len__(self) -> int:
        return int(np.triu(self.pair, 1).sum() + self.node.sum())

    @classmethod
    def none(cls, n: int) -> Mask:
        """No entry of a molecule of n atoms."""
        return cls(np.zeros((n, n), bool), np.zeros(n, bool))

    def of_atoms(self, rank: np.ndarray) -> Mask:
        """This mask of the canonically ordered molecule on the molecule's own atoms: atom i is the canonical
        order's `rank[i]`-th."""
        return Mask(self.pair[rank][:, rank], self.node[rank])


def region_mask(inside: np.ndarray, across: np.ndarray | None = None) -> Mask:
    """The mask of atom set `inside` (bool (n,)): its pairs and nodes, and its pairs to the atoms `across`."""
    reach = inside if across is None else inside | across
    pair = (inside[:, None] & reach[None]) | (reach[:, None] & inside[None])
    np.fill_diagonal(pair, False)
    return Mask(pair, inside.copy())


def iid_mask(n: int, size: int, rng: np.random.Generator) -> Mask:
    """`size` entries of a molecule of n atoms, each equally likely."""
    i, j = np.triu_indices(n, 1)
    chosen = rng.choice(len(i) + n, min(size, len(i) + n), replace=False)
    pair = np.zeros((n, n), bool)
    hit = chosen[chosen < len(i)]
    pair[i[hit], j[hit]] = pair[j[hit], i[hit]] = True
    node = np.zeros(n, bool)
    node[chosen[chosen >= len(i)] - len(i)] = True
    return Mask(pair, node)


@njit(cache=True)
def _grow(bonds: np.ndarray, n: int, size: int, order: np.ndarray, block: np.ndarray) -> int:
    """Partitions atoms 0..n-1 into connected sets of at most `size` atoms, grown breadth-first over the bonds
    from seeds taken in `order`; `block[a]` is atom a's set, numbered as grown. Returns their number."""
    block[:n] = -1
    queue = np.empty(n, np.int64)
    k = 0
    for seed in order[:n]:
        if block[seed] >= 0:
            continue
        block[seed] = k
        queue[0] = seed
        head, tail = 0, 1
        while head < tail and tail < size:
            u = queue[head]
            head += 1
            for v in range(n):
                if bonds[u, v] and block[v] < 0 and tail < size:
                    block[v] = k
                    queue[tail] = v
                    tail += 1
        k += 1
    return k


def ball(bonds: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """A random connected set of `size` atoms (fewer in a smaller component), bool (n,)."""
    n = len(bonds)
    block = np.empty(n, np.int64)
    _grow(bonds, n, size, rng.permutation(n), block)
    return block == 0


def blocks(bonds: np.ndarray, parts: int, rng: np.random.Generator) -> np.ndarray:
    """Atoms partitioned into at most `parts` blocks (int (n,)): connected sets of about n / parts atoms, grown from
    random seeds; sets beyond `parts` (small components, leftovers between grown sets) join the others in turn."""
    n = len(bonds)
    block = np.empty(n, np.int64)
    k = _grow(bonds, n, -(-n // parts), rng.permutation(n), block)
    return rng.permutation(k)[block] % parts


def ordered_blocks(bonds: np.ndarray, parts: int, rng: np.random.Generator) -> np.ndarray:
    """`blocks` numbered in a grow order: from a random first block, each next one a random block bonded to those
    before it (any other one where none is: another component)."""
    block = blocks(bonds, parts, rng)
    k = int(block.max()) + 1
    member = (block[:, None] == np.arange(k)).astype(np.int64)
    bonded = member.T @ (bonds > 0) @ member > 0
    placed, place = np.zeros(k, bool), np.empty(k, np.int64)
    for i in range(k):
        near = bonded[placed].any(0) & ~placed
        b = rng.choice(np.flatnonzero(near if near.any() else ~placed))
        placed[b], place[b] = True, i
    return place[block]


def nested_mask(block: np.ndarray, b: int) -> Mask:
    """What step `b` of the chain rule over `ordered_blocks` hides: every entry touching an atom of block b or a
    later one."""
    return region_mask(block >= b, block < b)


def partition(bonds: np.ndarray, cfg: FlowConfig, rng: np.random.Generator) -> list[tuple[Mask, Mask]]:
    """The steps a molecule is scored in (at most `cfg.parts`), each as (hidden, scored): the scored masks are
    disjoint, none empty, and cover every entry exactly once; a step's scored entries are among its hidden ones.

    nested: step b hides blocks b and later (`nested_mask`) and scores block b's region with its pairs to the
    earlier blocks. block: block b's region with its pairs to the later blocks, hidden and scored, from all the
    rest. iid: entries dealt at random, likewise."""
    n = len(bonds)
    if cfg.partition == "nested":
        block = ordered_blocks(bonds, cfg.parts, rng)
        return [(nested_mask(block, b), region_mask(block == b, block < b)) for b in range(int(block.max()) + 1)]
    if cfg.partition == "iid":
        i, j = np.triu_indices(n, 1)
        deal = rng.permutation(len(i) + n) % cfg.parts
        masks = []
        for p in range(cfg.parts):
            pair = np.zeros((n, n), bool)
            hit = deal[: len(i)] == p
            pair[i[hit], j[hit]] = pair[j[hit], i[hit]] = True
            masks.append(Mask(pair, deal[len(i):] == p))
    else:
        block = blocks(bonds, cfg.parts, rng)
        masks = [region_mask(block == b, block > b) for b in range(cfg.parts)]
    return [(m, m) for m in masks if len(m)]


def contrast(target: MolTensors, rival: MolTensors) -> tuple[Mask, Mask]:
    """(hidden, scored) of `target` against `rival`, a molecule of its formula in its atom order
    (`casmi.e2s.coupling.permuted` under a coupling): scored are the entries whose classes differ, hidden the
    region of the atoms they touch. The rest of the two molecules is the same, so it is their shared context."""
    pair = target.bonds != rival.bonds
    node = (hs_class(target.hs) != hs_class(rival.hs)) | (charge_class(target.charge) != charge_class(rival.charge))
    return region_mask(pair.any(1) | node), Mask(pair, node)


def wrong_entries(truth: MolTensors, wrong: MolTensors, perm: np.ndarray) -> Mask:
    """The entries of `wrong`, on its own atoms, whose classes differ from `truth`'s under the coupling `perm`
    (atom i of the truth is atom `perm[i]` of the wrong structure)."""
    differs = contrast(truth, permuted(wrong, perm))[1]
    back = np.argsort(perm)
    return Mask(differs.pair[np.ix_(back, back)], differs.node[back])


def edit_mask(truth: MolTensors, seed: MolTensors, cfg: FlowConfig, rng: np.random.Generator) -> Mask | None:
    """What an edit copy of `truth` hides of `seed`, a wrong structure in the truth's atom order: the region of
    the atoms that touch a differing entry (`FlowConfig.edit_miss`, `edit_margin`). None if the two do not differ."""
    differs = contrast(truth, seed)[1]
    atoms = np.flatnonzero(differs.pair.any(1) | differs.node)
    if not len(atoms):
        return None
    kept = atoms[rng.random(len(atoms)) >= cfg.edit_miss]
    inside = np.zeros(len(truth), bool)
    inside[kept if len(kept) else rng.choice(atoms)] = True
    inside |= ((seed.bonds > 0) & inside[None]).any(1) & (rng.random(len(truth)) < cfg.edit_margin)
    return region_mask(inside)


class Regions:
    """Per structure, atom sets where it differs from a real rival under an atom alignment (the rival-contrast
    masks). CSR arrays in a directory: `off` (structures + 1) into `set_off` (sets + 1) into `atom` (uint8 atom
    indices in the graph's order, `casmi.e2s.graphs`) and `graph.json`, the reading the sets were found on (sets
    of a directory without it are of canonical tautomers and refused). Structures without a set have none."""

    def __init__(self, path: Path):
        record = path / "graph.json"
        check_reading(json.loads(record.read_text())["graph"] if record.exists() else None, f"the rival regions under {path}")
        self.off = np.load(path / "off.npy")
        self.set_off = np.load(path / "set_off.npy")
        self.atom = np.load(path / "atom.npy")

    @staticmethod
    def write(path: Path, sets: list[list[np.ndarray]]) -> None:
        """`sets[m]`: structure m's atom sets."""
        path.mkdir(parents=True, exist_ok=True)
        flat = [s for per in sets for s in per]
        np.save(path / "off.npy", np.concatenate([[0], np.cumsum([len(per) for per in sets])]).astype(np.int64))
        np.save(path / "set_off.npy", np.concatenate([[0], np.cumsum([len(s) for s in flat])]).astype(np.int64))
        np.save(path / "atom.npy", np.concatenate(flat).astype(np.uint8) if flat else np.zeros(0, np.uint8))
        (path / "graph.json").write_text(json.dumps({"graph": READING}) + "\n")

    def count(self, mol: int) -> int:
        return int(self.off[mol + 1] - self.off[mol])

    def draw(self, mol: int, n: int, rng: np.random.Generator) -> np.ndarray | None:
        """One of structure `mol`'s sets as bool (n,); None if it has none."""
        k = self.count(mol)
        if not k:
            return None
        s = self.off[mol] + rng.integers(k)
        inside = np.zeros(n, bool)
        inside[self.atom[self.set_off[s] : self.set_off[s + 1]]] = True
        return inside


def training_mask(bonds: np.ndarray, cfg: FlowConfig, rng: np.random.Generator,
                  rival: np.ndarray | None = None) -> tuple[Mask, int]:
    """A training mask of a molecule and its kind (index into `KINDS`). `rival`: one of its rival regions
    (`Regions.draw`), if it has any."""
    n = len(bonds)
    kind = int(rng.choice(len(KINDS), p=cfg.kinds))
    if kind == RIVAL and rival is None:
        kind = BALL
    if kind == BLOCK:
        block = ordered_blocks(bonds, cfg.parts, rng)
        return nested_mask(block, int(rng.integers(block.max() + 1))), kind
    # Ball and iid masks: as many entries as a rival differs in, a random quantile of the edit sizes measured at
    # the molecule's size, or a small edit's.
    deciles = next((d for atoms, d in cfg.edit_sizes if n <= atoms), cfg.edit_sizes[-1][1])
    size = float(rng.integers(cfg.small_sizes[0], cfg.small_sizes[1] + 1) if rng.random() < cfg.small else
                 np.interp(rng.random(), np.linspace(0, 1, len(deciles)), deciles))
    if kind == IID:
        return iid_mask(n, max(1, round(size)), rng), kind
    if kind == RIVAL:
        inside = rival | (((bonds > 0) & rival[None]).any(1) & (rng.random(n) < cfg.margin))
    else:  # a set of a atoms has a (a + 1) / 2 entries
        inside = ball(bonds, max(1, round((np.sqrt(8 * size + 1) - 1) / 2)), rng)
    across = (rng.random(n) < rng.random()) & ~inside if rng.random() < cfg.cross else None
    return region_mask(inside, across), kind


@njit(cache=True)
def ring_classes(bonds: np.ndarray, n: int, out: np.ndarray) -> None:
    """Writes each visible bond's ring class into `out` (n, n; zeroed): the smallest ring through it, found as the
    shortest path between its atoms that avoids it. `bonds`: input classes (0 none, `MASK_BOND` unknown: no bond)."""
    dist = np.empty(n, np.int64)
    queue = np.empty(n, np.int64)
    for a in range(n):
        for b in range(a + 1, n):
            if bonds[a, b] == 0 or bonds[a, b] >= MASK_BOND:
                continue
            dist[:] = -1
            dist[a] = 0
            queue[0] = a
            head, tail = 0, 1
            while head < tail and dist[b] < 0:
                u = queue[head]
                head += 1
                for v in range(n):
                    if dist[v] < 0 and bonds[u, v] > 0 and bonds[u, v] < MASK_BOND and not (u == a and v == b):
                        dist[v] = dist[u] + 1
                        queue[tail] = v
                        tail += 1
            if dist[b] > 0:
                out[a, b] = out[b, a] = min(dist[b] + 1, 9) - 2


@dataclass
class Corruption:
    """Writes corrupted copies of molecules into a batch's candidate fields (`casmi.e2s.data.E2SShape`).

    `seed`, if set, gives the values corrupted entries take instead of the source's: a function of the copy's
    clean (bonds, hs classes, charge classes) and its generator returning the same three, in the copy's atom
    order (`casmi.e2s.coupling.sample_seed` behind an adapter). Not wired to a sampler yet: stage 2."""

    cfg: FlowConfig
    prior: Prior | None = None
    seed: object | None = None

    def __post_init__(self):
        assert self.cfg.source != "marginal" or self.prior is not None, "the marginal source needs its prior"

    def write(self, out: dict[str, np.ndarray], c: int, element: np.ndarray, hs: np.ndarray, charge: np.ndarray,
              bonds: np.ndarray, mask: Mask, rng: np.random.Generator, scored: Mask | None = None,
              context: MolTensors | None = None) -> None:
        """Copy slot `c` (zeroed): a molecule of n atoms (`element`, `hs`, `charge` (n,), `bonds` (n, n)) with
        the entries of `mask` corrupted, those of `scored` (among them; all of them without one) its targets.
        `context` (a molecule of the same atoms, in their order): what the entries left visible show instead of
        the molecule's own values (an edit copy's seed)."""
        scored = mask if scored is None else scored
        n = len(element)
        h, q = hs_class(hs), charge_class(charge)
        seen = (bonds, h, q) if context is None else (context.bonds, hs_class(context.hs), charge_class(context.charge))
        if self.seed is not None:
            src_bonds, src_h, src_q = self.seed(bonds, h, q, rng)
        elif self.cfg.source == "mask":
            src_bonds, src_h, src_q = MASK_BOND, MASK_HS, MASK_CHARGE
        else:
            upper = np.triu(rng.choice(N_BOND_TYPES, (n, n), p=self.prior.bond[n]), 1)
            src_bonds = upper + upper.T
            src_h = rng.choice(N_HS, n, p=self.prior.hs)
            src_q = rng.choice(N_CHARGE, n, p=self.prior.charge)
        bonds_in = np.where(mask.pair, src_bonds, seen[0]).astype(np.uint8)
        ring = np.zeros((n, n), np.uint8)
        ring_classes(bonds_in, n, ring)
        out["pair_in"][c, :n, :n] = bonds_in + PAIR_RING * ring
        out["pair_out"][c, :n, :n] = bonds + SCORED * scored.pair
        out["atom_in"][c, :n, 0] = element
        out["atom_in"][c, :n, 1] = np.where(mask.node, src_h, seen[1])
        out["atom_in"][c, :n, 2] = np.where(mask.node, src_q, seen[2])
        out["atom_out"][c, :n] = h + HS_RADIX * q + SCORED * scored.node
        out["c_atoms"][c] = n
        out["c_frac"][c] = len(mask) / n_entries(n)

    @staticmethod
    def write_wrong(out: dict[str, np.ndarray], c: int, wrong: Mask) -> None:
        """Marks copy slot `c` (written whole: a wrong structure on its own atoms) with its `wrong_entries`."""
        n = len(wrong.node)
        out["pair_out"][c, :n, :n] |= (WRONG * wrong.pair).astype(np.uint8)
        out["atom_out"][c, :n] |= (WRONG * (wrong.pair.any(1) | wrong.node)).astype(np.uint8)

    @staticmethod
    def write_alt(out: dict[str, np.ndarray], c: int, rival: MolTensors, scored: Mask) -> None:
        """Copy slot `c`'s alternative targets: `rival`'s values (in the copy's atom order) at `scored`."""
        n = len(rival)
        out["pair_alt"][c, :n, :n] = rival.bonds + SCORED * scored.pair
        out["atom_alt"][c, :n] = hs_class(rival.hs) + HS_RADIX * charge_class(rival.charge) + SCORED * scored.node


def log_likelihood(bond_logits: torch.Tensor, hs_logits: torch.Tensor, charge_logits: torch.Tensor,
                   pair_out: torch.Tensor, atom_out: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per copy, the log-probability of its clean values at its scored entries: `bond` (the pairs i < j) and
    `node` (hydrogens and charge), in nats, with the entries counted (`bonds`, `nodes`) and, for the pairs whose
    clean value is a bond, `bonded` and their count `n_bonded`. Logits: (C, N, N, bond types), symmetric in the
    atoms, and (C, N, classes); float32."""
    pair_out, atom_out = pair_out.long(), atom_out.long()
    N = pair_out.shape[1]
    upper = torch.ones(N, N, dtype=torch.bool, device=pair_out.device).triu(1)
    scored = ((pair_out & SCORED) > 0) & upper
    clean = pair_out % SCORED
    lp = torch.log_softmax(bond_logits.float(), -1).gather(-1, clean[..., None])[..., 0]
    lp = torch.where(scored, lp, 0.0)
    bonded = scored & (clean > 0)
    node_scored = (atom_out & SCORED) > 0
    values = atom_out % SCORED
    node = (torch.log_softmax(hs_logits.float(), -1).gather(-1, (values % HS_RADIX)[..., None])[..., 0]
            + torch.log_softmax(charge_logits.float(), -1).gather(-1, (values // HS_RADIX)[..., None])[..., 0])
    return {"bond": lp.sum((1, 2)), "bonds": scored.sum((1, 2)), "bonded": torch.where(bonded, lp, 0.0).sum((1, 2)),
            "n_bonded": bonded.sum((1, 2)), "node": torch.where(node_scored, node, 0.0).sum(1),
            "nodes": node_scored.sum(1)}


def wrong_targets(pair_out: torch.Tensor, atom_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The judge's targets of a batch's copies: bool (C, N) per atom and (C, N, N) per pair entry (`WRONG`)."""
    return (atom_out & WRONG) > 0, (pair_out & WRONG) > 0


def flow_loss(ll: dict[str, torch.Tensor], weight: torch.Tensor, node_weight: float = 1.0) -> torch.Tensor:
    """The mean over the copies (weighted `weight` (C,)) of a copy's negative log-likelihood per scored pair
    entry plus `node_weight` times that per scored node entry, over 1 + `node_weight` (over what the copy
    has, if it has only one of the two).

    Per copy, so that a small mask (a rival region) counts as much as a large one (a whole hidden molecule);
    per entry type, so that the nodes are not outnumbered by the pairs. Each copy's term is its
    two log-likelihoods times positive constants, so the minimiser is still the true conditional of every
    entry: the pair classes are not reweighted ("none" is nine in ten masked pairs), which would bias the
    probabilities the score sums."""
    pairs, nodes = (ll["bonds"] > 0).float(), node_weight * (ll["nodes"] > 0).float()
    per_copy = -(pairs * ll["bond"] / ll["bonds"].clamp(min=1) + nodes * ll["node"] / ll["nodes"].clamp(min=1))
    per_copy = per_copy / (pairs + nodes).clamp(min=1e-6)
    return (weight * per_copy).sum() / weight.sum().clamp(min=1)

