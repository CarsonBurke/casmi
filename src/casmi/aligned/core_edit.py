"""Atom-indexed monotonic core-decoration grammar & non-oracle core bank for Ceiling Rewrite #1 (`analog_v5_edit`).

Instead of rewriting a 60–110 token natural-product scaffold from `BOS` (where autoregressive error compounds
exponentially with length), we lock a feasible preserved donor core `C` (canonical RDKit heavy atoms `0..N_c-1`,
`N_c <= 64`) and decode ONLY the short monotonic edit program under exact `remaining = F_q - atoms(C)` conservation:

    <bos> <@a1> [bond1] <R1_SMILES> <@a2> [bond2] <R2_SMILES> ... <eos>

where `0 <= a1 <= a2 <= ... <= ak < N_c`, `[bond]` is omitted for single bonds (`=` double, `#` triple), and each
`R_j` is canonical SMILES rooted at its attachment atom (atom 0). This covers 1-site swaps, 2-site relocations, and
3–6 site poly-decorations simultaneously with zero `C(N_c, 2)` site-guessing at input time and exact `free_valence[a]`
masking at decode time.
"""

from __future__ import annotations

import contextlib

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.chem import ELEMENTS, metric_key
from casmi.denovo.tokens import HEAVY, Vocab

MAX_CORE_ATOMS = 64
MAX_EDIT_LEN = 96  # <bos> + up to 94 edit tokens + <eos> (median NP edit program is ~14-24 tokens)
EL_IDX = {e: i for i, e in enumerate(ELEMENTS)}
HEAVY_IDX = tuple(EL_IDX[e] for e in HEAVY)
VALENCE_CAP = {6: 4, 7: 3, 8: 2, 9: 1, 14: 4, 15: 5, 16: 6, 17: 1, 35: 1, 53: 1}
BOND_STR = {Chem.BondType.SINGLE: "", Chem.BondType.DOUBLE: "=", Chem.BondType.TRIPLE: "#"}
STR_BOND = {"": Chem.BondType.SINGLE, "=": Chem.BondType.DOUBLE, "#": Chem.BondType.TRIPLE}


class DecVocab:
    """Extended vocabulary: base SMILES `Vocab` (`0..V_base-1`) + `<@0>..<@63>` core atom anchors."""

    def __init__(self, base: Vocab, max_core: int = MAX_CORE_ATOMS):
        self.base = base
        self.base_size = len(base.tokens)
        self.max_core = max_core
        self.tokens = tuple(base.tokens) + tuple(f"<@{i}>" for i in range(max_core))
        self.index = {t: i for i, t in enumerate(self.tokens)}
        self.pad = base.pad
        self.bos = base.bos
        self.eos = base.eos
        self.eq_id = self.index["="]
        self.hash_id = self.index["#"]

    def anchor_id(self, atom_idx: int) -> int:
        if not 0 <= atom_idx < self.max_core:
            raise ValueError(f"anchor atom index {atom_idx} out of [0, {self.max_core})")
        return self.base_size + atom_idx

    def is_anchor(self, tok_id: int) -> bool:
        return self.base_size <= tok_id < self.base_size + self.max_core

    def anchor_of(self, tok_id: int) -> int:
        return tok_id - self.base_size

    def atoms(self) -> np.ndarray:
        """`(len(tokens), len(HEAVY))` int8 heavy-atom counts per token (anchors contribute 0 atoms)."""
        base_a = self.base.atoms()
        extra = np.zeros((self.max_core, base_a.shape[1]), dtype=base_a.dtype)
        return np.vstack([base_a, extra])

    def encode_program(self, items: list[tuple[int, str, str]]) -> np.ndarray | None:
        """Encode sorted `[(atom_idx, bond_str, r_smi), ...]` into uint8 token ids `[BOS, ..., EOS]`."""
        ids = [self.bos]
        for a_idx, b_str, r_smi in items:
            if a_idx >= self.max_core:
                return None
            ids.append(self.anchor_id(a_idx))
            if b_str:
                if b_str not in self.index:
                    return None
                ids.append(self.index[b_str])
            enc = self.base.encode(r_smi)
            if enc is None or len(enc) < 3:
                return None
            ids.extend(int(t) for t in enc[1:-1])
        ids.append(self.eos)
        if len(ids) > MAX_EDIT_LEN:
            return None
        return np.asarray(ids, dtype=np.uint8)

    def decode_program(self, token_ids: np.ndarray | list[int]) -> list[tuple[int, str, str]] | None:
        """Decode `[BOS, <@a1>, [bond], <R1>, ..., EOS]` back into `[(atom_idx, bond_str, r_smi), ...]`."""
        items: list[tuple[int, str, str]] = []
        cur_a = -1
        cur_b = ""
        cur_toks: list[str] = []

        def flush() -> bool:
            nonlocal cur_a, cur_b, cur_toks
            if cur_a < 0:
                return True
            if not cur_toks:
                return False
            items.append((cur_a, cur_b, "".join(cur_toks)))
            cur_a, cur_b, cur_toks = -1, "", []
            return True

        for raw in token_ids:
            tid = int(raw)
            if tid == self.bos or tid == self.pad:
                continue
            if tid == self.eos:
                break
            if self.is_anchor(tid):
                if not flush():
                    return None
                cur_a = self.anchor_of(tid)
                cur_b = ""
                cur_toks = []
            else:
                if cur_a < 0 or tid >= self.base_size:
                    return None
                tok = self.base.tokens[tid]
                if not cur_toks and not cur_b and tok in ("=", "#"):
                    cur_b = tok
                else:
                    cur_toks.append(tok)
        if not flush():
            return None
        return items


def canonical_core_mol(mol: Chem.Mol) -> Chem.Mol | None:
    """Return a clean sanitized Mol whose atom indices `0..N_c-1` are in deterministic RDKit canonical order."""
    if mol is None or mol.GetNumHeavyAtoms() == 0 or mol.GetNumHeavyAtoms() > MAX_CORE_ATOMS:
        return None
    smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    out = Chem.MolFromSmiles(smi)
    if out is None or out.GetNumHeavyAtoms() > MAX_CORE_ATOMS:
        return None
    return out


def mol_element_counts(mol: Chem.Mol) -> np.ndarray:
    c = np.zeros(len(ELEMENTS), dtype=np.int16)
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if sym in EL_IDX:
            c[EL_IDX[sym]] += 1
        c[EL_IDX["H"]] += a.GetTotalNumHs()
    return c


def rdbe_of(counts: np.ndarray) -> float:
    c = float(counts[EL_IDX["C"]])
    h = float(counts[EL_IDX["H"]])
    n = float(counts[EL_IDX["N"]] + counts[EL_IDX["P"]])
    x = float(counts[EL_IDX["F"]] + counts[EL_IDX["Cl"]] + counts[EL_IDX["Br"]] + counts[EL_IDX["I"]])
    return c - 0.5 * (h + x) + 0.5 * n + 1.0


def core_graph_arrays(core_mol: Chem.Mol, max_atoms: int = MAX_CORE_ATOMS) -> dict[str, np.ndarray]:
    """Encode a canonical core Mol (`N_c <= max_atoms`) into compact fixed-size graph tensors:
      - `atom_z`: `(max_atoms,)` uint8 atomic number (0 = pad)
      - `atom_feat`: `(max_atoms, 5)` int8 `[in_ring, is_aromatic, degree, free_valence, total_h]`
      - `adj`: `(max_atoms, max_atoms)` uint8 (0=pad/far, 1=self, 2=single, 3=double, 4=triple, 5=aromatic, 6=2-hop, 7=3-hop)
      - `core_formula`: `(N_ELEMENTS,)` int16
    """
    n = core_mol.GetNumAtoms()
    assert n <= max_atoms
    atom_z = np.zeros(max_atoms, dtype=np.uint8)
    atom_feat = np.zeros((max_atoms, 5), dtype=np.int8)
    adj = np.zeros((max_atoms, max_atoms), dtype=np.uint8)

    for i, a in enumerate(core_mol.GetAtoms()):
        z = a.GetAtomicNum()
        atom_z[i] = min(z, 255)
        free_v = int(a.GetTotalNumHs())
        atom_feat[i] = (
            int(a.IsInRing()),
            int(a.GetIsAromatic()),
            min(a.GetDegree(), 12),
            min(free_v, 6),
            min(a.GetTotalNumHs(), 6),
        )
        adj[i, i] = 1

    if n > 0:
        dmat = Chem.GetDistanceMatrix(core_mol)
        for i in range(n):
            for j in range(i + 1, n):
                d = int(dmat[i, j])
                if d == 2:
                    adj[i, j] = adj[j, i] = 6
                elif d == 3:
                    adj[i, j] = adj[j, i] = 7
        for b in core_mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bt = b.GetBondType()
            code = 5 if b.GetIsAromatic() else (2 if bt == Chem.BondType.SINGLE else (3 if bt == Chem.BondType.DOUBLE else 4))
            adj[u, v] = adj[v, u] = code

    return {
        "atom_z": atom_z,
        "atom_feat": atom_feat,
        "adj": adj,
        "core_formula": mol_element_counts(core_mol),
    }


def apply_edit_program(core_mol: Chem.Mol, items: list[tuple[int, str, str]]) -> Chem.Mol | None:
    """Deterministically reconstruct full molecule by attaching each `(atom_idx, bond_str, r_smi)` to `core_mol`."""
    if core_mol is None:
        return None
    n_c = core_mol.GetNumAtoms()
    rw = Chem.RWMol(Chem.Mol(core_mol))
    # Track remaining implicit H capacity on core atoms so valence is strictly respected
    rem_h = [int(rw.GetAtomWithIdx(i).GetTotalNumHs()) for i in range(n_c)]
    for a_idx, b_str, r_smi in items:
        if not 0 <= a_idx < n_c or b_str not in STR_BOND:
            return None
        bt = STR_BOND[b_str]
        bo = 1 if bt == Chem.BondType.SINGLE else (2 if bt == Chem.BondType.DOUBLE else 3)
        if rem_h[a_idx] < bo:
            return None
        rmol = Chem.MolFromSmiles(r_smi)
        if rmol is None or rmol.GetNumAtoms() == 0:
            return None
        offset = rw.GetNumAtoms()
        for r_i, ra in enumerate(rmol.GetAtoms()):
            na = Chem.Atom(ra.GetAtomicNum())
            na.SetFormalCharge(ra.GetFormalCharge())
            na.SetIsAromatic(ra.GetIsAromatic())
            if ra.GetNoImplicit():
                ex_h = ra.GetNumExplicitHs()
                if r_i == 0 and ex_h >= bo:
                    na.SetNoImplicit(True)
                    na.SetNumExplicitHs(ex_h - bo)
                elif r_i > 0:
                    na.SetNoImplicit(True)
                    na.SetNumExplicitHs(ex_h)
                else:
                    na.SetNoImplicit(False)
            else:
                na.SetNoImplicit(False)
            rw.AddAtom(na)
        for rb in rmol.GetBonds():
            rw.AddBond(offset + rb.GetBeginAtomIdx(), offset + rb.GetEndAtomIdx(), rb.GetBondType())
        ca = rw.GetAtomWithIdx(a_idx)
        if ca.GetNumExplicitHs() > 0:
            ca.SetNumExplicitHs(ca.GetNumExplicitHs() - min(ca.GetNumExplicitHs(), bo))
        rw.AddBond(a_idx, offset, bt)
        rem_h[a_idx] -= bo
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def encode_core_edit(target_mol: Chem.Mol, core_mol: Chem.Mol) -> list[tuple[int, str, str]] | None:
    """Find a pure single-anchor tree decoration of `core_mol` that reproduces `target_mol`, returning canonical
    monotonic `[(core_atom_idx, bond_str, r_smi), ...]`. Verifies exact `metric_key` round-trip."""
    if target_mol is None or core_mol is None:
        return None
    n_c = core_mol.GetNumAtoms()
    if n_c == 0 or n_c >= target_mol.GetNumAtoms() or n_c > MAX_CORE_ATOMS:
        return None
    matches = target_mol.GetSubstructMatches(core_mol, uniquify=True, maxMatches=6)
    if not matches:
        return None
    t_smi = Chem.MolToSmiles(target_mol, isomericSmiles=False, canonical=True)
    t_mk: str | None = None
    n_target = target_mol.GetNumAtoms()

    for match in matches:
        # Map target atom idx -> core atom idx
        t_to_c = {t_i: c_i for c_i, t_i in enumerate(match)}
        mset = set(match)
        # Find bonds crossing between core (mset) and complement (not in mset)
        cut_bonds: list[tuple[int, int, str]] = []  # (bond_idx, core_atom_idx, bond_str)
        ok_bonds = True
        for b in target_mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            in_u, in_v = u in mset, v in mset
            if in_u != in_v:
                bt = b.GetBondType()
                if bt not in BOND_STR or b.GetIsAromatic():
                    ok_bonds = False
                    break
                c_atom = t_to_c[u] if in_u else t_to_c[v]
                cut_bonds.append((b.GetIdx(), c_atom, BOND_STR[bt]))
        if not ok_bonds or not cut_bonds:
            continue

        # Check every complement connected component has EXACTLY ONE cut bond (pure single-anchor tree)
        rem_atoms = [i for i in range(n_target) if i not in mset]
        rem_set = set(rem_atoms)
        vis: set[int] = set()
        pure_tree = True
        for u in rem_atoms:
            if u in vis:
                continue
            stack = [u]
            vis.add(u)
            n_cross = 0
            while stack:
                cur = stack.pop()
                for nb in target_mol.GetAtomWithIdx(cur).GetNeighbors():
                    ni = nb.GetIdx()
                    if ni in mset:
                        n_cross += 1
                    elif ni in rem_set and ni not in vis:
                        vis.add(ni)
                        stack.append(ni)
            if n_cross != 1:
                pure_tree = False
                break
        if not pure_tree:
            continue

        # Fragment cleanly on the crossing bonds with unique dummy isotope labels (idx + 1)
        bond_ids = [cb[0] for cb in cut_bonds]
        labels = [(k + 1, k + 1) for k in range(len(cut_bonds))]
        em = Chem.FragmentOnBonds(target_mol, bond_ids, addDummies=True, dummyLabels=labels)
        frags_map: list[tuple[int, ...]] = []
        frags = Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True, fragsMolAtomMapping=frags_map)
        items: list[tuple[int, str, str]] = []
        valid = True
        for f, fmap in zip(frags, frags_map, strict=True):
            # Core fragment is uniquely identified by containing original core atom indices in `mset`
            if any(orig_idx < n_target and orig_idx in mset for orig_idx in fmap):
                continue
            dummies = [a.GetIdx() for a in f.GetAtoms() if a.GetAtomicNum() == 0]
            if len(dummies) != 1:
                valid = False
                break
            d_idx = dummies[0]
            lbl = int(f.GetAtomWithIdx(d_idx).GetIsotope()) - 1
            if lbl < 0 or lbl >= len(cut_bonds):
                valid = False
                break
            rw = Chem.RWMol(f)
            nbrs = [nb.GetIdx() for nb in rw.GetAtomWithIdx(d_idx).GetNeighbors()]
            if len(nbrs) != 1:
                valid = False
                break
            att = nbrs[0]
            rw.RemoveAtom(d_idx)
            if att > d_idx:
                att -= 1
            rmol = rw.GetMol()
            try:
                Chem.SanitizeMol(rmol)
                r_smi = Chem.MolToSmiles(rmol, rootedAtAtom=att, isomericSmiles=False, canonical=True)
            except Exception:
                valid = False
                break
            _, c_atom, b_str = cut_bonds[lbl]
            items.append((c_atom, b_str, r_smi))

        if not valid or len(items) != len(cut_bonds):
            continue
        # Canonicalize over core automorphisms in O(1) index remaps (zero extra RDKit fragmentation!)
        best = sorted(items, key=lambda x: (x[0], x[1], x[2]))
        autos = core_mol.GetSubstructMatches(core_mol, uniquify=False, maxMatches=32)
        if len(autos) > 1:
            for auto in autos:
                cand = sorted(((auto[a], b, r) for a, b, r in items), key=lambda x: (x[0], x[1], x[2]))
                if cand < best:
                    best = cand
        recon = apply_edit_program(core_mol, best)
        if recon is not None:
            r_smi_full = Chem.MolToSmiles(recon, isomericSmiles=False, canonical=True)
            if r_smi_full == t_smi:
                return best
            if t_mk is None:
                t_mk = metric_key(t_smi)
            if t_mk and metric_key(r_smi_full) == t_mk:
                return best
    return None


def _peel_leaves(mol: Chem.Mol, rounds: int = 1, min_nh: int = 6) -> Chem.Mol | None:
    """Iteratively remove non-ring degree-1 leaf atoms for `rounds` passes, returning largest fragment."""
    cur = mol
    for _ in range(rounds):
        rw = Chem.RWMol(cur)
        leaves = [a.GetIdx() for a in rw.GetAtoms() if a.GetDegree() == 1 and not a.IsInRing()]
        if not leaves or cur.GetNumHeavyAtoms() - len(leaves) < min_nh:
            return cur if cur is not mol else None
        for idx in sorted(leaves, reverse=True):
            rw.RemoveAtom(idx)
        try:
            nxt = rw.GetMol()
            Chem.SanitizeMol(nxt)
            cur = max(Chem.GetMolFrags(nxt, asMols=True, sanitizeFrags=True), key=lambda x: x.GetNumHeavyAtoms())
        except Exception:
            return cur if cur is not mol else None
    return cur if cur is not mol else None


def sample_self_cores(
    mol: Chem.Mol,
    rng: np.random.Generator,
    max_cores: int = 4,
    min_frac: float = 0.40,
    deep_cuts: bool = False,
) -> list[Chem.Mol]:
    """Derive leak-free self-training cores directly from a training molecule `mol`:
    Murcko scaffold, leaf-stripped core, random partial-stripped core, and exocyclic cuts.
    With `deep_cuts=True` (`CoreDecorator-v2`), adds 2-layer leaf peeling, full inter-ring/exocyclic
    1-cuts, and deeper 2..6-bond multi-cuts stratified across `rem = 4..24` (`med_rem ~ 12–16`)."""
    n_h = mol.GetNumHeavyAtoms()
    max_target_nh = MAX_CORE_ATOMS + (44 if deep_cuts else 40)
    if n_h < 10 or n_h > max_target_nh:
        return []
    min_nh = max(6, int(min_frac * n_h))
    seen: set[str] = set()
    candidates: list[Chem.Mol] = []

    def add(cm: Chem.Mol | None) -> None:
        cm = canonical_core_mol(cm)
        if cm is None:
            return
        nh = cm.GetNumHeavyAtoms()
        if nh < min_nh or nh >= n_h:
            return
        cs = Chem.MolToSmiles(cm, isomericSmiles=False, canonical=True)
        if cs not in seen:
            seen.add(cs)
            candidates.append(cm)

    # 1. Murcko scaffold
    with contextlib.suppress(Exception):
        add(MurckoScaffold.GetScaffoldForMol(mol))

    # 1b. Leaf-stripped cores (1-layer, and 2-layer under deep_cuts)
    add(_peel_leaves(mol, rounds=1, min_nh=min_nh))
    if deep_cuts:
        add(_peel_leaves(mol, rounds=2, min_nh=min_nh))

    # 2. Exocyclic 1-cut cores
    exo_bonds = [b.GetIdx() for b in mol.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    if exo_bonds:
        if deep_cuts:
            # Prioritize non-terminal (substituent/linker/glycoside) bonds over single-atom methyl/OH leaves!
            inter_or_subst = [
                bi for bi in exo_bonds
                if mol.GetBondWithIdx(bi).GetBeginAtom().GetDegree() > 1
                and mol.GetBondWithIdx(bi).GetEndAtom().GetDegree() > 1
            ]
            other_exo = [bi for bi in exo_bonds if bi not in set(inter_or_subst)]
            ordered = list(rng.permutation(inter_or_subst)) + list(rng.permutation(other_exo))
            bond_limit = min(len(ordered), 28)
        else:
            ordered = list(rng.permutation(exo_bonds))
            bond_limit = min(len(ordered), 12)
        for bi in ordered[:bond_limit]:
            em = Chem.FragmentOnBonds(mol, [int(bi)], addDummies=True)
            for f in Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True):
                if f.GetNumHeavyAtoms() < min_nh:
                    continue
                rw = Chem.RWMol(f)
                d_idx = next((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0), -1)
                if d_idx >= 0:
                    rw.RemoveAtom(d_idx)
                    try:
                        cm = rw.GetMol()
                        Chem.SanitizeMol(cm)
                        add(cm)
                    except Exception:
                        pass
            if not deep_cuts and len(candidates) >= max_cores + 3:
                break

    # 3. Partial multi-cut stripped cores (keep largest fragment!)
    if len(exo_bonds) >= 2:
        n_trials = 8 if deep_cuts else 3
        max_k = 7 if deep_cuts else 5
        for _ in range(n_trials):
            k_cut = int(rng.integers(2, min(max_k, len(exo_bonds) + 1)))
            picks = [int(x) for x in rng.choice(exo_bonds, size=k_cut, replace=False)]
            em = Chem.FragmentOnBonds(mol, picks, addDummies=True)
            frags = Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True)
            best_f = max(frags, key=lambda x: x.GetNumHeavyAtoms())
            if best_f.GetNumHeavyAtoms() < min_nh:
                continue
            rw = Chem.RWMol(best_f)
            for d_idx in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True):
                rw.RemoveAtom(d_idx)
            try:
                cm = rw.GetMol()
                Chem.SanitizeMol(cm)
                add(cm)
            except Exception:
                pass

    if len(candidates) > max_cores:
        if deep_cuts:
            # Stratify across rem = n_h - nh_core so heavy molecules get deep edits (rem 12..24) + mid (6..11) + light/Murcko!
            deep_b, mid_b, small_b, vdeep_b = [], [], [], []
            for i, cm in enumerate(candidates):
                rem = n_h - cm.GetNumHeavyAtoms()
                if 12 <= rem <= 24:
                    deep_b.append(i)
                elif 6 <= rem <= 11:
                    mid_b.append(i)
                elif 1 <= rem <= 5:
                    small_b.append(i)
                else:
                    vdeep_b.append(i)
            picked: list[int] = []
            for pool, quota in ((deep_b, 2), (mid_b, 1), (small_b, 1)):
                if pool and len(picked) < max_cores:
                    take = min(len(pool), quota, max_cores - len(picked))
                    picked.extend(int(x) for x in rng.choice(pool, size=take, replace=False))
            # Fill remaining slots prioritizing deep -> mid -> vdeep -> small
            rem_pool = [i for pool in (deep_b, mid_b, vdeep_b, small_b) for i in pool if i not in picked]
            for i in rem_pool:
                if len(picked) >= max_cores:
                    break
                picked.append(i)
            candidates = [candidates[i] for i in picked]
        else:
            # Always keep Murcko (index 0 if present), sample the rest
            idx = [0] + list(rng.choice(np.arange(1, len(candidates)), size=max_cores - 1, replace=False))
            candidates = [candidates[int(i)] for i in idx]
    return candidates


def extract_non_oracle_cores(
    donor_smiles: list[tuple[int, str]],
    f_q: np.ndarray,
    *,
    max_cores: int = 8,
    min_frac: float = 0.40,
    deep_strip: bool = False,
) -> list[tuple[str, Chem.Mol, int, int]]:
    """Extract and rank strictly NON-ORACLE feasible cores (`(canon_smi, core_mol, donor_votes, best_donor_rank)`)
    from `(donor_rank, smiles)` list, filtered by exact `(atoms <= f_q, RDBE <= RDBE(f_q), nh >= min_frac * nh_q)`."""
    nh_q = int(f_q[list(HEAVY_IDX)].sum())
    rdbe_q = rdbe_of(f_q)
    min_nh = max(6, int(min_frac * nh_q))
    votes: dict[str, list] = {}  # cs -> [count, best_rank, nh, mol]

    def register(cm: Chem.Mol | None, dr: int, seen_in_donor: set[str]) -> None:
        if cm is None:
            return
        try:
            Chem.RemoveStereochemistry(cm)
            cm = canonical_core_mol(cm)
            if cm is None:
                return
            nh = cm.GetNumHeavyAtoms()
            if nh < min_nh or nh >= nh_q:
                return
            cc = mol_element_counts(cm)
            if (cc[list(HEAVY_IDX)] > f_q[list(HEAVY_IDX)]).any():
                return
            if rdbe_of(cc) > rdbe_q + 0.5:
                return
            cs = Chem.MolToSmiles(cm, isomericSmiles=False, canonical=True)
        except Exception:
            return
        if cs in seen_in_donor:
            return
        seen_in_donor.add(cs)
        if cs not in votes:
            votes[cs] = [1, dr, nh, cm]
        else:
            votes[cs][0] += 1
            votes[cs][1] = min(votes[cs][1], dr)

    for dr, smi in donor_smiles:
        try:
            dm = Chem.MolFromSmiles(smi)
            if dm is None:
                continue
            Chem.RemoveStereochemistry(dm)
        except Exception:
            continue
        seen_d: set[str] = set()
        with contextlib.suppress(Exception):
            register(MurckoScaffold.GetScaffoldForMol(dm), dr, seen_d)
        with contextlib.suppress(Exception):
            register(_peel_leaves(dm, rounds=1, min_nh=min_nh), dr, seen_d)
        if deep_strip:
            with contextlib.suppress(Exception):
                register(_peel_leaves(dm, rounds=2, min_nh=min_nh), dr, seen_d)
        for b in dm.GetBonds():
            if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
                continue
            try:
                em = Chem.FragmentOnBonds(dm, [b.GetIdx()], addDummies=True)
                frags = Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True)
            except Exception:
                continue
            for f in frags:
                if f.GetNumHeavyAtoms() < min_nh:
                    continue
                rw = Chem.RWMol(f)
                d_idx = next((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0), -1)
                if d_idx >= 0:
                    rw.RemoveAtom(d_idx)
                    try:
                        cm = rw.GetMol()
                        Chem.RemoveStereochemistry(cm)
                        Chem.SanitizeMol(cm)
                        register(cm, dr, seen_d)
                    except Exception:
                        pass

    ranked = sorted(votes.items(), key=lambda kv: (-kv[1][0], kv[1][1], -kv[1][2]))
    return [(cs, v[3], v[0], v[1]) for cs, v in ranked[:max_cores]]


def extract_two_tier_cores(
    donor_smiles: list[tuple[int, str]],
    f_q: np.ndarray,
    *,
    max_cores: int = 8,
    close_frac: float = 0.40,
    deep_frac: float = 0.35,
) -> list[tuple[str, Chem.Mol, int, int]]:
    """2-tier strictly non-oracle core bank (`max_cores // 2` close cores + `max_cores - close` deep cores,
    deduplicated): preserves high-precision close donor cores (`min_frac=0.40, deep_strip=False`) so smaller
    2-layer-peeled deep cores (`min_frac=0.35, deep_strip=True`) never evict them out of top-K."""
    close_all = extract_non_oracle_cores(donor_smiles, f_q, max_cores=max_cores, min_frac=close_frac, deep_strip=False)
    deep_all = extract_non_oracle_cores(donor_smiles, f_q, max_cores=max_cores, min_frac=deep_frac, deep_strip=True)
    n_close = max_cores // 2
    picked: list[tuple[str, Chem.Mol, int, int]] = []
    seen: set[str] = set()
    for item in close_all[:n_close]:
        seen.add(item[0])
        picked.append(item)
    for item in deep_all:
        if len(picked) >= max_cores:
            break
        if item[0] not in seen:
            seen.add(item[0])
            picked.append(item)
    for item in close_all[n_close:]:
        if len(picked) >= max_cores:
            break
        if item[0] not in seen:
            seen.add(item[0])
            picked.append(item)
    return picked
