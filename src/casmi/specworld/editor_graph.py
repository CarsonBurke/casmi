"""Native-order, exact-formula graph actions and graph packing for the SpecWorld editor."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import islice, zip_longest

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from casmi.chem import ELEMENT_INDEX, ELEMENTS, formula_vector, hill, metric_keys, parse_formula
from casmi.e2s.kpack import _pair_codes
from casmi.forward.reference import wl_hashes
from casmi.generate.cuts import HYDROGEN, Cut, complement, couple, cut_pieces, sites
from casmi.generate.edits import GROUPS
from casmi.molstore import N_ATOM_FEAT, MolStore, atom_features, bond_features, mol_cache
from casmi.specworld.contracts import EditProposal, MolBatch

_FP_WIDTH = 64
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=_FP_WIDTH)
ACTION_DIM = 3 * len(ELEMENTS) + 5 + _FP_WIDTH
_ZERO_COUNTS = (0,) * len(ELEMENTS)
_BOND_SHIFT = {Chem.BondType.SINGLE: (Chem.BondType.DOUBLE, -2), Chem.BondType.DOUBLE: (Chem.BondType.SINGLE, 2)}


@dataclass(frozen=True)
class EditorAction:
    seed_index: int
    atom_index: int
    formula_id: int
    smiles: str
    key: str
    features: tuple[float, ...]


@dataclass(frozen=True)
class _NativeCut:
    atom: int
    removed: int
    kept: tuple[int, ...]
    cut: Cut


@lru_cache(maxsize=4096)
def _element_counts(formula: str) -> tuple[int, ...]:
    counts = parse_formula(formula)
    if not counts or set(counts) - set(ELEMENTS) or min(counts.values()) <= 0 or max(counts.values()) >= 32768:
        raise ValueError(f"unsupported editor formula {formula!r}")
    return tuple(map(int, formula_vector(counts)))


def _formula_ids(formulas: Sequence[str]) -> dict[str, int]:
    groups = {}
    for i, formula in enumerate(formulas):
        _element_counts(formula)
        groups.setdefault(hill(parse_formula(formula)), i)
    return groups


def joint_formula_ids(
    menu: Sequence[Sequence[str]], db_formulas: Sequence[Sequence[str]], valid: torch.Tensor,
) -> torch.Tensor:
    """Use the same physical formula groups for DB and generated candidates."""
    if len(menu) != len(valid) or len(db_formulas) != len(valid):
        raise ValueError("DB formula groups must align with the bag batch")
    labels = torch.full(valid.shape, -1, dtype=torch.long)
    for i, (targets, formulas, mask) in enumerate(zip(menu, db_formulas, valid.detach().cpu().tolist(), strict=True)):
        if len(formulas) != len(mask):
            raise ValueError("DB formulas must align with the candidate axis")
        groups = _formula_ids(targets)
        next_id = len(targets)
        for j, (formula, present) in enumerate(zip(formulas, mask, strict=True)):
            if present:
                _element_counts(formula)
                key = hill(parse_formula(formula))
                if key not in groups:
                    groups[key] = next_id
                    next_id += 1
                labels[i, j] = groups[key]
    return labels.to(valid.device)


def _formula(mol: Chem.Mol) -> str:
    return hill(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))


@lru_cache(maxsize=16_384)
def product_formula(smiles: str) -> str | None:
    """Check the drawing once before it can enter an exact-formula action."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if (mol is None or len(Chem.GetMolFrags(mol)) != 1
            or any(a.GetSymbol() not in ELEMENTS or a.GetNumRadicalElectrons() for a in mol.GetAtoms())):
        return None
    return _formula(mol)


@lru_cache(maxsize=4096)
def _native_seed(smiles: str) -> tuple[Chem.Mol, str, tuple[_NativeCut, ...]] | None:
    # The packed MolStore atom order is the RDKit parse order of this exact drawing.
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if (mol is None or not 0 < mol.GetNumAtoms() <= 128 or len(Chem.GetMolFrags(mol)) != 1
            or any(a.GetSymbol() not in ELEMENTS for a in mol.GetAtoms())):
        return None
    bonds, hydrogens = sites(mol)
    cuts = []
    for i in bonds:
        bond = mol.GetBondWithIdx(i)
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        for part, kept in cut_pieces(mol, bonds=(i,)):
            if part.n_core >= part.n_subs[0]:
                cuts.append(_NativeCut(a if a in kept else b, b if a in kept else a, kept, part))
    for atom in hydrogens:
        for part, kept in cut_pieces(mol, hydrogens=(atom,)):
            cuts.append(_NativeCut(atom, -1, kept, part))
    return mol, _formula(mol), tuple(cuts)


@lru_cache(maxsize=4096)
def _sub_fingerprint(smiles: str) -> tuple[int, ...]:
    mol = Chem.MolFromSmiles(smiles) if smiles and smiles != HYDROGEN else None
    return ((0,) * _FP_WIDTH if mol is None else tuple(map(int, _MORGAN.GetFingerprintAsNumPy(mol))))


@lru_cache(maxsize=1)
def _default_vocabulary() -> dict[str, tuple[str, ...]]:
    groups = defaultdict(list)
    for marked in [f"*{g.smiles}" for g in GROUPS] + ["*N", "*F", "*Cl", "*Br", "*I", "*S", "*C#N", "*CC"]:
        mol = Chem.MolFromSmiles(marked)
        if mol is not None:
            formula = hill(parse_formula(rdMolDescriptors.CalcMolFormula(mol).replace("*", "")))
            groups[formula].append(Chem.MolToSmiles(mol))
    groups["H"].append(HYDROGEN)
    return {f: tuple(dict.fromkeys(subs)) for f, subs in groups.items()}


def _pair_matrix(atoms, bonds, types):
    code = np.empty(len(atoms) ** 2, np.uint8)
    _pair_codes(np.array([len(atoms)]), np.array([0, len(bonds)]), bonds, types,
                np.array([0, len(code)]), code)
    return code.reshape(len(atoms), len(atoms))


def _check_native_order(mol: Chem.Mol, b: int, k: int, batch: MolBatch) -> None:
    mask = batch.atom_mask[b, k].numpy()
    atoms = atom_features(mol)
    bonds, feats = bond_features(mol)
    n = len(atoms)
    if (not mask[:n].all() or mask[n:].any()
            or not np.array_equal(atoms, batch.atom_feat[b, k, :n].numpy())
            or not np.array_equal(_pair_matrix(atoms, bonds, feats[:, 0]), batch.bond_type[b, k, :n, :n].numpy())):
        raise ValueError(f"seed ({b}, {k}) has a different packed atom order or topology")


def _sanitize(mol: Chem.Mol) -> str | None:
    try:
        Chem.SanitizeMol(mol)
    except (ValueError, RuntimeError):
        return None
    if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return None
    return Chem.MolToSmiles(mol)


def _relocate(mol: Chem.Mol, cut: _NativeCut, host: int) -> str | None:
    edited = Chem.RWMol(mol)
    edited.RemoveBond(cut.atom, cut.removed)
    edited.AddBond(host, cut.removed, Chem.BondType.SINGLE)
    for idx, change in ((cut.atom, 1), (host, -1)):
        atom = edited.GetAtomWithIdx(idx)
        if atom.GetNumExplicitHs() or atom.GetNoImplicit():
            atom.SetNumExplicitHs(max(0, atom.GetNumExplicitHs() + change))
    return _sanitize(edited)


def _redox(mol: Chem.Mol, seed_counts, needed):
    for bond in mol.GetBonds():
        shift = _BOND_SHIFT.get(bond.GetBondType())
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if shift is None or not {a.GetSymbol(), b.GetSymbol()} <= {"C", "N", "O"}:
            continue
        new_bond, n_hydrogens = shift
        target = list(seed_counts)
        target[ELEMENT_INDEX["H"]] += n_hydrogens
        formula = needed.get(tuple(target))
        if formula is None or any(at.GetFormalCharge() or at.GetIsAromatic() for at in (a, b)):
            continue
        if n_hydrogens < 0 and any(not at.GetTotalNumHs() for at in (a, b)):
            continue
        rw = Chem.RWMol(mol)
        rw.GetBondWithIdx(bond.GetIdx()).SetBondType(new_bond)
        for i in (a.GetIdx(), b.GetIdx()):
            atom = rw.GetAtomWithIdx(i)
            atom.SetNoImplicit(False)
            atom.SetNumExplicitHs(0)
        yield a.GetIdx(), formula, _sanitize(rw), "", "", "", 2, 1.0, 0.0


def _edits(mol, seed_formula, cuts, targets, vocabulary, per_site, open_site):
    needed = {_element_counts(formula): formula for formula in targets}
    yield from _redox(mol, _element_counts(seed_formula), needed)
    n = mol.GetNumAtoms()
    distances = Chem.GetDistanceMatrix(mol) if seed_formula in targets else None
    for c in cuts:
        if not open_site(c.atom):
            continue
        part = c.cut
        old_formula = part.sub_formulas[0]
        old = part.subs[0]
        if distances is not None and c.removed >= 0:
            hosts = (i for i in c.kept if i != c.atom and mol.GetAtomWithIdx(i).GetTotalNumHs() > 0)
            # Nearby moves are the local same-formula prior and bound the chemistry work.
            for i in sorted(hosts, key=lambda i: (distances[c.atom, i], i))[:per_site]:
                if not open_site(c.atom):
                    break
                yield (c.atom, seed_formula, _relocate(mol, c, i), old_formula, old_formula, old, 1,
                       part.n_core / n, float(distances[c.atom, i]))
        for target in targets:
            remaining = complement(target, part.core_formula)
            if not remaining:
                continue
            admissible = (sub for sub in vocabulary.get(remaining, ()) if sub != old)
            for sub in islice(admissible, per_site):
                if not open_site(c.atom):
                    break
                yield c.atom, target, couple(part.core, (sub,)), old_formula, remaining, sub, 0, part.n_core / n, 0.0


def _action_features(seed, target, lost, gained, sub, kind, retained, distance) -> tuple[float, ...]:
    delta = tuple(a - b for a, b in zip(_element_counts(target), _element_counts(seed), strict=True))
    removed = _element_counts(lost) if lost else _ZERO_COUNTS
    added = _element_counts(gained) if gained else _ZERO_COUNTS
    return (*delta, *removed, *added, *(float(i == kind) for i in range(3)), retained, distance, *_sub_fingerprint(sub))


def build_editor_actions(
    seed_smiles: Sequence[Sequence[str]],
    target_formulas: Sequence[Sequence[str]],
    *,
    vocab: Mapping[str, Sequence[str]] | None = None,
    max_actions_per_site: int = 12,
    max_actions_per_query: int = 768,
    seed_batch: MolBatch | None = None,
    workers: int = 1,
) -> list[list[EditorAction]]:
    """Build native-indexed single-graft, relocation and redox choices using only blind seeds and formula menus."""
    if len(seed_smiles) != len(target_formulas) or min(max_actions_per_site, max_actions_per_query, workers) < 1:
        raise ValueError("invalid editor action batch or budget")
    if seed_batch is not None:
        seed_batch.validate()
        shape = seed_batch.cand_valid.shape
        if shape[0] != len(seed_smiles) or any(len(row) != shape[1] for row in seed_smiles):
            raise ValueError("seed strings do not match the MolBatch axes")
        seed_batch = replace(seed_batch, atom_feat=seed_batch.atom_feat.detach().float().cpu(),
                             atom_mask=seed_batch.atom_mask.cpu(), bond_type=seed_batch.bond_type.cpu(),
                             cand_valid=seed_batch.cand_valid.cpu())

    pending, seeds = [], []
    for b, (drawings, formulas) in enumerate(zip(seed_smiles, target_formulas, strict=True)):
        targets = _formula_ids(formulas)
        native = [_native_seed(s) if seed_batch is None or seed_batch.cand_valid[b, k] else None
                  for k, s in enumerate(drawings)]
        pool = {f: list(subs) for f, subs in _default_vocabulary().items()}
        by_site = defaultdict(dict)
        seed_set = set()
        for k, item in enumerate(native):
            if item is not None:
                mol, _, cuts = item
                if seed_batch is not None:
                    _check_native_order(mol, b, k, seed_batch)
                seed_set.add(Chem.MolToSmiles(mol))
                for c in cuts:
                    pool.setdefault(c.cut.sub_formulas[0], []).append(c.cut.subs[0])
            elif seed_batch is not None and seed_batch.cand_valid[b, k]:
                raise ValueError(f"seed ({b}, {k}) is marked valid without a supported drawing")
        if vocab is not None:
            for formula, entries in vocab.items():
                pool.setdefault(formula, []).extend(entries)
        pool = {f: tuple(dict.fromkeys(subs)) for f, subs in pool.items()}
        for k, item in enumerate(native):
            if item is None:
                continue
            mol, seed_formula, cuts = item
            attempted = Counter()

            def open_site(atom, seed_index=k, counts=attempted, candidates=by_site):
                return (counts[atom] < 4 * max_actions_per_site
                        and len(candidates.get((seed_index, atom), ())) < max_actions_per_site)

            for atom, target, smi, lost, gained, sub, kind, retained, distance in _edits(
                mol, seed_formula, cuts, targets, pool, max_actions_per_site, open_site,
            ):
                attempted[atom] += 1
                actions = by_site[k, atom]
                if smi is None or smi in seed_set or smi in actions or len(actions) >= max_actions_per_site:
                    continue
                if product_formula(smi) != target:
                    continue
                actions[smi] = EditorAction(k, atom, targets[target], smi, "",
                                            _action_features(seed_formula, target, lost, gained, sub, kind,
                                                             retained, distance))
        interleaved = (item for layer in zip_longest(*(site.values() for site in by_site.values()))
                       for item in layer if item is not None)
        pending.append(list(islice(interleaved, max_actions_per_query)))
        seeds.append(tuple(sorted(seed_set)))

    all_smiles = list(dict.fromkeys(
        [s for row in seeds for s in row] + [action.smiles for row in pending for action in row],
    ))
    keys = dict(zip(all_smiles, metric_keys(all_smiles, workers).astype(str), strict=True)) if all_smiles else {}
    result = []
    for candidates, seed_set in zip(pending, seeds, strict=True):
        seen = set()
        excluded = {keys[s] for s in seed_set} | {""}
        rows = []
        for action in candidates:
            key = keys[action.smiles]
            signature = (action.seed_index, action.atom_index, key)
            if key not in excluded and signature not in seen:
                seen.add(signature)
                rows.append(replace(action, key=key))
        result.append(rows)
    return result


def _packed_fragments(store: MolStore, row: int, atoms: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo, hi, order, _, formulas = store.fragments(row)
    keep = order <= 2
    words = (lo[keep], hi[keep]) if atoms > 64 else (lo[keep],)
    bits = np.stack(words, axis=-1).astype("<u8", copy=False)
    mask = np.unpackbits(bits.view(np.uint8), axis=-1, bitorder="little")[:, :atoms].view(bool)
    counts, mass = store.formula_table(row)
    return mask, counts[formulas[keep]], mass[formulas[keep]]


def _pack_width(value: int | None, seen: int, name: str) -> int:
    if value is None:
        return max(1, seen)
    if not value >= max(1, seen):
        raise ValueError(f"{name} padding width {value} cannot fit {seen} generated entries")
    return value


def pack_proposal(
    proposal: EditProposal,
    target_formulas: Sequence[Sequence[str]],
    *,
    wl_radii: int = 3,
    fragments: bool = False,
    atom_width: int | None = None,
    fragment_width: int | None = None,
    workers: int = 1,
    device: torch.device | str | None = None,
) -> tuple[MolBatch, torch.Tensor | None]:
    """Pack offered drawings with the shared store and optionally return Module 2 fragment counts."""
    if (proposal.valid.ndim != 2 or proposal.valid.dtype != torch.bool or wl_radii < 1 or workers < 1
            or (fragment_width is not None and not fragments)):
        raise ValueError("invalid proposal mask or packing options")
    b, k = proposal.valid.shape
    if (len(proposal.smiles) != b or len(target_formulas) != b or any(len(row) != k for row in proposal.smiles)
            or proposal.seed_indices.shape != (b, k) or proposal.seed_indices.dtype != torch.int64
            or proposal.log_probs.shape != (b, k) or not proposal.log_probs.is_floating_point()):
        raise ValueError("proposal drawings, tensor axes and target formulas do not agree")
    valid = proposal.valid.cpu().numpy()
    owners = proposal.seed_indices.cpu().numpy()
    declared = proposal.formula_id
    if declared is not None:
        if declared.shape != (b, k) or declared.dtype != torch.long:
            raise ValueError("proposal formula IDs must have shape (B, K) and dtype int64")
        declared = declared.cpu().numpy()
    if not proposal.log_probs[proposal.valid].isfinite().all():
        raise ValueError("valid proposals require finite log probabilities")
    eligible = {(i, j): proposal.smiles[i][j] for i, j in np.argwhere(valid)}
    drawings = list(dict.fromkeys(eligible.values()))
    keys = dict(zip(drawings, metric_keys(drawings, workers).astype(str), strict=True)) if drawings else {}
    formula_id = np.full((b, k), -1, np.int64)
    groups = [_formula_ids(fs) for fs in target_formulas]
    seen = [set() for _ in range(b)]
    for (i, j), smiles in eligible.items():
        key = keys[smiles]
        if not key or key in seen[i] or (owners[i, j] < 0 and (declared is None or owners[i, j] != -1)):
            raise ValueError(f"proposal ({i}, {j}) has an invalid or repeated key or an invalid seed")
        seen[i].add(key)
        formula = product_formula(smiles)
        group = groups[i].get(formula)
        if group is None:
            raise ValueError(f"proposal ({i}, {j}) has a formula outside the query menu")
        if declared is not None:
            requested = declared[i, j]
            if not 0 <= requested < len(target_formulas[i]) or hill(parse_formula(target_formulas[i][requested])) != formula:
                raise ValueError(f"proposal ({i}, {j}) disagrees with its declared formula ID")
        formula_id[i, j] = group

    records = {}
    if drawings:
        cache = mol_cache()
        rows = cache.rows(drawings, workers=workers)
        store = MolStore(cache)
        for smiles, row in zip(drawings, rows, strict=True):
            atoms = store.atoms(row)
            if not len(atoms):
                raise ValueError(f"proposal drawing {smiles!r} cannot be packed")
            bonds, bond_feats = store.bond_arrays(row)
            codes = _pair_matrix(atoms, bonds, bond_feats[:, 0])
            wl = wl_hashes(atoms, np.asarray(bonds, np.int64), np.asarray(bond_feats[:, 0], np.int64),
                           wl_radii - 1).view(np.int64)
            physics = _packed_fragments(store, row, len(atoms)) if fragments else None
            records[smiles] = atoms, codes, wl, physics

    a = _pack_width(atom_width, max((len(r[0]) for r in records.values()), default=0), "atom")
    atom_feat = np.zeros((b, k, a, N_ATOM_FEAT), np.float32)
    atom_mask = np.zeros((b, k, a), bool)
    bond = np.zeros((b, k, a, a), np.int64)
    wl_hash = np.zeros((b, k, a, wl_radii), np.int64)
    source = np.zeros((b, k, 3), np.float32)
    masks = masses = frag_valid = frag_counts = None
    if fragments:
        f = _pack_width(fragment_width, max((len(r[3][2]) for r in records.values()), default=0), "fragment")
        masks = np.zeros((b, k, f, a), bool)
        masses = np.zeros((b, k, f), np.float64)
        frag_valid = np.zeros((b, k, f), bool)
        frag_counts = np.zeros((b, k, f, len(ELEMENTS)), np.int16)
    for (i, j), smiles in eligible.items():
        atoms, codes, wl, physics = records[smiles]
        n = len(atoms)
        atom_feat[i, j, :n], atom_mask[i, j, :n] = atoms, True
        bond[i, j, :n, :n], wl_hash[i, j, :n] = codes, wl
        if physics is not None:
            mask, counts, mass = physics
            g = len(mass)
            masks[i, j, :g, :n], masses[i, j, :g] = mask, mass
            frag_valid[i, j, :g], frag_counts[i, j, :g] = True, counts

    def tensor(values):
        return None if values is None else torch.from_numpy(values).to(device or proposal.valid.device)

    packed = MolBatch(tensor(atom_feat), tensor(atom_mask), tensor(bond), tensor(wl_hash), tensor(valid),
                      tensor(formula_id), tensor(masks), tensor(masses), tensor(frag_valid), tensor(source))
    packed.validate()
    return packed, tensor(frag_counts)


def proposal_to_molbatch(
    proposal: EditProposal, target_formulas: Sequence[Sequence[str]], **packing_options,
) -> MolBatch:
    """Pack edit proposals as ordinary generated-source candidates."""
    return pack_proposal(proposal, target_formulas, **packing_options)[0]
