from __future__ import annotations

from collections import Counter

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from casmi.models.generate import edit_beam, switch

_M1_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=2048)


def _atom_env_counts(mol: Chem.Mol) -> tuple[Counter[int], dict[int, set[int]]]:
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    _M1_GEN.GetSparseCountFingerprint(mol, additionalOutput=ao)
    info = ao.GetBitInfoMap()
    counts: Counter[int] = Counter()
    atom_bits: dict[int, set[int]] = {}
    for bit_id, occs in info.items():
        counts[bit_id] = len(occs)
        for atom_idx, _rad in occs:
            atom_bits.setdefault(atom_idx, set()).add(bit_id)
    return counts, atom_bits


def changed_parent_atoms(parent_mol: Chem.Mol, parent_counts: Counter[int], parent_atom_bits: dict[int, set[int]], child_smi: str) -> list[int]:
    cmol = Chem.MolFromSmiles(child_smi)
    if cmol is None:
        return []
    c_counts, _ = _atom_env_counts(cmol)
    lost_bits = {b for b, cnt in parent_counts.items() if cnt > c_counts.get(b, 0)}
    if not lost_bits:
        return []
    n_atoms = parent_mol.GetNumAtoms()
    touched = [a for a in range(n_atoms) if parent_atom_bits.get(a, set()) & lost_bits]
    return touched


def score_children_shift_sites(
    parent_smi: str,
    child_smis: list[str],
    q_peaks: np.ndarray,
    d_peaks: np.ndarray,
    q_pmz: float,
    delta_m: float,
    q_adduct: str,
    d_adduct: str,
) -> np.ndarray:
    n = len(child_smis)
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or not parent_smi:
        return out
    graph = edit_beam.parent_graph(parent_smi)
    pmol = Chem.MolFromSmiles(parent_smi)
    if graph is None or pmol is None or len(graph) != pmol.GetNumAtoms():
        return out
    sites = edit_beam.shift_sites(graph, q_peaks, d_peaks, q_pmz, delta_m, q_adduct, d_adduct)
    if not np.any(sites != 0.0):
        return out
    p_counts, p_atom_bits = _atom_env_counts(pmol)
    for i, csmi in enumerate(child_smis):
        touched = changed_parent_atoms(pmol, p_counts, p_atom_bits, csmi)
        if touched:
            out[i] = float(sites[np.asarray(touched, dtype=np.int64)].mean())
    return out


def expand_graph_switches(
    seed_smiles: list[str],
    ref_smiles: list[str],
    *,
    max_per_seed: int = 12,
    max_out: int = 48,
    max_atoms: int = 38,
) -> list[tuple[str, str]]:
    refs = edit_beam.graph_refs(ref_smiles[:12] if ref_smiles else seed_smiles[:4])
    seen_smi: set[str] = set()
    out: list[tuple[str, str]] = []
    for smi in seed_smiles:
        if not smi or len(smi) > 100:
            continue
        g = edit_beam.parent_graph(smi)
        if g is None or len(g) < 5 or len(g) > max_atoms:
            continue
        parent_id = int(switch.wl_hash(g.element, g.hs, g.bonds))
        sw, hashes, sim, _ = switch.expand(g.element, g.hs, g.bonds, refs)
        if len(sw) == 0:
            continue
        order = np.argsort(-sim, kind="stable")
        seen_h = {parent_id}
        emitted = 0
        for idx in order.tolist():
            h = int(hashes[idx])
            if h in seen_h:
                continue
            seen_h.add(h)
            ok, bonds, hs = switch.apply_switch(g.bonds, g.hs, *sw[idx, 3:])
            if not ok:
                continue
            csmi = switch.to_smiles(switch.Graph(g.element, hs, bonds))
            if not csmi or csmi == smi or csmi in seen_smi:
                continue
            seen_smi.add(csmi)
            out.append((csmi, "switch"))
            emitted += 1
            if emitted >= max_per_seed or len(out) >= max_out:
                break
        if len(out) >= max_out:
            break
    return out
