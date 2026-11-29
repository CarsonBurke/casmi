"""Zero-RDKit-hotpath graph feature & Weisfeiler-Lehman count-FP extraction from packed MolStore arrays.

Reads directly from the standard packed `(atom_feat, atom_off, bonds, bond_feat, bond_off)` layout shared by
`data/molstore/corpus/`, `w1-packed/packed/`, `np500-db/right/packed/`, and `eval/h1/packed/`.
Atom feature columns (`casmi.molstore.atom_features`):
  0: element index (`casmi.chem.ELEMENT_INDEX`: C=0, H=1, N=2, O=3, P=4, S=5, F=6, Cl=7, Br=8, I=9, ...)
  1: degree (capped 6)
  2: total_Hs (capped 4)
  3: formal_charge + 2 (0..4 -> -2..+2)
  4: is_aromatic (0/1)
  5: ring_count (capped 3)
  6: ring_min_size (0 or 3..9)
  7: hybridization (0=other, 1=SP, 2=SP2, 3=SP3, 4=SP3D/SP3D2)
  8: total_valence (capped 6)
Bond feature columns (`casmi.molstore.bond_features`):
  0: bond_type (1=SINGLE, 2=DOUBLE, 3=TRIPLE, 4=AROMATIC)
  1: is_conjugated (0/1)
  2: is_in_ring (0/1)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_INDEX

# Element indices from casmi.chem.ELEMENTS
EL_C = int(ELEMENT_INDEX["C"])
EL_H = int(ELEMENT_INDEX["H"])
EL_N = int(ELEMENT_INDEX["N"])
EL_O = int(ELEMENT_INDEX["O"])
EL_P = int(ELEMENT_INDEX["P"])
EL_S = int(ELEMENT_INDEX["S"])
EL_F = int(ELEMENT_INDEX["F"])
EL_CL = int(ELEMENT_INDEX["Cl"])
EL_BR = int(ELEMENT_INDEX["Br"])
EL_I = int(ELEMENT_INDEX["I"])

N_PHYSCHEM = 54
WL_DIM = 4096

PHYSCHEM_NAMES = (
    # Global topology / size / DOF (14)
    "log1p_n_heavy", "n_heavy_s", "n_bonds_s", "n_rings_s", "n_arom_s",
    "arom_frac", "sp3_frac", "sp2_frac", "sp_frac", "rot_bonds_s",
    "rot_frac", "fused_atoms_s", "formal_pos", "formal_neg",
    # Elemental composition (10)
    "n_C_s", "n_N_s", "n_O_s", "n_S_s", "n_P_s",
    "n_F_s", "n_Cl_s", "n_Br_s", "O_to_C", "N_to_C",
    # Acidic protons / [M-H]- drivers (10)
    "n_carboxylic_acid", "n_phenol", "n_aliph_oh", "n_enol_vinyl_oh", "n_sulfo_oh",
    "n_phospho_oh", "n_sulfonamide_nh", "n_amide_nh", "n_imide_nh", "n_acidic_arom_nh",
    # Basic / proton-affinity / [M+H]+ drivers (9)
    "n_prim_aliph_amine", "n_sec_aliph_amine", "n_tert_aliph_amine", "n_quat_n", "n_aniline",
    "n_basic_arom_n", "n_guanidine_amidine", "n_tert_amide", "n_urea_carbamate",
    # Chelation / adduct & CID lability motifs (11)
    "n_ester_acyclic", "n_lactone_cyclic", "n_ketone_aldehyde", "n_ether", "n_glycosidic_acetal",
    "n_vicinal_diol", "n_beta_dioxygen", "n_sulfone_sulfoxide", "n_nitro", "n_nitrile",
    "n_labile_hetero_bonds",
)
assert len(PHYSCHEM_NAMES) == N_PHYSCHEM


@dataclass(frozen=True)
class PackedGraphs:
    """Memory-mapped view of a packed molecule store's graph arrays."""

    atom_feat: np.ndarray
    atom_off: np.ndarray
    bonds: np.ndarray
    bond_feat: np.ndarray
    bond_off: np.ndarray

    @classmethod
    def open(cls, path: Path) -> PackedGraphs:
        p = Path(path)
        return cls(
            atom_feat=np.asarray(np.load(p / "atom_feat.npy", mmap_mode="r")),
            atom_off=np.asarray(np.load(p / "atom_off.npy", mmap_mode="r")),
            bonds=np.asarray(np.load(p / "bonds.npy", mmap_mode="r")),
            bond_feat=np.asarray(np.load(p / "bond_feat.npy", mmap_mode="r")),
            bond_off=np.asarray(np.load(p / "bond_off.npy", mmap_mode="r")),
        )

    def __len__(self) -> int:
        return len(self.atom_off) - 1


def graph_from_smiles(smiles_list: list[str]) -> PackedGraphs:
    """Build in-memory PackedGraphs from SMILES via RDKit (for unit tests and standalone inference)."""
    from rdkit import Chem
    from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT, atom_features, bond_features

    af_parts, b_parts, bf_parts = [], [], []
    a_off = [0]
    b_off = [0]
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            af_parts.append(np.zeros((0, N_ATOM_FEAT), np.int8))
            b_parts.append(np.zeros((0, 2), np.int16))
            bf_parts.append(np.zeros((0, N_BOND_FEAT), np.int8))
            a_off.append(a_off[-1])
            b_off.append(b_off[-1])
        else:
            af = atom_features(mol)
            b, bf = bond_features(mol)
            af_parts.append(af)
            b_parts.append(b)
            bf_parts.append(bf)
            a_off.append(a_off[-1] + len(af))
            b_off.append(b_off[-1] + len(b))
    atom_feat = np.concatenate(af_parts, axis=0) if af_parts else np.zeros((0, N_ATOM_FEAT), np.int8)
    bonds = np.concatenate(b_parts, axis=0) if b_parts else np.zeros((0, 2), np.int16)
    bond_feat = np.concatenate(bf_parts, axis=0) if bf_parts else np.zeros((0, N_BOND_FEAT), np.int8)
    return PackedGraphs(
        atom_feat=atom_feat,
        atom_off=np.asarray(a_off, np.int64),
        bonds=bonds,
        bond_feat=bond_feat,
        bond_off=np.asarray(b_off, np.int64),
    )


@njit(cache=True, nogil=True)
def _mix64(x: np.uint64) -> np.uint64:
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True, nogil=True)
def _extract_single_physchem(af, bnd, bf, out_row):
    """Fill 54 acid-base, chelation, and CID-lability descriptors directly from packed graph arrays."""
    n = af.shape[0]
    m = bnd.shape[0]
    if n == 0:
        return

    # Build lightweight adjacency (max degree <= 8 in organic chemistry; clamp safely)
    max_deg = 8
    adj_n = np.zeros(n, np.int32)
    adj_to = np.zeros((n, max_deg), np.int32)
    adj_bt = np.zeros((n, max_deg), np.int8)
    adj_ring = np.zeros((n, max_deg), np.int8)

    rot_bonds = 0
    labile_hetero = 0
    for e in range(m):
        u = int(bnd[e, 0])
        v = int(bnd[e, 1])
        if u < 0 or u >= n or v < 0 or v >= n:
            continue
        bt = bf[e, 0]
        in_ring = bf[e, 2]
        du = adj_n[u]
        if du < max_deg:
            adj_to[u, du] = v
            adj_bt[u, du] = bt
            adj_ring[u, du] = in_ring
            adj_n[u] = du + 1
        dv = adj_n[v]
        if dv < max_deg:
            adj_to[v, dv] = u
            adj_bt[v, dv] = bt
            adj_ring[v, dv] = in_ring
            adj_n[v] = dv + 1
        # Rotatable bond proxy: acyclic single bond between non-terminal atoms (deg >= 2)
        if bt == 1 and in_ring == 0:
            if af[u, 1] >= 2 and af[v, 1] >= 2:
                rot_bonds += 1
            eu = af[u, 0]
            ev = af[v, 0]
            # Acyclic C-O, C-N, C-S, O-S, O-P, C-P single bond (CID cleavage site)
            if (eu == EL_C and (ev == EL_O or ev == EL_N or ev == EL_S or ev == EL_P)) or (
                ev == EL_C and (eu == EL_O or eu == EL_N or eu == EL_S or eu == EL_P)
            ) or (eu == EL_O and (ev == EL_S or ev == EL_P)) or (ev == EL_O and (eu == EL_S or eu == EL_P)):
                labile_hetero += 1

    # Global & element counts
    n_arom = 0
    n_sp3 = 0
    n_sp2 = 0
    n_sp = 0
    n_fused = 0
    f_pos = 0
    f_neg = 0
    n_C = 0
    n_N = 0
    n_O = 0
    n_S = 0
    n_P = 0
    n_F = 0
    n_Cl = 0
    n_Br = 0

    # Pre-flag carbonyl C, sulfonyl S, phosphoryl P, hydroxyl C
    is_carbonyl_c = np.zeros(n, np.int8)
    is_sulfonyl_s = np.zeros(n, np.int8)
    is_phosphoryl_p = np.zeros(n, np.int8)
    has_oh = np.zeros(n, np.int8)
    has_any_o = np.zeros(n, np.int8)

    for i in range(n):
        el = af[i, 0]
        fc = int(af[i, 3]) - 2
        if af[i, 4] > 0:
            n_arom += 1
        if af[i, 5] >= 2:
            n_fused += 1
        hyb = af[i, 7]
        if hyb == 3:
            n_sp3 += 1
        elif hyb == 2:
            n_sp2 += 1
        elif hyb == 1:
            n_sp += 1
        if fc > 0:
            f_pos += fc
        elif fc < 0:
            f_neg += -fc
        if el == EL_C:
            n_C += 1
        elif el == EL_N:
            n_N += 1
        elif el == EL_O:
            n_O += 1
        elif el == EL_S:
            n_S += 1
        elif el == EL_P:
            n_P += 1
        elif el == EL_F:
            n_F += 1
        elif el == EL_CL:
            n_Cl += 1
        elif el == EL_BR:
            n_Br += 1

        # Identify C=O, S=O, P=O, and atoms bonded to -OH / any O
        deg = adj_n[i]
        for k in range(deg):
            nb = adj_to[i, k]
            bt = adj_bt[i, k]
            nb_el = af[nb, 0]
            if nb_el == EL_O:
                has_any_o[i] = 1
                if bt == 2 and adj_n[nb] == 1:
                    if el == EL_C:
                        is_carbonyl_c[i] = 1
                    elif el == EL_S:
                        is_sulfonyl_s[i] = 1
                    elif el == EL_P:
                        is_phosphoryl_p[i] = 1
                elif bt == 1 and adj_n[nb] == 1 and af[nb, 2] >= 1:
                    has_oh[i] = 1

    # Motif counters
    n_cooh = 0
    n_phenol = 0
    n_aliph_oh = 0
    n_enol_oh = 0
    n_sulfo_oh = 0
    n_phospho_oh = 0
    n_sulfonamide_nh = 0
    n_amide_nh = 0
    n_imide_nh = 0
    n_acidic_arom_nh = 0

    n_prim_amine = 0
    n_sec_amine = 0
    n_tert_amine = 0
    n_quat_n = 0
    n_aniline = 0
    n_basic_arom_n = 0
    n_guan_amid = 0
    n_tert_amide = 0
    n_urea_carb = 0

    n_ester_acyc = 0
    n_lactone = 0
    n_ket_ald = 0
    n_ether = 0
    n_glyco_acetal = 0
    n_vic_diol = 0
    n_beta_dioxy = 0
    n_sulfone_sulfox = 0
    n_nitro = 0
    n_nitrile = 0

    for i in range(n):
        el = af[i, 0]
        hs = int(af[i, 2])
        fc = int(af[i, 3]) - 2
        arom = af[i, 4]
        hyb = af[i, 7]
        deg = adj_n[i]

        if el == EL_O:
            # Terminal -OH
            if deg == 1 and hs >= 1:
                nb = adj_to[i, 0]
                nb_el = af[nb, 0]
                if nb_el == EL_C:
                    if is_carbonyl_c[nb]:
                        n_cooh += 1
                    elif af[nb, 4] > 0:
                        n_phenol += 1
                    elif af[nb, 7] == 3:
                        n_aliph_oh += 1
                    else:
                        n_enol_oh += 1
                elif nb_el == EL_S and is_sulfonyl_s[nb]:
                    n_sulfo_oh += 1
                elif nb_el == EL_P and is_phosphoryl_p[nb]:
                    n_phospho_oh += 1
            # Bridging -O- (ester, lactone, ether)
            elif deg == 2:
                u0 = adj_to[i, 0]
                u1 = adj_to[i, 1]
                c0 = is_carbonyl_c[u0]
                c1 = is_carbonyl_c[u1]
                if (c0 and not c1 and af[u1, 0] == EL_C) or (c1 and not c0 and af[u0, 0] == EL_C):
                    if adj_ring[i, 0] or adj_ring[i, 1]:
                        n_lactone += 1
                    else:
                        n_ester_acyc += 1
                elif not c0 and not c1 and af[u0, 0] == EL_C and af[u1, 0] == EL_C:
                    n_ether += 1

        elif el == EL_N:
            if fc > 0:
                n_quat_n += 1
            # Count neighbor types
            n_co = 0
            n_so = 0
            n_o_nb = 0
            n_arom_c = 0
            has_triple_c = 0
            for k in range(deg):
                nb = adj_to[i, k]
                bt = adj_bt[i, k]
                if is_carbonyl_c[nb]:
                    n_co += 1
                if is_sulfonyl_s[nb]:
                    n_so += 1
                if af[nb, 0] == EL_O:
                    n_o_nb += 1
                if af[nb, 0] == EL_C and af[nb, 4] > 0:
                    n_arom_c += 1
                if bt == 3 and af[nb, 0] == EL_C:
                    has_triple_c = 1
            if n_o_nb >= 2:
                n_nitro += 1
            elif has_triple_c:
                n_nitrile += 1
            elif arom > 0:
                if hs >= 1:
                    n_acidic_arom_nh += 1
                elif fc <= 0:
                    n_basic_arom_n += 1
            elif n_so > 0:
                if hs >= 1:
                    n_sulfonamide_nh += 1
            elif n_co >= 2:
                if hs >= 1:
                    n_imide_nh += 1
            elif n_co == 1:
                if hs >= 1:
                    n_amide_nh += 1
                else:
                    n_tert_amide += 1
            elif n_arom_c > 0 and fc <= 0:
                n_aniline += 1
            elif hyb == 3 and fc <= 0 and n_o_nb == 0:
                if hs >= 2:
                    n_prim_amine += 1
                elif hs == 1:
                    n_sec_amine += 1
                elif deg == 3:
                    n_tert_amine += 1

        elif el == EL_C:
            if is_carbonyl_c[i]:
                n_hetero_sgl = 0
                n_n_sgl = 0
                for k in range(deg):
                    nb = adj_to[i, k]
                    bt = adj_bt[i, k]
                    if bt == 1:
                        nb_el = af[nb, 0]
                        if nb_el == EL_N or nb_el == EL_O:
                            n_hetero_sgl += 1
                        if nb_el == EL_N:
                            n_n_sgl += 1
                if n_hetero_sgl == 0:
                    n_ket_ald += 1
                elif n_hetero_sgl >= 2 and n_n_sgl >= 1:
                    n_urea_carb += 1
            elif hyb == 2 and arom == 0:
                # Guanidine / amidine C bonded to >=2 N's
                n_nb_n = 0
                for k in range(deg):
                    if af[adj_to[i, k], 0] == EL_N:
                        n_nb_n += 1
                if n_nb_n >= 2:
                    n_guan_amid += 1
            elif hyb == 3:
                # Glycosidic / acetal / ketal C bonded to >=2 O's
                n_nb_o = 0
                for k in range(deg):
                    if af[adj_to[i, k], 0] == EL_O:
                        n_nb_o += 1
                if n_nb_o >= 2:
                    n_glyco_acetal += 1

            # Vicinal diol & beta-dioxygen (chelation pockets: C-C where both carry OH / O)
            if has_oh[i] or has_any_o[i]:
                for k in range(deg):
                    nb = adj_to[i, k]
                    if nb > i and af[nb, 0] == EL_C:
                        if has_oh[i] and has_oh[nb]:
                            n_vic_diol += 1
                        if has_any_o[i] and has_any_o[nb]:
                            n_beta_dioxy += 1

        elif el == EL_S and is_sulfonyl_s[i] and not has_oh[i]:
            n_sulfone_sulfox += 1

    # Number of rings via Euler characteristic (n_bonds - n_atoms + 1 for connected, clamped >= 0)
    n_rings = max(0, m - n + 1)
    inv_n = 1.0 / float(n)
    inv_m = 1.0 / float(max(1, m))
    inv_c = 1.0 / float(max(1, n_C))

    out_row[0] = np.log1p(float(n))
    out_row[1] = float(n) / 50.0
    out_row[2] = float(m) / 50.0
    out_row[3] = float(n_rings) / 8.0
    out_row[4] = float(n_arom) / 30.0
    out_row[5] = float(n_arom) * inv_n
    out_row[6] = float(n_sp3) * inv_n
    out_row[7] = float(n_sp2) * inv_n
    out_row[8] = float(n_sp) * inv_n
    out_row[9] = float(rot_bonds) / 15.0
    out_row[10] = float(rot_bonds) * inv_m
    out_row[11] = float(n_fused) / 20.0
    out_row[12] = np.log1p(float(f_pos))
    out_row[13] = np.log1p(float(f_neg))

    out_row[14] = float(n_C) / 30.0
    out_row[15] = float(n_N) / 10.0
    out_row[16] = float(n_O) / 15.0
    out_row[17] = float(n_S) / 4.0
    out_row[18] = float(n_P) / 3.0
    out_row[19] = float(n_F) / 6.0
    out_row[20] = float(n_Cl) / 4.0
    out_row[21] = float(n_Br) / 3.0
    out_row[22] = min(3.0, float(n_O) * inv_c)
    out_row[23] = min(3.0, float(n_N) * inv_c)

    out_row[24] = np.log1p(float(n_cooh))
    out_row[25] = np.log1p(float(n_phenol))
    out_row[26] = np.log1p(float(n_aliph_oh))
    out_row[27] = np.log1p(float(n_enol_oh))
    out_row[28] = np.log1p(float(n_sulfo_oh))
    out_row[29] = np.log1p(float(n_phospho_oh))
    out_row[30] = np.log1p(float(n_sulfonamide_nh))
    out_row[31] = np.log1p(float(n_amide_nh))
    out_row[32] = np.log1p(float(n_imide_nh))
    out_row[33] = np.log1p(float(n_acidic_arom_nh))

    out_row[34] = np.log1p(float(n_prim_amine))
    out_row[35] = np.log1p(float(n_sec_amine))
    out_row[36] = np.log1p(float(n_tert_amine))
    out_row[37] = np.log1p(float(n_quat_n))
    out_row[38] = np.log1p(float(n_aniline))
    out_row[39] = np.log1p(float(n_basic_arom_n))
    out_row[40] = np.log1p(float(n_guan_amid))
    out_row[41] = np.log1p(float(n_tert_amide))
    out_row[42] = np.log1p(float(n_urea_carb))

    out_row[43] = np.log1p(float(n_ester_acyc))
    out_row[44] = np.log1p(float(n_lactone))
    out_row[45] = np.log1p(float(n_ket_ald))
    out_row[46] = np.log1p(float(n_ether))
    out_row[47] = np.log1p(float(n_glyco_acetal))
    out_row[48] = np.log1p(float(n_vic_diol))
    out_row[49] = np.log1p(float(n_beta_dioxy))
    out_row[50] = np.log1p(float(n_sulfone_sulfox))
    out_row[51] = np.log1p(float(n_nitro))
    out_row[52] = np.log1p(float(n_nitrile))
    out_row[53] = np.log1p(float(labile_hetero))


@njit(cache=True, nogil=True)
def _extract_batch_numba(atom_feat, atom_off, bonds, bond_feat, bond_off, rows, wl_dim):
    """Extract 54 PhysChem descriptors and CSR WL r0-r3 count-FP for `rows` with zero RDKit calls."""
    n_rows = len(rows)
    phys = np.zeros((n_rows, N_PHYSCHEM), np.float32)

    # First pass: compute physchem + upper-bound WL entries (4 * n_atoms per molecule, capped by wl_dim)
    # Use a compact fixed per-molecule hash buffer then emit unique sorted bins
    wl_counts = np.zeros(n_rows, np.int64)
    total_atoms = 0
    for r in range(n_rows):
        idx = rows[r]
        n = int(atom_off[idx + 1] - atom_off[idx])
        total_atoms += n
    # Allocate generous upper bound: at most 4 * total_atoms entries (deduplicated per mol)
    # To avoid huge RAM on 1M rows, chunking is handled in Python wrapper!
    max_entries = max(1, 4 * total_atoms)
    out_idx = np.empty(max_entries, np.uint16)
    out_val = np.empty(max_entries, np.float32)
    out_off = np.zeros(n_rows + 1, np.int64)

    mask = np.uint64(wl_dim - 1)
    cursor = 0
    # Scratch for per-molecule WL hashing (max 256 atoms)
    max_deg = 8

    for r in range(n_rows):
        idx = rows[r]
        a0 = int(atom_off[idx])
        a1 = int(atom_off[idx + 1])
        b0 = int(bond_off[idx])
        b1 = int(bond_off[idx + 1])
        n = a1 - a0
        m = b1 - b0
        if n <= 0:
            out_off[r + 1] = cursor
            continue

        af = atom_feat[a0:a1]
        bnd = bonds[b0:b1]
        bf = bond_feat[b0:b1]

        _extract_single_physchem(af, bnd, bf, phys[r])

        # Build adjacency for WL r0..r3
        adj_n = np.zeros(n, np.int32)
        adj_to = np.zeros((n, max_deg), np.int32)
        adj_bt = np.zeros((n, max_deg), np.uint64)
        for e in range(m):
            u = int(bnd[e, 0])
            v = int(bnd[e, 1])
            if u < 0 or u >= n or v < 0 or v >= n:
                continue
            bc = np.uint64(int(bf[e, 0]) + 8 * int(bf[e, 1]) + 16 * int(bf[e, 2]))
            du = adj_n[u]
            if du < max_deg:
                adj_to[u, du] = v
                adj_bt[u, du] = bc
                adj_n[u] = du + 1
            dv = adj_n[v]
            if dv < max_deg:
                adj_to[v, dv] = u
                adj_bt[v, dv] = bc
                adj_n[v] = dv + 1

        cur = np.empty(n, np.uint64)
        nxt = np.empty(n, np.uint64)
        raw_bins = np.empty(4 * n, np.int32)
        rb = 0
        for i in range(n):
            # Pack 9 atom features into initial 64-bit invariant
            h = np.uint64(int(af[i, 0]) & 0xFF)
            h = (h << np.uint64(4)) ^ np.uint64(int(af[i, 1]) & 0xF)
            h = (h << np.uint64(4)) ^ np.uint64(int(af[i, 2]) & 0xF)
            h = (h << np.uint64(4)) ^ np.uint64(int(af[i, 3]) & 0xF)
            h = (h << np.uint64(2)) ^ np.uint64(int(af[i, 4]) & 0x3)
            h = (h << np.uint64(3)) ^ np.uint64(int(af[i, 5]) & 0x7)
            h = (h << np.uint64(4)) ^ np.uint64(int(af[i, 6]) & 0xF)
            h = (h << np.uint64(3)) ^ np.uint64(int(af[i, 7]) & 0x7)
            h = (h << np.uint64(4)) ^ np.uint64(int(af[i, 8]) & 0xF)
            h = _mix64(h ^ np.uint64(0x9E3779B97F4A7C15))
            cur[i] = h
            raw_bins[rb] = int(h & mask)
            rb += 1

        nbr_buf = np.empty(max_deg, np.uint64)
        for rad in range(1, 4):
            rad_salt = np.uint64(rad * 0x517CC1B727220A95)
            for i in range(n):
                deg = adj_n[i]
                for k in range(deg):
                    nb = adj_to[i, k]
                    nbr_buf[k] = _mix64(cur[nb] ^ (adj_bt[i, k] * np.uint64(0x9E3779B97F4A7C15)))
                # Insertion sort small neighbor array (deg <= 8)
                for a in range(1, deg):
                    key = nbr_buf[a]
                    b = a - 1
                    while b >= 0 and nbr_buf[b] > key:
                        nbr_buf[b + 1] = nbr_buf[b]
                        b -= 1
                    nbr_buf[b + 1] = key
                h = _mix64(cur[i] ^ rad_salt)
                for k in range(deg):
                    h = _mix64(h ^ (nbr_buf[k] + np.uint64(k + 1) * np.uint64(0x9E3779B97F4A7C15)))
                nxt[i] = h
                raw_bins[rb] = int(h & mask)
                rb += 1
            for i in range(n):
                cur[i] = nxt[i]

        # Sort raw_bins[0:rb] and run-length encode to sparse (idx, log1p(count))
        sub = raw_bins[:rb]
        sub.sort()
        i = 0
        while i < rb:
            bval = sub[i]
            cnt = 1
            while i + cnt < rb and sub[i + cnt] == bval:
                cnt += 1
            out_idx[cursor] = np.uint16(bval)
            out_val[cursor] = np.float32(np.log1p(float(cnt)))
            cursor += 1
            i += cnt
        out_off[r + 1] = cursor

    return phys, out_off, out_idx[:cursor], out_val[:cursor]


def extract_physchem_and_wl(
    graphs: PackedGraphs,
    rows: np.ndarray,
    wl_dim: int = WL_DIM,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(phys [N, 54], wl_off [N+1], wl_idx [E], wl_val [E])` in bounded memory chunks."""
    rows = np.asarray(rows, np.int64)
    n = len(rows)
    if n == 0:
        return (
            np.zeros((0, N_PHYSCHEM), np.float32),
            np.zeros(1, np.int64),
            np.zeros(0, np.uint16),
            np.zeros(0, np.float32),
        )
    max_store = len(graphs)
    if int(rows.min()) < 0 or int(rows.max()) >= max_store:
        raise IndexError(f"row index out of bounds [0, {max_store}): min={int(rows.min())}, max={int(rows.max())}")
    if n <= chunk_size:
        return _extract_batch_numba(
            graphs.atom_feat, graphs.atom_off, graphs.bonds, graphs.bond_feat, graphs.bond_off, rows, wl_dim
        )
    phys_parts, idx_parts, val_parts = [], [], []
    off_parts = [np.zeros(1, np.int64)]
    total = 0
    for s in range(0, n, chunk_size):
        p, o, ix, vl = _extract_batch_numba(
            graphs.atom_feat,
            graphs.atom_off,
            graphs.bonds,
            graphs.bond_feat,
            graphs.bond_off,
            rows[s : s + chunk_size],
            wl_dim,
        )
        phys_parts.append(p)
        off_parts.append(o[1:] + total)
        idx_parts.append(ix)
        val_parts.append(vl)
        total += len(ix)
    return (
        np.concatenate(phys_parts, axis=0),
        np.concatenate(off_parts, axis=0),
        np.concatenate(idx_parts, axis=0),
        np.concatenate(val_parts, axis=0),
    )


@njit(cache=True, nogil=True)
def collate_graphs_numba(atom_feat, atom_off, bonds, bond_feat, bond_off, rows):
    """Pack a batch of molecules into flat PyG-style tensors `(atom_feat, atom_batch, edge_index, edge_feat)`."""
    n_rows = len(rows)
    tot_a = 0
    tot_b = 0
    for r in range(n_rows):
        idx = rows[r]
        tot_a += int(atom_off[idx + 1] - atom_off[idx])
        tot_b += int(bond_off[idx + 1] - bond_off[idx])

    out_af = np.empty((tot_a, atom_feat.shape[1]), np.int8)
    out_batch = np.empty(tot_a, np.int32)
    # Undirected edges: 2 * tot_b directed edges
    out_src = np.empty(2 * tot_b, np.int32)
    out_dst = np.empty(2 * tot_b, np.int32)
    out_ef = np.empty((2 * tot_b, bond_feat.shape[1]), np.int8)

    ac = 0
    ec = 0
    for r in range(n_rows):
        idx = rows[r]
        a0 = int(atom_off[idx])
        a1 = int(atom_off[idx + 1])
        b0 = int(bond_off[idx])
        b1 = int(bond_off[idx + 1])
        na = a1 - a0
        nb = b1 - b0
        for i in range(na):
            for c in range(atom_feat.shape[1]):
                out_af[ac + i, c] = atom_feat[a0 + i, c]
            out_batch[ac + i] = r
        for e in range(nb):
            u = int(bonds[b0 + e, 0])
            v = int(bonds[b0 + e, 1])
            if u < 0 or u >= na or v < 0 or v >= na:
                continue
            out_src[ec] = ac + u
            out_dst[ec] = ac + v
            out_src[ec + 1] = ac + v
            out_dst[ec + 1] = ac + u
            for c in range(bond_feat.shape[1]):
                fv = bond_feat[b0 + e, c]
                out_ef[ec, c] = fv
                out_ef[ec + 1, c] = fv
            ec += 2
        ac += na
    return out_af, out_batch, out_src[:ec], out_dst[:ec], out_ef[:ec]
