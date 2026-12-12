"""Track G: Per-Atom MCS Correctness (Atom-pLDDT) Head & Trained Error-Map Search.

Pure supervised AlphaFold-style per-atom confidence (`y_atom in [0, 1]`: exact Maximum Common
Substructure membership of candidate heavy atom `a` with truth `G*`), attached onto frozen
`SpecUni v29` (`clean_head1_math=True`, `use_real_frag_atoms=True`) with an explicit
anti-shortcut mass-matched shuffled-spectrum control loss.
"""

from __future__ import annotations

from casmi.plddt.mcs_data import (
    compute_mcs_atom_mask,
    mol_from_packed,
)

__all__ = [
    "compute_mcs_atom_mask",
    "mol_from_packed",
]
