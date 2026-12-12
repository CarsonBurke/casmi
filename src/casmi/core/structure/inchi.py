"""Which bonds the standard InChI keeps, so which ones every skeleton and composition reading cuts (numpy only, so
that a frozen serving tree can take `casmi.structure.composition` with it alone).

The standard InChI disconnects every bond to an atom outside `INCHI_BONDED` (measured with RDKit's InChI on CC[X]CC
for every X up to Lr, 2026-11-21). A drawing with a metal bonded (CC(=O)O[Na]) and its salt (CC(=O)[O-].[Na+]) have
one metric key, so the skeleton cuts those bonds too.
"""

import numpy as np

INCHI_BONDED = (1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 52, 53, 54, 85, 86)
METAL = np.ones(128, np.bool_)  # by atomic number: the standard InChI cuts its bonds
METAL[list(INCHI_BONDED)] = False
