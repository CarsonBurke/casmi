import numpy as np

INCHI_BONDED = (1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 52, 53, 54, 85, 86)
METAL = np.ones(128, np.bool_)
METAL[list(INCHI_BONDED)] = False
