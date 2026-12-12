"""Family partition a of the directed-transfer detector."""

from scripts.discovery import poly_folds

NAME = "isoa"
MODULES = (poly_folds, poly_folds.full, *poly_folds.full.MODULES)
EPOCHS = poly_folds.full.EPOCHS
CHECKS = (EPOCHS,)


def make(pin):
    return poly_folds.fit(0, pin)
