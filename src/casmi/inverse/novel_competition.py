"""A common physical evidence scale for censored cross-formula proposals."""

import numpy as np
from scipy.special import logsumexp

from casmi.inverse.completion_hazard import distinct


def unique_prices(scores, alias):
    """Collapse only the rows with repeated metric identities, on each arm's own scores."""
    if scores.ndim != 3 or alias.shape != scores.shape[1:] or alias.dtype.kind != "i":
        raise ValueError("incompatible physical identities")
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("nonfinite active score")
    live = np.where(alias >= 0, scores, -np.inf)
    keys = np.sort(alias, axis=1)
    ambiguous = (keys[:, 1:] >= 0) & (keys[:, 1:] == keys[:, :-1])
    for i in np.flatnonzero(ambiguous.any(1)):
        for a in range(len(live)):
            live[a, i] = distinct(scores[a, i], alias[i])
    return live


def compete(prior_db, db, before, delta, alias):
    """Return before, corrected and mass-preserving prices in catalogue log units.

    The prior writer scores already include the source odds. Removing an
    alias or failing to export a drawing does not redistribute its mass.
    If the catalogue is empty, the corrected writer defines the price axis.
    """
    if (
        prior_db.ndim != 2
        or prior_db.shape != db.shape
        or before.ndim != 3
        or len(db) != len(delta)
        or before.shape[1:] != delta.shape
        or not np.isfinite(delta).all()
        or np.isnan(db).any()
        or np.isposinf(db).any()
        or np.isnan(prior_db).any()
        or np.isposinf(prior_db).any()
        or not np.array_equal(np.isfinite(prior_db), np.isfinite(db))
    ):
        raise ValueError("inconsistent physical observations")
    old = unique_prices(before, alias)
    corrected = unique_prices(before + delta, alias)
    origins = np.zeros((2, len(db)))
    for i, live in enumerate(np.isfinite(db)):
        if live.any():
            origins[0, i] = logsumexp(prior_db[i, live])
            origins[1, i] = logsumexp(db[i, live])
    shift = np.zeros(old.shape[:2])
    active = np.isfinite(old).any(2)
    shift[active] = logsumexp(old[active], axis=1) - logsumexp(corrected[active], axis=1)
    preserved = corrected + (origins[1] + shift)[..., None]
    return old + origins[0, :, None], corrected + origins[0, :, None], preserved
