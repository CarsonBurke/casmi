"""Preflight a proposed outer cohort using owner metadata only.

Use the complete W1 owner axis and *all* panel views, including aliases and
views outside the exact mix. Supply the union of upstream fits (including
null targets), selection reads and prior disclosures on that same axis.
A cumulative interval never refunds a disclosed family. This checks declared
exposure only. It cannot establish that the caller's history is complete.
"""

import numpy as np

from casmi.eval.replay import require
from scripts.posterior.domains import family_union


def _array(values, dtype=None):
    require(not np.ma.isMaskedArray(values), "masked metadata")
    return np.asarray(values, dtype=dtype)


def _families(values):
    # Avoid silently stringifying missing values alongside string IDs.
    values = _array(values, dtype=object)
    require(values.ndim == 1 and values.size > 0, "missing family map")
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values):
        require((values >= 0).all(), "unknown family")
    else:
        require(all(isinstance(v, str) and v and v == v.strip() for v in values), "unknown family")
    return values


def require_clean_candidate(original, view_qids, view_families, *, held, fit, selection, disclosed):
    """Reject the entire proposed cohort on overlap. Never trim it after selection.

    Masks are boolean per original owner. Include the whole roster behind each
    disclosed aggregate, even for failed gates and unpublished losing arms.
    """
    original = _families(original)
    links = _families(view_families)
    qids = _array(view_qids)
    require(
        qids.shape == links.shape
        and qids.dtype.kind in "iu"
        and qids.min() >= 0
        and qids.max() < len(original),
        "invalid panel owner mapping",
    )
    family = family_union(original, qids, links)

    def mask(values):
        values = _array(values)
        require(values.shape == family.shape and values.dtype == np.bool_, "incomplete exposure mask")
        return values

    held = mask(held)
    require(held.any(), "empty proposed cohort")
    protected = np.isin(family, family[held])
    for name, values in (("fit", fit), ("selection", selection), ("disclosed", disclosed)):
        require(not (protected & mask(values)).any(), f"{name} overlaps a held family")
