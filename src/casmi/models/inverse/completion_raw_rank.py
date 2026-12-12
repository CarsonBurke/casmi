"""Source competition for arbitrary measured inventories and proposals.

Native evidence conditions the formula variable. Within that formula the source
odds and support likelihood divide unit mass into indexed, novel and unavailable.
Only the two available events produce ranked structures.
"""

import numpy as np
from scipy.special import expit, logsumexp, softmax

from casmi.inverse import completion_calibration as calibration

PRIORS = (446 / 18038, 0.15)
BRANCHES = tuple(
    f"{beam}_{gate}_{prior}"
    for beam in ("direct", "expanded")
    for gate in ("fixed", "retained")
    for prior in ("train", "p15")
)


def evidence(native, size, prior):
    """Posterior from native log scores under a uniform conditional catalogue."""
    if (
        native.ndim != 1
        or size.shape != prior.shape
        or size.ndim != 1
        or not (size > 0).all()
        or native.size != size.sum()
        or not (prior > 0).all()
        or not np.isclose(prior.sum(), 1, atol=1e-9, rtol=0)
    ):
        raise ValueError("invalid route layout")
    first = np.r_[0, size.cumsum()[:-1]]
    score = native.astype(np.float64, copy=False)
    peak = np.maximum.reduceat(score, first)
    area = np.add.reduceat(np.exp(score - np.repeat(peak, size)), first)
    return softmax(np.log(prior / size) + peak + np.log(area))


def measures(mass, expanded):
    """Max action, total proposal weight and paths for each physical output."""
    if not expanded:
        return mass[:, :3]
    n = int(np.any(mass[:, 2])) + int(np.any(mass[:, 5]))
    exposure = mass[:, :3] + mass[:, 3:]
    exposure[:, 0] = np.maximum(mass[:, 0], mass[:, 3])
    exposure[:, :2] /= max(n, 1)
    return exposure


def compete(catalogue, prior, index, novel, splice, mass, duplicate, ptr, source, retention):
    """Price generated leaves on the exact scale of supplied catalogue logits.

    All novel, mass, duplicate and splice arrays share the physical axis.
    'prior' contains the posterior of each attempted formula. Its residual
    outside the attempted set stays in the unobserved novelty event.
    """
    if (
        catalogue.ndim != 1
        or not np.isfinite(catalogue).all()
        or len(index) != len(prior)
        or not (prior >= 0).all()
        or prior.sum() > 1 + 1e-9
        or len(ptr) != len(prior) + 1
        or ptr[0] != 0
        or ptr[-1] != len(novel)
        or (np.diff(ptr) < 0).any()
        or novel.shape != splice.shape
        or novel.shape != duplicate.shape
        or mass.shape != (len(novel), 6)
    ):
        raise ValueError("unmatched proposal axis")
    scores = np.full((2, 2, 2, len(novel)), -np.inf)
    p = np.asarray(PRIORS)
    # Source probabilities before calibrating any individual attempted route.
    volume = np.zeros((2, 2, 2, 3))
    volume[..., 0] = 1 - p
    volume[..., 2] = p
    for i, db in enumerate(index):
        sl = slice(ptr[i], ptr[i + 1])
        if sl.start == sl.stop or not prior[i]:
            continue
        for j in range(2):
            weights = measures(mass[sl], j)
            use = weights[:, 2] > 0
            fresh = use & ~duplicate[sl]
            if not fresh.any():
                continue
            x, _, conditional = calibration.observations(
                db, novel[sl][use], splice[sl][use], weights[use], duplicate[sl][use]
            )
            prediction = np.array([[0, x[8]], [source.logits(x), expit(retention.logits(x))]])
            event = np.stack([calibration.events(prediction, r) for r in p], axis=1)
            volume[j, ..., 0] += prior[i] * (np.exp(event[..., 0]) - (1 - p))
            volume[j, ..., 1] += prior[i] * np.exp(event[..., 1])
            volume[j, ..., 2] += prior[i] * (np.exp(event[..., 2]) - p)
            scores[j, :, :, sl][:, :, fresh] = conditional + (np.log(prior[i]) + event[..., 1])[..., None]
    if not (np.isfinite(volume).all() and (volume >= -1e-9).all() and (volume[..., 0] > 0).all()):
        raise ArithmeticError("invalid source posterior")
    if len(catalogue):
        scores += (logsumexp(catalogue) - np.log(volume[..., 0]))[..., None]
    elif np.isfinite(scores).any():
        raise ValueError("novel proposals require a comparable catalogue scale")
    return scores.reshape(len(BRANCHES), len(novel)), volume.reshape(len(BRANCHES), 3)
