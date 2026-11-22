"""Source-conditional choice models on sampled same-formula candidate sets."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import brentq, minimize
from scipy.sparse import csr_matrix

from casmi.fingerprint_bits import _popcount


@njit(cache=True)
def _fingerprint_columns(packed, offsets):
    indices = np.empty(offsets[-1], dtype=np.int32)
    for row in range(len(packed)):
        cursor = offsets[row]
        for word_id, word in enumerate(packed[row]):
            while word:
                lower = (word - np.uint64(1)) & ~word
                indices[cursor] = 64 * word_id + _popcount(lower)
                word &= word - np.uint64(1)
                cursor += 1
    return indices


def fingerprint_matrix(packed):
    """One cached packed fingerprint per physical structure, as sparse on-bit features."""
    offsets = np.r_[0, np.cumsum(np.bitwise_count(packed).sum(axis=1, dtype=np.int32))]
    indices = _fingerprint_columns(packed, offsets)
    return csr_matrix((np.ones(len(indices), np.float32), indices, offsets),
                      shape=(len(packed), packed.shape[1] * 64))


@njit(cache=True)
def score(packed, coefficients):
    """Candidate log utilities, with all prior heads sharing one fingerprint pass."""
    out = np.zeros((len(packed), coefficients.shape[0]), dtype=np.float64)
    for row in range(len(packed)):
        for word_id, word in enumerate(packed[row]):
            while word:
                lower = (word - np.uint64(1)) & ~word
                bit = word_id * 64 + _popcount(lower)
                for head in range(coefficients.shape[0]):
                    out[row, head] += coefficients[head, bit]
                word &= word - np.uint64(1)
    return out


@dataclass(frozen=True)
class ChoiceSets:
    """CSR choice sets with the observed case as the first alternative in each set."""

    alternatives: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        if (len(self.offsets) != len(self.weights) + 1 or self.offsets[0] != 0
                or self.offsets[-1] != len(self.alternatives) or np.any(np.diff(self.offsets) < 2)
                or np.any(self.weights <= 0) or len(self.weights) == 0):
            raise ValueError("every weighted choice set needs one case and at least one rival")

    def loss_gradient(self, scores):
        starts = self.offsets[:-1]
        sizes = np.diff(self.offsets)
        logits = scores[self.alternatives]
        logits -= np.repeat(np.maximum.reduceat(logits, starts), sizes)
        probs = np.exp(logits)
        sums = np.add.reduceat(probs, starts)
        weight = self.weights / self.weights.sum()
        loss = np.dot(weight, np.log(sums) - logits[starts])
        probs *= np.repeat(weight / sums, sizes)
        probs[starts] -= weight
        grad = np.bincount(self.alternatives, weights=probs, minlength=len(scores))
        return float(loss), grad


def objective(coefficients, features, cases, penalty):
    count = features.shape[1]
    parts = coefficients.reshape(len(cases) + 1, count)
    shared = parts[0]
    loss = float(np.dot(penalty, (parts * parts).sum(axis=1)) / 2)
    gradient = penalty[:, None] * parts
    for task, choice in enumerate(cases, start=1):
        values = features @ (shared + parts[task])
        task_loss, score_gradient = choice.loss_gradient(values)
        loss += task_loss / len(cases)
        step = np.asarray(features.T @ score_gradient) / len(cases)
        gradient[0] += step
        gradient[task] += step
    return loss, gradient.ravel()


def fit(features, cases, ridge=0.001):
    """Learn a regularized shared morphology term and a delta per source."""
    penalty = np.full(len(cases) + 1, float(ridge))
    penalty[1:] *= 4
    result = minimize(
        objective, np.zeros(features.shape[1] * len(penalty)),
        args=(features, cases, penalty), jac=True, method="L-BFGS-B",
        options={"gtol": 1e-6, "ftol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(result.message)
    parameters = result.x.reshape(len(penalty), features.shape[1])
    return parameters[0] + parameters[1:], {
        "objective": float(result.fun), "iterations": int(result.nit), "evaluations": int(result.nfev),
    }


def calibrate(scores, held):
    """Fit a nonnegative scale on independent choice sets with full normalizers."""
    starts = held.offsets[:-1]
    sizes = np.diff(held.offsets)
    logits = scores[held.alternatives]
    logits -= np.repeat(np.maximum.reduceat(logits, starts), sizes)
    truth = logits[starts]
    weight = held.weights / held.weights.sum()

    def derivative(scale):
        probs = np.exp(logits * scale)
        mean = np.add.reduceat(probs * logits, starts) / np.add.reduceat(probs, starts)
        return float(np.dot(weight, mean - truth))

    if derivative(0) >= 0:
        return 0.0, float(np.dot(weight, np.log(sizes)))
    if np.all(truth == 0):
        raise ValueError("temperature is unidentified because every calibration truth tops its bucket")
    upper = 1.0
    while derivative(upper) <= 0:
        upper *= 2
    scale = brentq(derivative, 0, upper)
    return float(scale), held.loss_gradient(scores * scale)[0]
