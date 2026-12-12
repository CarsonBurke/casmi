"""Locked retrospective public-score calibration. Never train a ranker on these labels."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from casmi import _moved

TABLE = Path("tmp/t235_board_transfer_20261211/table.json")
TABLE_HASH = "08df42f6d8a994464b3468d90d9a67e2a6e449f4d6c8e4d15d5062dc89428441"
# One observation per non-probe release, in lineage blocks. Keep failures.
FAMILIES = {
    "inverse": {"v2base": 0.320, "e7": 0.322, "k_np22": 0.351, "e7fix_k": 0.355, "joint_x2_hn": 0.381},
    "reranker": {
        "P6": 0.408,
        "v3_jepa_s2": 0.451,
        "npv_s2": 0.454,
        "A3": 0.455,
        "s2_readout": 0.458,
        "v3_frag_s2": 0.465,
    },
    "w1": {"W1": 0.484, "c2": 0.498, "rel510": 0.510},
    "writer": {"v7-fix": 0.518, "v8": 0.526, "v13_shipped": 0.529, "v15.9": 0.495},
    "modern": {"v28": 0.431, "v30": 0.406, "v31_f010": 0.494, "v31_f035": 0.488},
}
# Membership in a lineage does not establish how a submission was replayed.
# Require an independent protocol registration even for an unsuffixed archive row.
CONDITIONS = {
    "w1_frame": (
        "v2base",
        "e7",
        "k_np22",
        "e7fix_k",
        "joint_x2_hn",
        "P6",
        "v3_jepa_s2",
        "npv_s2",
        "A3",
        "s2_readout",
        "v3_frag_s2",
        "W1",
        "c2",
        "rel510",
    ),
    "w1_v7fix_oof": ("v7-fix",),
    "w1_issuer_pair": ("v8", "v15.9"),
    "w1_v13_with_writes": ("v13_shipped",),
    "v13_cond_f00": ("v28", "v30", "v31_f010", "v31_f035"),
}
CELLS = ("v13_C1", "v13_C2_np", "v13_C2_nonnp", "c3")
MODELS = {
    "mean": (),
    "legacy": ("BoardClassMix_v13cond",),
    "exact": ("BoardClassMix_exact",),
    "c2": ("v13_C2",),
    "strata": CELLS,
}


def checked(path: Path, expected: str) -> Path:
    """`path` once its sha256 is `expected`, or was before the layout and only the layout's edits changed it."""
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if expected not in (digest, _moved.recorded(path, digest)[1]):
        raise ValueError(f"protocol input changed: {path}")
    return path


@dataclass(frozen=True)
class History:
    names: tuple[str, ...]
    family: np.ndarray
    public: np.ndarray
    x: np.ndarray
    conditions: tuple[str, ...] = ()

    def fit(self, exclude: tuple[str, ...] = ()) -> np.ndarray:
        """Return intercept and slopes. Fit scales/centering only on included families."""
        keep = ~np.isin(self.family, exclude)
        x, y, f = self.x[keep], self.public[keep], self.family[keep]
        if not len(y):
            raise ValueError("no calibration systems")
        if x.shape[1] == 0:
            return np.array([y.mean()])
        if x.shape[1] == 1:
            return np.linalg.lstsq(np.c_[np.ones(len(y)), x], y, rcond=None)[0]
        if x.shape[1] != len(CELLS):
            raise ValueError("ridge requires the four registered strata")
        _, inv, count = np.unique(f, return_inverse=True, return_counts=True)
        weights = 1.0 / count[inv]
        mx, my = np.average(x, axis=0, weights=weights), np.average(y, weights=weights)
        root = weights**0.5
        beta, _ = nnls(
            np.vstack(((x - mx) * root[:, None], 0.05 * np.eye(4))),
            np.r_[(y - my) * root, 0.05 * np.array([0.10, 0.17, 0.25, 0.14])],
        )
        return np.r_[my - mx @ beta, beta]

    def predict(self, exclude: tuple[str, ...]) -> np.ndarray:
        beta = self.fit(exclude)
        return beta[0] + self.x @ beta[1:]


def registered_conditions() -> dict[str, str]:
    """Refuse new, ambiguous or missing rows instead of guessing their protocol."""
    names = [name for releases in FAMILIES.values() for name in releases]
    assignments = [(name, condition) for condition, members in CONDITIONS.items() for name in members]
    result = dict(assignments)
    if (
        len(names) != len(set(names))
        or len(result) != len(assignments)
        or result.keys() != set(names)
        or set(CONDITIONS)
        != {"w1_frame", "w1_v7fix_oof", "w1_issuer_pair", "w1_v13_with_writes", "v13_cond_f00"}
        or set(CONDITIONS["v13_cond_f00"]) != set(FAMILIES["modern"])
    ):
        raise ValueError("unregistered or ambiguous archive condition")
    return result


def history(data: Path, columns: tuple[str, ...]) -> History:
    conditions = registered_conditions()
    metrics = json.loads(checked(data / TABLE, TABLE_HASH).read_text())["system_metrics"]
    names, groups, y, x = [], [], [], []
    for family, releases in FAMILIES.items():
        for name, score in releases.items():
            key = name + "__v13_cond_f00" if conditions[name] == "v13_cond_f00" else name
            if key not in metrics:
                raise ValueError(f"missing registered archive row {key}")
            names.append(name)
            groups.append(family)
            y.append(score)
            x.append([metrics[key][c] for c in columns])
    return History(
        tuple(names), np.array(groups), np.array(y), np.array(x), tuple(conditions[n] for n in names)
    )


def errors(pred: np.ndarray, actual: np.ndarray) -> dict:
    err = pred - actual
    return {
        "rmse": float(np.mean(err**2) ** 0.5),
        "mae": float(abs(err).mean()),
        "worst": float(abs(err).max()),
    }


def backtest(h: History) -> dict:
    """Hold both endpoints out *together* for decisions. Pairs are dependent."""
    groups = sorted(set(h.family))
    pred = np.empty_like(h.public)
    for g in groups:
        held = h.family == g
        pred[held] = h.predict((g,))[held]
    pairs = {}
    for n in (1, 2):
        for block in combinations(groups, n):
            pairs[block] = h.predict(block)
    modern = h.family == "modern"
    frontier = np.isin(h.family, ["writer", "modern"])
    decisions = {}
    for name, mask in [("all", np.ones_like(frontier)), ("frontier", frontier)]:
        comparison = []
        for i, j in combinations(np.flatnonzero(mask), 2):
            p = pairs[tuple(sorted({h.family[i], h.family[j]}))]
            d = h.public[i] - h.public[j]
            sign = np.sign((p[i] - p[j]) * d)
            comparison.append((abs(d), 0.5 + 0.5 * sign))
        gap, acc = np.array(comparison).T
        decisions[name] = {}
        for cutoff in (0.0, 0.01, 0.025):
            use = gap >= cutoff - 1e-10
            if use.any():
                decisions[name][str(cutoff)] = {
                    "n": int(use.sum()),
                    "correct": float(acc[use].sum()),
                    "regret": float(((1 - acc[use]) * gap[use]).mean()),
                }
    return {
        "held_family": errors(pred, h.public),
        "first18_to_modern": errors(pred[modern], h.public[modern]),
        "decisions": decisions,
        "held_predictions": dict(zip(h.names, pred.tolist(), strict=True)),
        "fit_all": h.fit().tolist(),
    }


def probe_backtest(data: Path) -> dict:
    h = history(data, ("v13_C1C2", "c3"))
    offset = h.names.index("v7-fix")
    public = h.public[offset:]
    offline = h.x[offset:]
    relative = offline / offline[0]
    estimates = {
        "probe": relative[1:] @ np.array([0.444, 0.074]),
        "quarter": public[0] + 0.25 * ((offline[1:] - offline[0]) @ np.array([0.85, 0.15])),
        "constant": np.full(len(public) - 1, public[0]),
        # Listed release order, not an independent forecast for simultaneous v31 tunings.
        "previous": public[:-1],
    }
    result = {}
    i, j = np.triu_indices(len(public) - 1, 1)
    gap = public[1:][i] - public[1:][j]
    for name, pred in estimates.items():
        correct = 0.5 + 0.5 * np.sign(gap * (pred[i] - pred[j]))
        result[name] = {
            **errors(pred, public[1:]),
            "correct": float(correct.sum()),
            "regret": float(((1 - correct) * abs(gap)).mean()),
            "predictions": dict(zip(h.names[offset + 1 :], pred.tolist(), strict=True)),
        }
    return result


def prior_sensitivity(data: Path, full: dict[str, float], cleared_c2: float) -> dict[str, float]:
    """Development-only stresses. The v13 reference has only a DB-only physical tape."""
    archive = json.loads(checked(data / TABLE, TABLE_HASH).read_text())["system_metrics"]
    ref = archive["v13_shipped"]
    phys = archive["v13_pure_phys_db"]
    y = FAMILIES["writer"]["v13_shipped"]
    scale = y * (0.444 / 0.518) * (559 / 607) / ref["v13_C1C2"]
    other = 0.25 * (0.85 * (48 / 607) * (full["v13_C1"] - ref["v13_C1"]) + 0.15 * (full["c3"] - ref["c3"]))
    clean = y + scale * (cleared_c2 - phys["v13_C2"])
    direct = y + scale * (full["v13_C2"] - ref["v13_C2"])
    return {
        "cleared_c2": clean,
        "cleared_plus_other": clean + other,
        "full_c2": direct,
        "full_plus_other": direct + other,
    }


def intervention_backtest(data: Path) -> dict:
    """No missing intervention is inferred from an ordinary release."""
    registered_conditions()
    archive = json.loads(checked(data / TABLE, TABLE_HASH).read_text())["system_metrics"]
    modern = FAMILIES["modern"]
    estimates = {
        name: prior_sensitivity(
            data, archive[name + "__v13_cond_f00"], archive[name + "__v13_cond_zp"]["v13_C2"]
        )
        for name in modern
    }
    actual = np.array(list(modern.values()))
    result = {}
    i, j = np.triu_indices(len(modern), 1)
    for key in next(iter(estimates.values())):
        y = np.array([v[key] for v in estimates.values()])
        result[key] = {
            **errors(y, actual),
            "ordered": float((0.5 + 0.5 * np.sign((actual[i] - actual[j]) * (y[i] - y[j]))).sum()),
            "predictions": dict(zip(modern, y.tolist(), strict=True)),
        }
    return {
        "condition": "full and all-candidate DB priors cleared, modern v13-conditioned slates",
        "unsupported_as_test": [name for group in FAMILIES.values() for name in group if name not in modern],
        "controls": result,
        "allow_promotion": False,
    }


if __name__ == "__main__":
    import argparse

    from casmi.usage import process

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    data = p.parse_args().data
    out = {name: backtest(history(data, c)) for name, c in MODELS.items()}
    print(
        json.dumps(
            {
                "models": out,
                "condition_by_release": registered_conditions(),
                "probe": probe_backtest(data),
                "intervention": intervention_backtest(data),
                "usage": process(),
                "archive_sha256": TABLE_HASH,
            },
            indent=2,
            allow_nan=False,
        )
    )
