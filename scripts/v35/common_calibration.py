"""First six v31/v32 Part 5 terms on a fixed 845-query measurement axis.

The archived all-data calibration saw evaluation outcomes. Its five OOF
counterparts saw other evaluation folds. Use raw common E for analysis
that must avoid any such calibration. No Direct rankings are issued here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("data/tmp/v35_common_calibration_20261211")
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
SLOTS = "1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c"
PRIOR = "559f7d9160a07d771af5a833d1dd674e4e4c82f330369947f314b238a2d05ae4"
CHECKPOINT = "f5341c45cfc62bba3d617cccec9095666a5356d610412d877f099055900806f0"
TERMS = ("w_E_mh_light", "w_E_nonmh", "w_E_heavy", "fwd_aux_max", "fwd_aux_mh", "fwd_aux_nonmh")
AGG = ("ll_fwd_sum", "ll_fwd_max", "ll_fwd_mh_mean", "ll_fwd_nonmh_mean")
N = 34615
K = 845


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def checked(path, sha):
    require(digest(path) == sha, f"digest changed for {path}")
    return path


def all_data(path):
    """Authenticate the original release separately from the OOF map."""
    data = json.loads(checked(path, PRIOR).read_bytes())
    internal = data.pop("sha256")
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    require(
        hashlib.sha256(payload).hexdigest() == internal
        and tuple(data["feat_names"][:6]) == TERMS
        and data["metadata"]["fit_splits"] == ["eval_1012_v13cond", "extra_2148"]
        and data["metadata"]["drop_alt_hyps"] is True,
        "unknown Part 5 calibration",
    )
    return np.array([data["theta"][name] for name in TERMS], float)


def regimes(scan_owner, mh_mass, n):
    """Use observed neutral masses from MH scans only. NaN denotes another adduct."""
    require(
        scan_owner.shape == mh_mass.shape
        and np.array_equal(np.unique(scan_owner), np.arange(n))
        and np.all(np.isnan(mh_mass) | (np.isfinite(mh_mass) & (mh_mass > 0))),
        "invalid measured mass",
    )
    ids = np.flatnonzero(np.isfinite(mh_mass))
    ids = ids[np.argsort(scan_owner[ids])]
    out = np.ones(n, dtype=int)
    for group in np.split(ids, np.flatnonzero(np.diff(scan_owner[ids])) + 1):
        if len(group):
            out[scan_owner[group[0]]] = 2 if np.median(mh_mass[group]) >= 550 else 0
    return out


def design(raw, forward, regime):
    """OOF feature order. A missing adduct mean contributes zero after centering."""
    n = len(raw)
    require(
        raw.shape == regime.shape == (n,)
        and regime.dtype.kind in "iu"
        and np.isin(regime, [0, 1, 2]).all()
        and np.isfinite(raw).all()
        and forward.shape == (n, 4)
        and np.isfinite(forward[:, :2]).all()
        and not np.isinf(forward).any()
        and np.isfinite(forward[:, 2:]).any(axis=1).all(),
        "invalid E or Forward inputs",
    )
    require(np.array_equal(np.isnan(forward[:, 2]), regime == 1), "MH availability disagrees")
    x = np.zeros((n, 6))
    x[np.arange(n), regime] = raw
    aux = forward[:, 1:]
    x[:, 3:] = np.where(np.isfinite(aux), np.clip(aux - forward[:, :1], -20.0, 20.0), 0.0)
    return x


def apply(x, fold, theta):
    require(
        x.shape == (len(fold), 6)
        and fold.dtype.kind in "iu"
        and np.isin(fold, np.arange(len(theta))).all()
        and theta.shape == (len(theta), 6)
        and np.isfinite(theta).all()
        and np.isfinite(x).all(),
        "invalid calibration axes",
    )
    return np.einsum("ij,ij->i", x, theta[fold])


def invert(x, archived, fold, use, n_folds=5):
    """Recover a fixed linear map, failing closed unless all untouched scores agree."""
    require(
        archived.shape == fold.shape == use.shape == (len(x),)
        and use.dtype == bool
        and np.isfinite(archived).all()
        and np.isfinite(x).all(),
        "incomplete archived evidence",
    )
    theta = np.empty((n_folds, 6))
    diagnostics = []
    for f in range(n_folds):
        take = use & (fold == f)
        held = (~use) & (fold == f)
        require(take.any() and held.any(), "missing independent verification")
        coef, _, rank, singular = np.linalg.lstsq(x[take], archived[take], rcond=None)
        require(rank == 6, "unidentified Part 5 operator")
        theta[f] = coef
        diagnostics.append(
            dict(
                recovered=int(take.sum()),
                verified=int(held.sum()),
                condition=float(singular[0] / singular[-1]),
            )
        )
    error = abs(apply(x, fold, theta) - archived)
    require(error.max() < 1e-9, f"inconsistent Part 5 projection, max error {error.max():.7g}")
    return theta, diagnostics, float(error.max())


def isolate(x, archived, owner, fold, train, regime, exclusive, n_folds=5):
    """Identify the original six coefficients even if some measured regimes differ.

    Project each owner's observations orthogonal to its E vector to identify
    the three auxiliary slopes without imposing a regime. Recover E slopes on
    exclusive keys and verify them against three distinct modes. The original
    per-owner choice is used for verification only, never as an issuance axis.
    """
    n = len(fold)
    raw = x[:, :3].sum(axis=1)
    y = np.column_stack((x[:, 3:], archived))
    use = train[owner] & exclusive
    norm = np.bincount(owner, weights=raw**2 * exclusive, minlength=n)
    require((norm > 0).all(), "unobservable E slope")
    loc = np.column_stack([np.bincount(owner, weights=raw * a * exclusive) / norm for a in y.T])
    residual = y - loc[owner] * raw[:, None]
    candidate = np.empty((n_folds, 6))
    slope = np.empty(n)
    for f in range(n_folds):
        active = fold == f
        u = residual[use & active[owner]]
        aux, _, rank, _ = np.linalg.lstsq(u[:, :3], u[:, 3], rcond=None)
        require(rank == 3, "unidentified auxiliary component")
        slope[active] = loc[active, 3] - loc[active, :3] @ aux
        for j in range(3):
            group = slope[active & train & (regime == j)]
            require(len(group) > 0, "missing calibration regime")
            candidate[f, j] = np.median(group)
        candidate[f, 3:] = aux
    gap = abs(slope[:, None] - candidate[fold, :3])
    inferred = gap.argmin(axis=1)
    require((gap.min(axis=1) < 1e-9).all(), f"unidentified historical E slope {gap.min(axis=1).max()}")
    replay = x.copy()
    replay[:, :3] = 0
    replay[np.arange(len(x)), inferred[owner]] = raw
    clean = use & (inferred == regime)[owner]
    theta, diagnostic, error = invert(replay, archived, fold[owner], clean, n_folds)
    require(np.max(abs(theta - candidate)) < 1e-9, "different eliminated and direct solutions")
    measured = abs(apply(x, fold[owner], theta) - archived)
    diff = inferred != regime
    require(not np.any(diff & (inferred == 1)), "unexpected non-MH regime change")
    require(measured[~diff[owner]].max() < 1e-9, "unexplained discrepancy")
    audit = dict(
        regimes=np.bincount(regime * 3 + inferred, minlength=9).reshape(3, 3).tolist(),
        owner_disagreements=int(diff.sum()),
        slot_disagreements=int(diff[owner].sum()),
        max_abs=float(measured.max()),
        mae=float(measured.mean()),
    )
    return theta, diagnostic, error, audit
