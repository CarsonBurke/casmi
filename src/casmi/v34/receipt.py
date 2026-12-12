"""Label-free decisions on the frozen Direct finalist projection, development only.

Inputs are named, independently registered producers. None of the exported
functions accepts an arbitrary score file, a feature array, or an orientation
map. The original incumbent order and all eligibility masks stay with the judge.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SCHEMA = "casmi.v34.direct-decision.v1"
TRANSFER = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
PHYSICS = "8e8652b29982bac24e0511f31ff5a4c8c1a9753d97771979dc1d526901708672"
FIT_PHYSICS = "8472ea66bd84962fc88bfa16b485270fb37f37b0f62ad30c49810070eb83549f"
FORWARD = "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"
JUDGE = "82c1798c9a497bee0e131ceb0d29eab192bdd2926c7027b8fdfde3c6e68b6e18"
AUDIT = "d0e2bc2af3911681821b49b6016c2f7274f52bc9658adef4e5ec611aa91c98c0"
CLOSURE = "bca481eda0acbd4529cde20f48d0c1b62f16841e661265649d8fe3a1bc254a39"
V34 = "0f1782e0631a262374667433ce2331d80b83a2d16066646bf371b4a00780eccf"
WEIGHTS = "f4040f1ba813abeaa82ed96d7c60a2093d41ae226789d8a7d9d9fefb3626af2f"
CALIBRATED = "b35f36adcdb1962c768e3950420b917f24d5271dadffca4391751ed4beaee8b7"
FIT = "82065f5997e7d04b5d74f5dca0d0a2ab6b3efaaccbb64a328a7fe96e2bf727eb"
PACKAGE = "8d2e6058e087109b12288aee2828f25e2f21108cc7d82df99022190f010eb2a7"
SIGN = "column0-minus-column1"
SCANS, PEAKS, DUELS = 9212, 355434, 3499
FRAGMENT = ("full", "no_intensity", "independent", "paths", "no_edit", "physics")
PHYSICAL = ("raw", "conditional", "shared")
# All policies are explicit. The diagnostic is not a new scoring default.
ARMS = (*FRAGMENT, "forward", "observed", *PHYSICAL, "shared-consensus")


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def authenticated(path, expected):
    raw = path.read_bytes()
    _require(_sha(raw) == expected, f"Unregistered or changed response input {path.name}")
    return raw


def _array(directory, meta, name):
    file = name + ".npy"
    return np.load(io.BytesIO(authenticated(directory / file, meta["files"][file])), allow_pickle=False)


@dataclass(frozen=True)
class _Layout:
    off: np.ndarray
    duel_off: np.ndarray
    scan_ids: np.ndarray
    rows: np.ndarray

    def check(self):
        # Rows are in canonical metric-key order, not sorted by store row number.
        n = len(self.scan_ids)
        _require(
            self.off.shape == (n + 1,)
            and self.scan_ids.shape == (n,)
            and self.rows.shape == (n, 2)
            and self.duel_off.ndim == 1
            and all(a.dtype == np.int64 for a in (self.off, self.duel_off, self.scan_ids, self.rows))
            and n > 0
            and len(self.duel_off) > 1,
            "Invalid response axes",
        )
        counts = np.diff(self.off)
        _require(
            self.off[0] == self.duel_off[0] == 0
            and self.duel_off[-1] == n
            and (self.off >= 0).all()
            and (self.duel_off >= 0).all()
            and (np.diff(self.duel_off) > 0).all()
            and ((counts >= 0) & (counts <= 48)).all(),
            "Invalid response boundaries",
        )
        same = np.ones(n - 1, dtype=bool)
        same[self.duel_off[1:-1] - 1] = False
        order = np.argsort(self.scan_ids)
        _require(
            (self.rows >= 0).all()
            and (self.scan_ids >= 0).all()
            and (self.rows[:, 0] != self.rows[:, 1]).all()
            and (self.rows[1:][same] == self.rows[:-1][same]).all()
            and (np.diff(self.scan_ids)[same] > 0).all()
            and not np.any((np.diff(self.scan_ids[order]) == 0) & (np.diff(counts[order]) != 0)),
            "Changed candidate orientation, duplicate observation or inconsistent scan",
        )

    def mean(self, values):
        counts = np.diff(self.duel_off)
        indices = np.repeat(np.arange(len(counts)), counts)
        return np.bincount(indices, weights=values) / counts


def _layout(root):
    folder = root / "v34_transfer_20261211"
    source = json.loads(authenticated(folder / "receipt.json", TRANSFER))
    _require(
        source["schema"] == "casmi.v34.transfer.v1"
        and source["judge"] == JUDGE
        and source["allow_promotion"] is False
        and source["scans"] == SCANS
        and source["peaks"] == PEAKS,
        "Wrong Direct roster",
    )
    files = ("off", "duel_off", "scan_ids", "rows")
    layout = _Layout(*(_array(folder, source, name) for name in files))
    layout.check()
    _require(
        len(layout.scan_ids) == SCANS and len(layout.duel_off) == DUELS + 1 and layout.off[-1] == PEAKS,
        "Incomplete Direct roster",
    )
    folder = root / "v34_physics_transfer_20261211"
    metadata = json.loads(authenticated(folder / "receipt.json", PHYSICS))
    training = json.loads(authenticated(root / "v34_physics_20261211/receipt.json", FIT_PHYSICS))
    _require(
        metadata["training"] == FIT_PHYSICS
        and metadata["transfer"] == metadata["response"] == TRANSFER
        and training["inputs"]["checkpoint"] == FORWARD
        and training["response"] == source["training"]
        and metadata["obs_channels"] == training["obs_channels"]
        and metadata["global_channels"]
        == training["global_channels"]
        == ["ll_fwd", "ll_obs", "unmatched_mass", "smooth_log_m"]
        and metadata["candidate_order"] == "Ordered candidate columns of transfer rows.npy"
        and metadata["allow_promotion"] is False,
        "Wrong Forward projection",
    )
    global_terms = _array(folder, metadata, "global")
    _require(
        global_terms.shape == (SCANS, 2, 4)
        and global_terms.dtype == np.float32
        and np.isfinite(global_terms).all(),
        "Incomplete physical scores",
    )
    geometry = {name: source["files"][name + ".npy"] for name in files}
    geometry["global"] = metadata["files"]["global.npy"]
    return layout, global_terms, geometry


def _check_scores(values, is_v34, layout, global_terms):
    keys = (*FRAGMENT, "forward", "observed") if is_v34 else PHYSICAL
    dtype = np.float32 if is_v34 else np.float64
    _require(
        set(values) == set(keys)
        and all(
            v.dtype == dtype and v.shape == layout.scan_ids.shape and np.isfinite(v).all()
            for v in values.values()
        ),
        "Incomplete or unexpected producer scores",
    )
    # V34 subtracts in fp32. The correction subtracts after promotion to
    # fp64. These witnesses recover orientation even on empty fragment slots.
    delta = global_terms[:, 0].astype(dtype) - global_terms[:, 1].astype(dtype)
    controls = ("forward", "observed") if is_v34 else ("raw",)
    for i, key in enumerate(controls):
        _require(np.array_equal(values[key], delta[:, i]), "Changed Forward sign, scale or scan order")
    if is_v34:
        empty = np.diff(layout.off) == 0
        _require(not any(values[k][empty].any() for k in FRAGMENT), "Fragment margin without fragments")


def _producer(root, is_v34, layout, global_terms):
    folder = root / ("v34_finals_20261211" if is_v34 else "v34_issue_physical_20261211")
    pin = V34 if is_v34 else CALIBRATED
    meta = json.loads(authenticated(folder / "receipt.json", pin))
    _require(meta["transfer"] == TRANSFER and meta["physics"] == PHYSICS, "Other transfer projection")
    if is_v34:
        _require(meta["model"] == WEIGHTS, "Wrong V34 model")
        model = json.loads(authenticated(root / "v34_model_20261211/receipt.json", WEIGHTS))
        _require(model["physics_sha256"] == FIT_PHYSICS, "Other V34 training physics")
        calibration = {k: model["files"][k + ".pt"] for k in FRAGMENT}
    else:
        _require(
            meta["model"] == FIT
            and meta["package"] == PACKAGE
            and meta["convention"] == SIGN
            and meta["allow_promotion"] is False
            and meta["signs_changed"] == 0,
            "Wrong physical calibration",
        )
        authenticated(folder / "conditional.json", PACKAGE)
        calibration = {"conditional": PACKAGE, "shared": "drop-conditional.unique.*"}
    data = authenticated(folder / "signed.npz", meta["predictions"])
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        _require(len(archive.files) == len(set(archive.files)), "Duplicate score name")
        values = dict(archive)
    _check_scores(values, is_v34, layout, global_terms)
    binding = dict(receipt=pin, model=meta["model"], predictions=meta["predictions"], calibration=calibration)
    return {k: layout.mean(v) for k, v in values.items()}, binding


def _decision(arm, votes):
    if arm == "shared-consensus":
        x, y = np.sign(votes["shared"]), np.sign(votes["full"])
        return np.where(x == y, x, 0.0)
    return votes[arm]


def _render(root, arm):
    _require(arm in ARMS, "Unknown Direct decision")
    layout, global_terms, geometry = _layout(root)
    votes, sources = {}, {}
    selected = (True, False) if arm == "shared-consensus" else (arm not in PHYSICAL,)
    for is_v34 in selected:
        means, binding = _producer(root, is_v34, layout, global_terms)
        votes.update(means)
        sources["v34" if is_v34 else "correction"] = binding
    scores = _decision(arm, votes)
    output = io.BytesIO()
    np.save(output, scores, allow_pickle=False)
    payload = output.getvalue()
    contract = dict(
        schema=SCHEMA,
        allow_promotion=False,
        arm=arm,
        transfer=TRANSFER,
        physics=PHYSICS,
        geometry=geometry,
        counts=dict(owners=845, duels=DUELS, scans=SCANS, peaks=PEAKS),
        producers=sources,
        sign=SIGN,
        aggregation="arithmetic mean of all scans within each duel",
        exclusions=dict(judge=JUDGE, forward=FORWARD, audit=AUDIT, closure=CLOSURE, gate="strict-and-valid"),
        code=_sha(Path(__file__).read_bytes()),
        decisions=_sha(payload),
    )
    return json.dumps(contract, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n", payload


def issue(root: Path, output: Path, arm: str) -> str:
    """Write every canonical duel before any judge-side filtering."""
    if output.exists():
        raise FileExistsError(output)
    receipt, scores = _render(root, arm)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "decision"
        stage.mkdir()
        (stage / "receipt.json").write_bytes(receipt)
        (stage / "decisions.npy").write_bytes(scores)
        os.rename(stage, output)
    return _sha(receipt)


def verify(root: Path, output: Path, digest: str, arm: str) -> np.ndarray:
    """Reconstruct the decision from upstream pins. A rehashed edit still fails."""
    _require({p.name for p in output.iterdir()} == {"receipt.json", "decisions.npy"}, "Unexpected side input")
    supplied = authenticated(output / "receipt.json", digest)
    expected, decisions = _render(root, arm)
    _require(supplied == expected, "Unregistered decision receipt")
    _require((output / "decisions.npy").read_bytes() == decisions, "Changed decisions")
    return np.load(io.BytesIO(decisions), allow_pickle=False)
