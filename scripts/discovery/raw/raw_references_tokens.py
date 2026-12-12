"""Read-only model view of authenticated measured reference evidence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.discovery import raw_references as issue
from scripts.discovery import raw_references_alternate as alternate
from scripts.discovery.refit_model_data import require

FEATURES = (
    "full",
    "fragment",
    "matched",
    "matched_fragment",
    "ppm",
    "same_carrier",
    "energy",
    "known_energy",
)


@dataclass(frozen=True, slots=True, eq=False)
class Tokens:
    ids: np.ndarray
    owner: np.ndarray
    scan: np.ndarray
    reference: np.ndarray
    values: np.ndarray
    off: np.ndarray
    position: np.ndarray
    sid: np.ndarray
    link: np.ndarray
    pin: str


def view(x, pin):
    """off[link[t]]:off[link[t]+1] addresses all admitted slots of token t.

    An empty range means the measured donor did not occur in this owner's
    search. Keep such spectra for an optional retrieval path. Integer fields
    are addresses only. The numeric payload contains no prior, ranking, donor
    identity, source, or role-conditioned flags.
    """
    known = np.isfinite(x["energy"]) & (x["energy"] >= 0)
    channels = {**x, "known_energy": known, "energy": np.where(known, x["energy"], 0.0)}
    values = np.stack([channels[k] for k in FEATURES], axis=1).astype(np.float32)
    require(
        np.isfinite(values).all()
        and len(x["owner"]) == len(x["link"]) == len(values)
        and x["off"][0] == 0
        and (np.diff(x["off"]) >= 0).all()
        and x["off"][-1] == len(x["position"]) == len(x["sid"])
        and ((x["link"] >= 0) & (x["link"] < len(x["off"]) - 1)).all(),
        "invalid reference edges",
    )
    tokens = Tokens(
        x["ids"],
        x["owner"],
        x["qscan"],
        x["reference"],
        values,
        x["off"],
        x["position"],
        x["sid"],
        x["link"],
        pin,
    )
    for v in (
        tokens.ids,
        tokens.owner,
        tokens.scan,
        tokens.reference,
        tokens.values,
        tokens.off,
        tokens.position,
        tokens.sid,
        tokens.link,
    ):
        v.flags.writeable = False
    return tokens


def load(role, pin):
    """Inference-only. The alternate tape uses native open-library reference row numbers."""
    x = alternate.load(pin) if role == "alternate" else issue.load(role, pin)
    return view(x, pin)
