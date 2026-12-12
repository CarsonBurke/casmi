"""Physical coverage and compaction census without assignment or target access."""

from __future__ import annotations

import numpy as np

from casmi import usage
from scripts.discovery import ion_bridge_live
from scripts.discovery import trajectory_ladder_fit as training
from scripts.discovery import trajectory_ladder_inputs as inputs
from scripts.discovery import trajectory_ladder_raw_archive as raw
from scripts.discovery.refit_model_data import sha

SOURCE = "fb9360dea0375b7357742843886fab455dfde8a7d02ee90c195be60ef7c4b551"


def owners(ions):
    # All fields except the carrier, which cancels from every same-scan pair.
    fields = np.r_[0:6, 7:16]
    return [sha(a[:, fields]) for a in ions]


def profile():
    fields, _ = inputs.load("fit", training.PIN)
    moments = fields["moments"][:262144]
    m = moments.reshape(-1, 64).view("V64").reshape(-1)
    print(
        "FIT first",
        len(m),
        "empty",
        int((~moments.reshape(-1, 64).any(1)).sum()),
        "distinct",
        len(np.unique(m)),
        "alias",
        len(fields["alias"]),
        flush=True,
    )
    doc, ions = raw.load(SOURCE)
    bridge = ion_bridge_live.load()
    known, requested = owners(ions), owners(bridge.values)
    print(
        "raw profiles",
        len(known),
        "unique",
        len(set(known)),
        "supplied",
        len(requested),
        "distinct",
        len(set(requested)),
        "exact",
        len(set(requested) & set(known)),
        "shards",
        len(doc["shards"]),
        usage.process(),
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        profile()
    print(scope.report())
