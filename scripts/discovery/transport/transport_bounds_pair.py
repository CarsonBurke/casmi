"""Read CONTROL TRIAL development receipts through the cumulative score ledger."""

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval import acquisition_replay, deltas, screen
from casmi.eval.replay import require
from casmi.usage import process
from scripts.discovery import arbitrate_sensitivity as purge
from scripts.discovery import transport_bounds as bounds
from scripts.discovery import transport_bounds_read as read


def analyze(data, control, trial):
    panel, cells, scores, bindings = screen.read_pair(data, control, trial)
    exact, masks, selected = deltas.exact_roster(panel, cells)
    weights = acquisition_replay.frozen(data, exact)
    family = weights["family"].to_numpy()
    keep = ~purge.exclusion(exact["uid"], family)
    eligible = keep & (weights["eligible"].to_numpy() > 0)
    masked = masks["c3"]
    require(
        keep.sum() == 839
        and eligible.sum() == 490
        and masked[keep].sum() == 235
        and np.array_equal(masked, ~masks["v13_C1C2"]),
        "different development roster or family exclusion",
    )
    # The first measured response lies in [0,1]. Each subsequent one is a
    # paired trial-minus-control change, hence in [-1,1] on unknown support.
    responses = {"masked": masked, "control_rr": scores["control"][selected]}
    for field, suffix in screen.ROW_NAMES.items():
        a, b = (scores[k + suffix][selected] for k in ("trial", "control"))
        require(np.isfinite([a, b]).all() and np.min([a, b]) >= 0 and np.max([a, b]) <= 1, "bad RR")
        responses[field] = a - b
    x = bounds.cells(weights)[eligible]
    y = np.column_stack(list(responses.values()))[eligible]
    names = tuple(responses)
    return dict(
        scope=(
            "Adaptive development sensitivity. Score fields are trial minus control. "
            "The 15% composition is hypothetical. Null envelopes are infeasible. "
            "Empirical cell means can shift between libraries."
        ),
        allow_promotion=False,
        bindings=bindings,
        weights=acquisition_replay.WEIGHTS_SHA,
        exposure=purge.MASK,
        fields=screen.ROW_NAMES,
        host=read.nominal(
            x, masked[eligible], family[eligible], names, y, weights["host"].to_numpy()[eligible]
        ),
        bounds=read.envelope(x, masked[eligible], names, y),
        no_mean=read.envelope(x, masked[eligible], names, y, mean=None),
        usage=process(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(Path("data"), args.control, args.trial), indent=2, allow_nan=False))
