"""Selection-free handoff on the original retained parent equations, with no target imports."""

from __future__ import annotations

import numpy as np

from scripts.discovery import observed_search_absent as issue
from scripts.discovery.refit_model_data import require

PINS = {
    "profile": "31c97e8d61a929d0070d05108368a227ebc7b1392a4d0fd76d7f6bb1aa255639",
    "fit": "c5aebd6df29f7c6fdb11bc267632ceb3da51f04e8237518a37df8650fe0b415c",
    "history": "5a4b84e476b24e487440bd382154c7373c4c40a707338ce9c013fa1d251bcfc4",
    "prospective": "ae82e0b8611045c994203ca350e9da46e3ae823d1f4450dda546e444be8fccdb",
}


def prices(stage, arrays):
    """FP64 precursor increments, in exactly the signed stage's original 128 target order."""
    role = issue.role(stage)
    x, raw, _ = issue.load(PINS[stage], stage)
    source = issue.PLANS[role]
    if stage == "profile":
        source = issue.archive.load(source, role)[0]["profile"]
    _, reference = issue.archive.load(source, role, stage)
    require(
        all(
            np.array_equal(reference[k], arrays[k])
            for k in (
                "source",
                "owners",
                "selected",
                "raw_off",
                "target_off",
                "formula",
                "evidence",
                "parent",
                "shift",
                "branch",
            )
        )
        and np.array_equal(x["source"], arrays["source"])
        and np.array_equal(x["off"], arrays["raw_off"]),
        "different frozen formulas",
    )
    selected = arrays["selected"]
    evidence = raw["score"][selected]
    degree = x["counts"][selected, 0]
    require(
        np.array_equal(evidence, arrays["evidence"])
        and np.all(degree > 0)
        and np.array_equal(degree, np.bitwise_count(raw["masks"][selected]).sum(1)),
        "wrong equation prior",
    )
    result = evidence.astype(np.float64) + x["delta"][selected] + np.log(degree.astype(np.float64))
    require(np.isfinite(result).all(), "invalid equation cost")
    return result
