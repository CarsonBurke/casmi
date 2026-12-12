"""Isolated GNPS diagnostic role with mandatory public residual certification."""

from __future__ import annotations

import json

from scripts.discovery import multiplex_inputs as source
from scripts.discovery import multiplex_residual as review
from scripts.discovery.prospective_frame import require, sha

MEASURED = "263d7e0277cefac756a524147837b81393eec20cec52ebb434770381e20151a3"
AUDIT = "da714bc3a75d948fe4f091b25e530a8bc04c38ae076ca3f6f2891f9a34187d7c"


def load():
    doc = json.loads(source.fit_projection._read(review.OUT, AUDIT))
    require(
        doc["role"] == "isolated_multiplex_custody"
        and doc["approval"] == source.APPROVAL
        and doc["producer"] == sha(review.__file__)
        and doc["result"]["touched"] == 0
        and doc["result"]["groups"] == source.COMPONENTS
        and all(doc[k] is False for k in ("allow_training", "allow_evaluation", "allow_promotion")),
        "multiplex coverage review missing",
    )
    return source._open(source.ROOT, MEASURED)
