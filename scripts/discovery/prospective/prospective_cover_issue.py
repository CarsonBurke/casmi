"""Publish one broad exclusion vector for reference-library work. No assignment labels."""

from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import prospective_export as export
from scripts.discovery.prospective_frame import require, sha

OUTPUT = Path("data/tmp/discovery_prospective_cover_20261212.npy")


def run():
    source = export.roles()
    families = source["family"]
    eligible = source["eligible"]
    denied = np.isin(families, families[eligible]) | (families < 0)
    require(denied.shape == (274194,) and denied[eligible].all(), "incomplete shield")
    with OUTPUT.open("xb") as stream:
        np.save(stream, denied, allow_pickle=False)
    print(sha(OUTPUT), int(denied.sum()), OUTPUT.stat().st_size)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
