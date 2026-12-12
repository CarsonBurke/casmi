"""Present generated W proposals to the shared physical reader before spelling."""

from types import SimpleNamespace

import numpy as np

from scripts.discovery import analog_parent
from scripts.discovery.observed_bundle import require


def menu(result):
    """Convert the physical formula table into slot order, preserving spent positions.

    Gain is raw corroboration. Only the downstream joint reader knows which formulas
    have catalogue offers and can therefore retain the corresponding excess.
    """
    index = result["index"]
    live = index > 0
    require(
        index.ndim == 2
        and index.dtype == np.int32
        and index.min(initial=0) >= 0
        and index.max(initial=0) < len(result["off"])
        and np.array_equal(live, result["valid"])
        and np.array_equal(live, np.isfinite(result["before"]))
        and np.isneginf(result["before"][~live]).all()
        and not result["gain"][~live].any()
        and not result["structure"][~live].any(),
        "inconsistent W prices",
    )
    formula = np.zeros((*index.shape, 16), np.int32)
    formula[live] = result["formula"][index[live] - 1]
    return SimpleNamespace(
        raw=result["raw"],
        off=result["off"],
        digest=result["digest"],
        index=index,
        formula=formula,
        native=result["structure"],
        before=result["before"],
        gain=result["gain"],
        receipt=result.get("receipt", {}),
    )


def propose(root, pins, grid, search, scorer, inventory, workers):
    """One reconstruction per physical parent edit across all supported measurements."""
    require(np.array_equal(search.banned, inventory.banned), "different W proposal and lookup inventories")
    assets = analog_parent.open_assets(root, pins, inventory, parent=root / "ancestors")
    return menu(analog_parent.issue(assets, grid, search, scorer, workers=workers))
