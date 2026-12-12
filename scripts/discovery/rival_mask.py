"""Answer-free balanced omission plan on the complete donor-only FIT release."""

import json
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import fit_routes_menu as menus
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_rival_mask_20261212")
MENU = "076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba"
PRIOR = "be2f63c1046e335e3da2950f639764d0052966ac79ccc204379a0bda34e0278a"
WIDTH = 15
DEPTHS = (1, 2, 4, 8, WIDTH)


def plan(width):
    """Row 0 intact. Row k hides physical ordinal k-1 and refills, if available."""
    require(1 <= width <= 127, "invalid menu width")
    base = np.arange(width, dtype=np.int8)
    hidden = np.arange(-1, width, dtype=np.int8)[:, None]
    return base + ((hidden >= 0) & (base >= hidden))


def view(sid, order, intervention):
    """Only visible compacted positions are passed to the operator."""
    require(0 <= intervention < len(order), "unknown intervention")
    return sid[:, order[intervention]]


def binding():
    return dict(
        role="fit",
        owner=menus.fit_routes.fit_projection.OWNERS_SHA,
        release=MENU,
        prior=PRIOR,
        depths=list(DEPTHS),
        width=WIDTH,
        producer=digest(__file__),
        loader=digest(menus.__file__),
    )


def load(pin):
    doc = json.loads(checked(ROOT / "plan.json", pin).read_bytes())
    require(doc["binding"] == binding() and not doc["promotion"], "wrong plan")
    x = io.load(ROOT / "plan.npz", doc["payload"])
    require(
        sha(x.owner) == binding()["owner"]
        and np.array_equal(x.order, plan(WIDTH))
        and x.sid.shape == (menus.N, WIDTH + 1),
        "invalid physical axis",
    )
    return x


def issue(scope):
    m = menus.load(MENU)
    source = json.loads(checked(menus.ROOT / "receipt.json", MENU).read_bytes())["binding"]["proposal"]
    require(
        source["donor_only"]
        and source["roles"] == ["fit"]
        and source["prior"] == PRIOR
        and sha(m.owners) == binding()["owner"],
        "wrong production exposure",
    )
    sid = np.ascontiguousarray(m.sid[:, : WIDTH + 1])
    order = plan(WIDTH)
    counts = {}
    for k in DEPTHS:
        parents = sid[:, : k + 1]
        live = parents[parents >= 0]
        counts[k] = dict(issued=len(live), unique=len(np.unique(live)), short=int((parents[:, -1] < 0).sum()))
    ROOT.mkdir(parents=True, exist_ok=True)
    payload = io.save(ROOT / "plan.npz", owner=m.owners, sid=sid, order=order)
    print(counts, flush=True)
    io.publish(ROOT / "plan.json", scope, binding=binding(), counts=counts, payload=payload)


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
