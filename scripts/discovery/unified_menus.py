"""Build independent measured fragment menus. No catalogue success flags here."""

from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_graphs, unified_inputs
from scripts.discovery import unified_projection as projection
from scripts.discovery.frontier_real import require
from scripts.discovery.unified_inputs import ROOT

PROXY = "b55e2e0bd0050276fcc686272528415571f76e8c5dedc615a4db9dd4f3d3369c"
WIDTH = 117


def source():
    doc = projection.rotation_grade_issue.read_receipt(ROOT / "fragments.json", PROXY)
    require(doc["binding"] == projection.binding(), "invalid projection")
    return doc


def proxy(pin):
    require(pin == PROXY, "unknown fragment receipt")
    owners, formula = unified_inputs.load(projection.QUERIES)
    path = ROOT / "fragments.f32"
    require(grammar.digest(path) == source()["fragments"], "changed fragments")
    scores = np.memmap(path, dtype="<f4", mode="r", shape=(len(owners), projection.SIZE))
    return owners, formula, scores


def binding():
    return dict(
        proxy=PROXY,
        code=grammar.digest(__file__),
        builder=grammar.digest(unified_graphs.__file__),
        execution=projection.binding(),
        reuse=grammar.digest(unified_graphs.reuse.__file__),
        search=grammar.digest(unified_graphs.search.__file__),
        cap=unified_graphs.search.K,
        projection=grammar.digest(unified_graphs.pack.__file__),
        width=WIDTH,
    )


def validate(menu, n):
    group, off, ptr, slots, old = (menu[k] for k in ("group", "off", "ptr", "slots", "old"))
    require(
        all(a.ndim == 1 and a.dtype.kind == "i" for a in (group, off, ptr, slots, old)), "bad menu format"
    )
    require(
        len(group) == n
        and len(off) > 1
        and len(ptr) == n + 1
        and ptr[0] == off[0] == 0
        and off[-1] == len(old)
        and ptr[-1] == len(slots)
        and (np.diff(off) >= 0).all()
        and (np.diff(ptr) >= 0).all()
        and (np.diff(ptr) <= unified_graphs.search.K).all()
        and ((group >= 0) & (group < len(off) - 1)).all(),
        "invalid axes",
    )
    outer = np.repeat(group, np.diff(ptr))
    require(((slots >= off[outer]) & (slots < off[outer + 1])).all(), "foreign structure")
    require(np.bincount(slots, minlength=len(old)).all(), "unpriced physical structure")
    same = np.ones(len(slots), bool)
    same[ptr[:-1][np.diff(ptr) > 0]] = False
    require((np.diff(slots)[same[1:]] > 0).all(), "duplicate or unsorted owner menu")


def run():
    before = perf_counter()
    owners, formula, prices = proxy(PROXY)
    start = perf_counter()
    menu = unified_graphs.build(owners, formula, prices, ROOT)
    end = perf_counter()
    validate(menu, len(owners))
    n = len(menu["old"])
    exact = ROOT / "exact.i32"
    bits = ROOT / "bits.u8"
    require(exact.stat().st_size == n * WIDTH * 4 and bits.stat().st_size == n * 1152, "wrong byte count")
    path = ROOT / "menu.npz"
    with path.open("xb") as f:
        np.savez(f, **menu)
    return dict(
        binding=binding(),
        menu=grammar.digest(path),
        bits=grammar.digest(bits),
        exact=grammar.digest(exact),
        slots=len(menu["slots"]),
        unique=n,
        reused=int((menu["old"] >= 0).sum()),
        empty=int((np.diff(menu["ptr"]) == 0).sum()),
        auth_s=start - before,
        build_s=end - start,
        seal_s=perf_counter() - end,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc)
    grammar.stamp(ROOT / "menus.json", doc)
