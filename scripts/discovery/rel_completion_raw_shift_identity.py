"""Index every authenticated legal shift by its metric skeleton before grading."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as emit
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_shift_pack as pack
from scripts.discovery.frontier_real import require

PIN = "7415c01b760785566f35e7e5280c9948a77faf42980222a48a876a6a230ec1d5"
ROOT = pack.ROOT


def binding():
    return dict(
        inputs=PIN,
        code=grammar.digest(__file__),
        provider=grammar.digest(emit.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def load(pin):
    d = source.read_receipt(ROOT / "skeleton.json", pin)
    require(d["binding"] == binding(), "different identity proof")
    return np.fromfile(checked(ROOT / "skeleton.u64", d["sha"]), "<u8")


def project():
    menu, raw = pack.drawings(PIN)
    ptr = menu["ptr"]
    live = np.flatnonzero(np.diff(ptr) > 0)
    cuts = np.r_[ptr[live], ptr[-1]]
    block = 8192

    def tile(a):
        return emit.skeletons(raw, cuts[a : a + block + 1])

    sk = np.zeros(len(ptr) - 1, np.uint64)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for j, values in enumerate(pool.map(tile, range(0, len(live), block))):
            sk[live[j * block : (j + 1) * block]] = values
    with (ROOT / "skeleton.u64").open("xb") as f:
        f.write(sk)
    return dict(
        binding=binding(),
        sha=grammar.sha(sk),
        refused=int(len(sk) - len(live)),
        unknown=int((sk[live] == 0).sum()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = project()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc)
    grammar.stamp(ROOT / "skeleton.json", doc)
