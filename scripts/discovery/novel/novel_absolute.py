"""Audit the cross-parent native energy and restore all singleton prices once."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import novel_absolute as law
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_site_mix as mix
from scripts.discovery import rel_completion_branch_scale as prices
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_absolute_20261212")
PIN = "3b4481ae52068dd4c61e4c8fc35cc860481c44fe782609233229a8e937938068"


def binding():
    return dict(
        role="fit",
        support=mix.PHYSICAL,
        source=mix.physical.binding(),
        prices=mix.SITE,
        partition=PIN,
        policy=mix.placement.binding(),
        scale=io.digest(prices.__file__),
        activation=io.digest(mix.__file__),
        model=io.digest(law.__file__),
        issuer=io.digest(__file__),
        controls=list(law.DIRECT),
        features=list(law.SUPPORT),
        allow_evaluation=False,
        allow_promotion=False,
    )


def issue():
    require(prices.PRICES == mix.SITE and prices.ARMS[0] == "native", "changed teacher cost")
    _, q = mix.physical.load(mix.PHYSICAL)
    _, h = mix.physical.supply.load(mix.physical.PARENTS)
    rows = q["row"]
    parent, sid, shift, target = (h[k][rows] for k in ("native", "sid", "shift", "target"))
    count = np.bincount(rows)[rows].astype(np.int32)
    require(np.array_equal(h["owner"][rows], h["who"][q["owner"]]), "different sources")
    del h
    _, ptr, site = mix.placement.load(mix.SITE)
    start = mix.axis(q, ptr)
    z = prices.partition(PIN)[q["physical"], 0]
    require(np.isfinite(z).all(), "missing raw costs")
    native, chosen, links, pool, worst = law.project(
        start,
        q["offsets"],
        q["code"],
        q["degree"],
        site[:, 0],
        z,
        q["reference"],
        sid,
        shift,
        target,
        parent,
        count,
    )
    order = np.argsort(links)
    require(np.isfinite(pool).all() and np.isfinite(native).all(), "broken evidence")
    path = ROOT / "energy.npz"
    with TemporaryDirectory(dir=ROOT) as scratch:
        tmp = Path(scratch) / path.name
        np.savez(tmp, native=native, chosen=chosen, address=links[order], support=pool[order], logz=z)
        require(not path.exists(), "prior publication")
        tmp.rename(path)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        owners=len(q["ptr"]) - 1,
        cases=len(native),
        positions=len(q["code"]),
        multiple=len(links),
        singletons=int((q["width"] == 1).sum()),
        worst=worst,
        native=np.percentile(native, [0, 5, 50, 95, 100]).tolist(),
        minimum=pool.min(0).tolist(),
        maximum=pool.max(0).tolist(),
    )


def load(pin):
    doc = read_receipt(ROOT / "energy.json", pin)
    require(doc["binding"] == binding(), "changed energy policy")
    with np.load(checked(ROOT / "energy.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "energy.json", result)
