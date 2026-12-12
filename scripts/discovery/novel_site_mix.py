"""Issue complete held-family graph likelihoods from independently frozen conditionals."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import novel_site
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_operator as physical
from scripts.discovery import novel_operator_fit as fit
from scripts.discovery import rel_completion_branch_partition as placement
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_site_20261212")
PHYSICAL = "7889b4f4d4f4af43ca60f90f7f34086c37a0a4a7fc6f689c55c3fa51dd1049a0"
OPERATOR = "40bc3d024a4ea5866f3a45989ff64f1415c2bcbccc1b0ce559e190b4c1f26250"
SITE = "1f0f35599680c594cc71cbf389b081be775c8c783867b2540fbfd1e74161d25a"
PARENTS = ("reference", *fit.law.ARMS)
ARMS = (
    ("reference", "native"),
    ("reference", "paired"),
    *(("uniform", pos) for pos in placement.ARMS),
    *((parent, "paired") for parent in ("event", "product", "natural", "omitted")),
)
PRIMARY = ARMS.index(("uniform", "paired"))


def binding():
    return dict(
        role="fit",
        physical=PHYSICAL,
        operator=OPERATOR,
        conditional=SITE,
        identity=physical.binding(),
        selection=fit.binding(),
        placement=placement.binding(),
        hypotheses=[list(a) for a in ARMS],
        primary=PRIMARY,
        marginal=io.digest(novel_site.__file__),
        producer=io.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def axis(q, ptr):
    r = q["physical"]
    require(
        r[0] >= 0
        and r[-1] + 1 < len(ptr)
        and np.all(np.diff(r) > 0)
        and np.array_equal(np.diff(ptr)[r], q["width"])
        and np.array_equal(np.diff(q["offsets"]), q["width"])
        and np.all(np.diff(q["ptr"]) > 0),
        "different legal actions",
    )
    return ptr[r]


def issue():
    _, q = physical.load(PHYSICAL)
    _, op = fit.load(OPERATOR)
    doc, ptr, sites = placement.load(SITE)
    require(
        fit.labels.PIN == PHYSICAL
        and op["score"].shape == (len(PARENTS) - 1, len(q["owner"]))
        and doc["binding"]["pilot"]["arms"] == list(placement.ARMS),
        "changed action support or likelihood",
    )
    starts = axis(q, ptr)
    pairs = np.array([(PARENTS.index(arm), placement.ARMS.index(pos)) for arm, pos in ARMS])
    options = np.column_stack((q["reference"], op["score"].T))
    require(np.isfinite(options).all(), "nonfinite operator logit")
    del op
    n = len(q["ptr"]) - 1
    m = len(q["global_id"])
    path = ROOT / "graph.f32"
    worst = 0.0
    times = []
    with TemporaryDirectory(dir=ROOT) as scratch:
        dst = Path(scratch) / path.name
        with dst.open("xb") as f:
            for start in range(0, n, 64):
                tick = perf_counter()
                logp, error = novel_site.marginal(
                    q["ptr"],
                    q["offsets"],
                    q["code"],
                    q["boundary"],
                    starts,
                    start,
                    min(n, start + 64),
                    options,
                    sites,
                    pairs,
                )
                worst = max(worst, error)
                logp.tofile(f)
                times.append(perf_counter() - tick)
        require(
            not path.exists() and dst.stat().st_size == m * len(pairs) * 4, "incomplete or repeated issue"
        )
        dst.rename(path)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        owners=n,
        graphs=m,
        placements=len(q["code"]),
        operators=len(starts),
        worst=worst,
        warm=sum(times[1:]),
        cold=times[0],
    )


def load(pin):
    doc = read_receipt(ROOT / "issue.json", pin)
    require(doc["binding"] == binding(), "different action supports")
    z = np.memmap(checked(ROOT / "graph.f32", doc["sha"]), dtype="<f4", mode="r").reshape(-1, len(ARMS))
    require(len(z) == doc["graphs"], "incomplete graph score")
    return doc, z


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "issue.json", result)
