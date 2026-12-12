"""Graph-forming operations admitted by calibrated parents. No outcome access."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import novel_operator as law
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_full_sources as supply
from scripts.discovery import rel_completion_branch_identity as closure
from scripts.discovery import rel_completion_branch_release as ops
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_operator_20261212")
PARENTS = "65d2040f628db9bc67b3ebab7a4481d854f0e5c6f4241d57fd09a5cc0b0cc74c"
ACTIONS = "b2a26ad340dbc6a4e8fcc780056de2a53157030acabd7c251379aa5398e8ea02"
PHYSICAL = "e4e6e0dfa3b59860e35a1d6e5e4fc0ae5b26b78a1ac7a549f151c90d88c62356"
ARM = 1


def binding():
    return dict(
        role="fit",
        parents=PARENTS,
        prior=supply.binding("fit"),
        actions=ACTIONS,
        identity=PHYSICAL,
        arm=ARM,
        ops=io.digest(ops.__file__),
        graph=io.digest(law.__file__),
        issuer=io.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def issue():
    _, h = supply.load(PARENTS)
    x = ops.load(ACTIONS, moves=False)
    proof, a = closure.load(PHYSICAL)
    require(
        x.source_pin == PARENTS
        and proof["binding"]["products"] == ACTIONS
        and np.array_equal(x.digest, a["digest"][a["index"]]),
        "inconsistent product graph",
    )
    n = len(a["digest"])
    physical = a["index"]
    del a
    active = np.flatnonzero((x.length > 0) & h["eligible"][x.row, ARM]).astype(np.int32)
    row = x.row[active]
    rule = x.rule[active]
    parent = x.sid[active]
    question = x.owner[active]
    origin = x.start[active]
    width = x.length[active]
    total = int((h["eligible"][x.row, ARM]).sum())
    del x
    who = h["who"]
    index = np.full(70902, -1, np.int32)
    index[who] = np.arange(len(who))
    owner = index[question]
    ptr = np.r_[0, np.bincount(owner, minlength=len(who)).cumsum()]
    require(np.all(np.diff(owner) >= 0) and np.array_equal(h["sid"][row], parent), "invalid owner sorting")
    offsets, code, boundary, global_id, degree, agreement = law.project(
        ptr, origin, width, parent, physical, n
    )
    costs = (h["native"][row] + h["evidence"][row, ARM]).astype(np.float64)
    count = np.bincount(row)
    reference = costs - np.log(count[row])
    require(
        np.isfinite(reference).all() and np.all(np.isfinite(agreement)) and np.all(degree > 0),
        "invalid reference",
    )
    path = ROOT / "physical.npz"
    with TemporaryDirectory(dir=ROOT) as scratch:
        temp = Path(scratch) / path.name
        np.savez(
            temp,
            ptr=ptr,
            owner=owner,
            physical=active,
            row=row,
            rule=rule,
            width=width,
            offsets=offsets,
            code=code,
            boundary=boundary,
            global_id=global_id,
            degree=degree,
            agreement=agreement,
            reference=reference,
        )
        require(not path.exists(), "previously issued")
        temp.rename(path)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        all=total,
        active=len(active),
        owners=len(who),
        actions=len(code),
        graphs=len(global_id),
        paired=int((degree > 1).sum()),
        operators=np.percentile(np.diff(ptr), [0, 10, 25, 50, 90, 95, 99, 100]).tolist(),
        depth=np.percentile(width, [0, 10, 25, 50, 90, 95, 99, 100]).tolist(),
        products=np.percentile(np.diff(boundary), [0, 10, 25, 50, 90, 95, 99, 100]).tolist(),
        unique=[int((degree >= k).sum()) for k in (1, 2, 3, 4, 6, 8, 16, 32)],
        agreement=np.max(agreement, axis=0).tolist(),
    )


def load(pin):
    doc = read_receipt(ROOT / "physical.json", pin)
    require(doc["binding"] == binding(), "wrong physical owner roster")
    with np.load(checked(ROOT / "physical.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "physical.json", result)
