"""Cross-count exact global series discoveries against older emitted raw and gated supports."""

import json

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import novel_convergence_grade as pair
from scripts.discovery import series_grade as grade
from scripts.discovery import valence_guided_grade as baseline

io = grade.io
OLD = "d3813190965d949f41458f001cbdb432553e3abe213a8e855611d033ec50a04a"
SEAL = "b2b62466c0678053ef983f859674264095693f75a3347d1cfb3f6043816202c5"


def run(scope):
    x, _, axes = grade.load()
    receipt = json.loads(checked(grade.ROOT / "grade.json", SEAL).read_bytes())
    io.require(
        receipt["bank"] == grade.PIN and receipt["program"] == io.digest(grade.__file__), "different grade"
    )
    _, old = pair.load(OLD)
    sk = grade.export.skeletons(x.raw, x.off)
    start = 0
    results = {}
    for role in io.ROLES:
        owners, keys, skeleton, known, masks = baseline.prior(role)
        n = len(keys)
        io.require(
            axes[role] == grade.products.issue.inputs.raw(role).sha256
            and np.array_equal(old[role + "_owner"], np.arange(start, start + n)),
            "axis",
        )
        table = x.idx[0, start : start + n]
        r, j = np.nonzero((table >= 0) & ((sk[table] == skeleton[:, None]) | (sk[table] == 0)))
        ids, back = np.unique(table[r, j], return_inverse=True)
        words = grade.export.literals(x.raw, x.off, ids, grant())
        hit = chem.metric_keys([s or None for s in words], workers=grant())[back.ravel()] == keys[r]
        have = np.bincount(r[hit], minlength=n) > 0
        start += n
        for name in ("fresh", "combined", "raw"):
            known["pair_" + name] = old["support_" + name][old[role + "_owner"]]
        known["either_raw"] = known["balanced"] | known["duplex"]
        known["either_external"] = known["balanced_external"] | known["duplex_external"]
        known["combined"] = known["either_raw"] | known["pair_combined"]
        for key in (
            ("np", "enveda") if role == "history" else ("unindexed", "unindexed_unknown", "unindexed_known")
        ):
            mask = masks[key]
            expected = receipt["metrics"].get(role + "_" + key + "_count")
            if expected is not None:
                io.require(expected["any"][0] == int((mask & have).sum()), "different discovery counts")
            d = {
                k: [int((mask & prior).sum()), int((mask & have & ~prior).sum())]
                for k, prior in known.items()
            }
            results[key] = dict(n=int(mask.sum()), found=int((mask & have).sum()), support_and_increment=d)
            print(key, results[key], flush=True)
    io.publish(
        grade.ROOT / "novel.json",
        scope,
        program=io.digest(__file__),
        prior=OLD,
        grade=SEAL,
        producers=baseline.stage.SETS,
        counts=results,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
