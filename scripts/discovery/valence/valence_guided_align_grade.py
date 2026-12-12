"""Independent rank read of source-aligned prices at equal guided support."""

import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.inverse import completion_raw_export as export
from scripts.discovery import valence_guided_align as issue
from scripts.discovery import valence_guided_grade as ref
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

CONTROL = "0daf84efe2466c2bc48bfc11cbcfdc2443f522bd989e94c969cd75503afee077"


PREVIOUS = "6ae125d0d9a97ef81c5536785ec8399a5067fa6e244d99414469b7efa2bd1728"


def run(pin):
    earlier = read_receipt(issue.first.ROOT / "grade.json", PREVIOUS)
    require(earlier["pin"] == issue.PIN, "changed chemistry")
    root = issue.ROOT
    release = read_receipt(root / "receipt.json", pin)
    require(
        release["program"] == digest(issue.__file__)
        and release["law"] == issue.PIN
        and release["arms"] == list(issue.ARMS),
        "unbound chemistry scores",
    )
    prices = issue.io.load(root / "prices.npz", release["payload"]).scores
    old = read_receipt(ref.ROOT / "grade.json", CONTROL)
    require(old["pin"] == issue.first.PIN and old["program"] == digest(ref.__file__), "changed judge")
    owners = read_receipt(ref.ROOT / "receipt.json", issue.source.PIN)
    x, raw, native = issue.first.inputs()
    require(np.array_equal(prices[:, 0], native + x.precursor + np.log(x.weights[:, -1])), "wrong control")
    start = 0
    results = {}
    for role in issue.io.ROLES:
        roster, keys, sk, controls, cells = ref.prior(role)
        require(sha(roster) == owners["reports"][role]["owners"], "changed axes")
        a, b = np.searchsorted(x.owner, [start, start + len(keys)])
        owner = x.owner[a:b] - start
        start += len(keys)
        slots = x.slots[a:b]
        use = np.flatnonzero((x.sk[slots] == 0) | (x.sk[slots] == sk[owner]))
        ids, inverse = np.unique(slots[use], return_inverse=True)
        words = export.literals(raw, x.off, ids, grant())
        metric = chem.metric_keys([s or None for s in words], workers=grant())
        hit = np.zeros(len(owner), bool)
        hit[use] = metric[inverse.ravel()] == keys[owner[use]]
        target = old["results"][role]
        require(
            (len(ids), len(owner), hit.sum()) == (target["screened"], target["count"], target["matches"]),
            "changed labels",
        )
        ranks = {
            arm: ref.grading.rank(len(keys), owner, hit, z)
            for arm, z in zip(issue.ARMS, prices[a:b].T, strict=True)
        }
        added = ~controls["balanced"] & ~controls["duplex"]
        results[role] = {}
        for name, cell in cells.items():
            report = {}
            for key, rank in ranks.items():
                report[key] = dict(
                    total=ref.detail(rank, cell),
                    new=ref.detail(rank, cell & added),
                    **{tag: ref.detail(rank, cell & ~mask) for tag, mask in controls.items()},
                )
            require(report["union"] == target["grade"][name]["union"], "changed prior credits")
            require(
                report["native"] == target["grade"][name]["native"]
                and report["mixed_both"] == earlier["results"][role][name]["both"]
                and report["alone"] == earlier["results"][role][name]["alone"],
                "changed previous ranks",
            )
            results[role][name] = report
            if name in ("np", "enveda", "unindexed"):
                print(name, {k: report[k]["new"] for k in ranks}, flush=True)
    return dict(pin=pin, control=CONTROL, previous=PREVIOUS, results=results, program=digest(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        issue.io.publish(issue.ROOT / "grade.json", scope, **run(parser.parse_args().pin))
