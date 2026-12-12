"""Seal all policy scores and measure exact physical prefix work before export."""

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_prefix as law
from casmi.inverse import local_rank
from scripts.discovery import analog_memory_all_child as full
from scripts.discovery import analog_memory_counterfactual as counter
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_density as density
from scripts.discovery import observed_issue_rank as index
from scripts.discovery import rel_completion_raw_emit as old
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = density.base.ROOT
COUNT = "c472b2eddc0c2a00d759f3e364116cfdae77f0c50b77938e9d9a1d3f90e8fbc9"
SITE = "dd68210bc652ac8b10b15fc7a522eccec25a065fb18e1ccbb413950d1c609991"
CHILD = "4729c1bd0e5b8d56df03f945364b1087a7c2cd86d170998e62321dca1c0ff0c2"
SITE_ARMS = ("site", "site_max", "coverage", "reversed")
CHILD_ARMS = ("child_site", "child_coverage")
ARMS = (*density.base.BRANCHES, *density.local.NAMES, *SITE_ARMS, *CHILD_ARMS, "outside_child")


def binding():
    return dict(
        score=density.base.PIN,
        base=density.PIN,
        density=COUNT,
        site=SITE,
        child=CHILD,
        indexed=old.RANKED,
        law=io.digest(local_rank.__file__),
        operator=io.digest(__file__),
        order=list(ARMS),
        priors=local_rank.PRIORS.tolist(),
        allow_promotion=False,
        oracle_inventory=False,
    )


def controls():
    published = old.order.load(old.RANKED)
    require(
        published["sid"].shape == published["joint"].shape == (2283, 128)
        and np.array_equal(np.isfinite(published["joint"]), published["sid"] >= 0),
        "unknown control",
    )
    return published["sid"], published["joint"]


def support(links, table):
    private, counts = density.load(COUNT)
    expected = density.local.probe(links["ptr"], table["score"][1], density.DEPTH)
    require(np.array_equal(expected, private), "wrong parent probe set")
    rows = density.base.graph.load(density.base.model.encoding.PIN)[1]
    a, b = counter.load(), full.load()
    for ref, pin in ((a, SITE), (b, CHILD)):
        require(
            ref.sha256 == pin
            and ref.drawings == density.base.model.encoding.PIN
            and np.array_equal(ref.request, rows["request"])
            and np.array_equal(ref.graph, rows["graph"]),
            "different site assignments",
        )
    scores = np.empty((len(ARMS), len(links["slots"])), np.float64)
    scores[:] = table["score"][1]
    scores[: len(density.base.BRANCHES)] = table["score"]
    for j, name in enumerate(density.local.NAMES):
        scores[ARMS.index(name), private] += np.log1p(counts[:, j])
    for name in SITE_ARMS:
        scores[ARMS.index(name)] += 8.0 * local_rank.powers(a, links, name)
    for name in CHILD_ARMS:
        scores[ARMS.index(name)] += 8.0 * local_rank.powers(b, links, name.removeprefix("child_"))
    scores[-1] = scores[ARMS.index("child_site")]
    scores[-1, private] += np.log1p(counts[:, 0])
    require(np.array_equal(np.isfinite(scores).all(0), ~table["duplicate"]), "lost offer")
    return scores


def initial(links, scores, sid, joint):
    """Count molecules requiring actual export and catalogue conflicts, including boundary ties."""
    catalogue = index.catalogue._read("skel")
    spell, new, old_keys = set(), set(), set()
    for i, row in enumerate(sid):
        sl = slice(*links["ptr"][i : i + 2])
        top = [local_rank.potential(joint[i], arm[sl]) for arm in scores]
        unique = np.unique(np.concatenate(top))
        physical = links["slots"][sl][unique]
        kept = row[row >= 0]
        known, pending = law.ambiguous(kept, catalogue[kept], physical, links["skeleton"][physical])
        spell.update(physical)
        new.update(pending)
        old_keys.update(known)
    return dict(spells=len(spell), new=len(new), old=len(old_keys))


def issue():
    before = perf_counter()
    _, links, _ = density.base.model.load(density.base.PIN)
    _, table = density.base.load(density.PIN)
    sid, joint = controls()
    ready = perf_counter()
    scores = support(links, table)
    priced = perf_counter()
    prefixes = initial(links, scores, sid, joint)
    path = ROOT / "rank.npy"
    with path.open("xb") as f:
        np.save(f, scores, allow_pickle=False)
    return dict(
        binding=binding(),
        initial=prefixes,
        sha=io.digest(path),
        shape=list(scores.shape),
        load_s=ready - before,
        price_s=priced - ready,
        survey_s=perf_counter() - priced,
    )


def load(pin):
    doc = read_receipt(ROOT / "rank.json", pin)
    require(doc["binding"] == binding(), "changed writer score prescription")
    scores = np.load(checked(ROOT / "rank.npy", doc["sha"]), allow_pickle=False)
    require(list(scores.shape) == doc["shape"], "changed competition axes")
    return scores


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "rank.json", result)
