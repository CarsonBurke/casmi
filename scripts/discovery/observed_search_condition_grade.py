"""Single-source elemental policy controls on the already exposed opportunity assays."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_search_absent_grade as grade
from scripts.discovery import observed_search_condition_issue as issue
from scripts.discovery.refit_model_data import digest, require

PIN = "ba76b166e2254ab7d07a515fa6b938a54a4212733727ef3eff5b696ec5b59b99"
CONTROL = "228a1307387a08484c78d63c9fea2fc7e7df8a11f013eff09b8f4f310ddf8f1d"
CONTRASTS = ((4, 0), (5, 1), (6, 2), (7, 3), (5, 3), (6, 3), (7, 5))


def collect(role, target, g):
    n = len(target.source)
    positions = np.zeros((2, n, len(issue.ARMS)), np.int32)
    seen = np.zeros(n, bool)
    buckets = grade.MODEL.buckets(target.formula) + 1
    parent = np.zeros((2, n), bool)
    for stage in ("profile", "fit") if role == "fit" else (role,):
        table, raw, extra = issue.load(PIN, stage)
        off = table["off"]
        rows = np.searchsorted(target.source, table["source"])
        require(
            np.array_equal(target.source[rows], table["source"]) and not seen[rows].any(), "changed owner"
        )
        seen[rows] = True
        found = grade.positions(raw, off, g.formula, target.formula[rows])
        local = found - off[:-1]
        if target.contacts is not None:
            holder, delta = target.contacts
            remap = np.full(n, -1, np.int32)
            remap[rows] = np.arange(len(rows))
            keep = remap[holder] >= 0
            subset = grade.Targets(
                target.source[rows],
                target.formula[rows],
                target.family[rows],
                {"correct_parent": target.masks["correct_parent"][rows]},
                (remap[holder[keep]], delta[keep]),
            )
            parent[:, rows] = np.stack(grade.legal_parents(subset, raw, found, buckets[rows]))
        for j, scope in enumerate((np.zeros(len(rows), np.int32), buckets[rows])):
            permitted = (found >= 0) & (table["counts"][found.clip(min=0), scope] > 0)
            for k, source in enumerate((table, extra)):
                choice = source["positions"][np.arange(len(rows)), scope]
                match = (choice == local[:, None, None]) & permitted[:, None, None]
                require((match.sum(2) <= 1).all(), "ambiguous formula membership")
                positions[j, rows, k * 4 : k * 4 + 4] = np.where(match.any(2), match.argmax(2) + 1, 0)
    require(seen.all(), "incomplete projection")
    return positions, parent


def read(role, target, grid, original):
    rankings, parent = collect(role, target, grid)
    out = {}
    for j, name in enumerate(("complete", "omitted")):
        ranks = rankings[j]
        scores = np.stack([(ranks > 0) & (ranks <= depth) for depth in grade.K], axis=2)
        results = {}
        for key, mask in target.masks.items():
            if not mask.any():
                continue
            hit = scores[mask]
            at = hit.sum(0)
            control = original["cells"][key][name]
            for i, arm in enumerate(grade.MODEL.ARMS):
                expected = control["arms"][arm]
                require([expected["at" + str(k)] for k in grade.K] == at[i].tolist(), "changed 40217 control")
            report = dict(n=len(hit), at=at.tolist())
            if target.contacts is not None:
                legal = parent[j, mask]
                report.update(legal=int(legal.sum()), retained=hit[legal].sum(0).tolist())
                require(report["legal"] == expected["graph_possible"], "changed graph support")
            if (
                key in ("all", "unindexed", "synthetic", "c3", "np", "enveda", "tims", "novel_absent")
                and len(hit) >= 20
            ):
                changes = np.stack([hit[:, a].astype(np.int8) - hit[:, b] for a, b in CONTRASTS], axis=1)
                _, ci = grade.round_grade.intervals(target.family[mask], changes, draws=8192)
                report.update(
                    delta=changes.mean(0).tolist(),
                    sim95=ci.tolist(),
                    won=(changes > 0).sum(0).tolist(),
                    lost=(changes < 0).sum(0).tolist(),
                )
            results[key] = report
        out[name] = results
    return out


def audit():
    ref = grade.issue.ROOT / "grade.json"
    require(digest(ref) == CONTROL, "prior grade changed")
    previous = json.loads(ref.read_bytes())["results"]
    grid = grade.issue.prior.observation.obs.catalogue()
    labels = grade.released.grade_keys()
    out = {}
    for role in grade.issue.PLANS:
        target = grade.fit() if role == "fit" else grade.exposed(role, labels[role][0], grid)
        out[role] = read(role, target, grid, previous[role])
        print(role, out[role]["complete"]["all"]["at"], flush=True)
    return dict(
        results=out,
        pin=PIN,
        control=CONTROL,
        arms=list(issue.ARMS),
        depths=list(grade.K),
        contrasts=list(CONTRASTS),
        code=digest(__file__),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = audit()
        doc.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / "step_grade.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), doc["usage"], doc["scope"])
