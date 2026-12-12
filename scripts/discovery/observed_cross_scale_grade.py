"""Identify score changes left unexplained by chemistry scale on the two exposed rosters."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_cross_scale as issue
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

PIN = "7b6aa3dc2a8045a1070fe55169656e3de5cb6638eb81ea058fbe22a0edd455ef"
REFERENCE = {
    "history": "09f6e4c055a80c8584c9553a911216e1fd835855ee4cc7709e91f100777b8c25",
    "prospective": "bbeb46ae4d0c750ff7624660c7c7b2f810e22d71fdf671007a791ccb67fd7f63",
}
TOL = 1e-5


def attribution(values):
    """Shapley contributions over the two replacement orders, represented as paired means."""
    out = dict(values)
    for old in issue.OLD:
        effect = {}
        for key, left, right in issue.ATTRIBUTION:
            label = old + "_attribution_" + key
            add = out[label + "_after"] = 0.5 * (values["cross"] + values[old + "_" + left])
            sub = out[label + "_before"] = 0.5 * (values[old] + values[old + "_" + right])
            effect[key] = add - sub
        for a, b in (("scale", "direction"), ("formula", "within")):
            require(
                np.allclose(effect[a] + effect[b], out["cross"] - out[old], rtol=0, atol=1e-10),
                "inexact attribution",
            )
    return out


def endpoints(family, rows, losses, draws=8192):
    """Bootstrap all retained components together, holding diagnostic scales fixed."""
    hit = rows["cross"]["match"]
    components = {
        "structure": attribution({k: v[0] for k, v in losses.items()}),
        "formula": attribution({k: v[1] for k, v in losses.items()}),
        "total": attribution({k: v["nll"] for k, v in rows.items()}),
    }
    effects = {}
    for old in issue.OLD:
        for key in ("scale", "direction", "local", "residual"):
            name = old + "_attribution_" + key
            left, right = name + "_after", name + "_before"
            if key == "local":
                left, right = old + "_local", old
            if key == "residual":
                left, right = "cross", old + "_local"
            for endpoint, values in components.items():
                effects[old, key, endpoint] = (values[left] - values[right])[hit]
    matrix = np.column_stack(list(effects.values()))
    ci, sim = round_grade.intervals(family[hit], matrix[..., None], draws=draws)
    report = {}
    for j, (old, key, name) in enumerate(effects):
        report.setdefault(old, {}).setdefault(key, {})[name] = dict(
            delta=float(matrix[:, j].mean()), ci95=ci[j, 0].tolist(), simultaneous95=sim[j, 0].tolist()
        )
    return report


def rivals(menu, target, reference, new):
    """Choose the old rival by complete probability, compare evidence with the base subtracted."""
    g = issue.Geometry(menu.groups, menu.scores)
    old = reference[g.cells]
    after = new[g.cells]
    offer = g.recover(np.arange(len(old)))
    hit = target < menu.sid.shape[1]
    idx = np.flatnonzero(hit)
    candidate = offer[idx, target[hit]].astype(np.int64)
    group = g.structure.index[candidate]
    hits = np.zeros(len(g.owners), bool)
    hits[g.formula.index[group]] = True
    require(np.array_equal(g.owners[hits], idx), "wrong owner of matched answer")
    prior = {"structure": g.base, "formula": g.mass}
    scores = {"structure": (old, after), "formula": (g.structure.total(old), g.structure.total(after))}
    result = {}
    for name, yes, spans in (("structure", candidate, g.structure), ("formula", group, g.formula)):
        original, final = scores[name]
        pos = spans.index[yes]
        eligible = spans.length[pos] > 1
        # One position per physical group or owner, stable on exact ties.
        other = original.copy()
        other[yes] = -np.inf
        maximum = np.maximum.reduceat(other, spans.starts)
        best = np.where(other == maximum[spans.index], np.arange(len(other)), len(other))
        rival = np.minimum.reduceat(best, spans.starts)[pos[eligible]]
        truth = yes[eligible]
        owner = idx[eligible]
        require(
            np.all((rival != truth) & (spans.index[truth] == spans.index[rival])),
            "unpaired competing formula or isomer",
        )
        prior_gap = prior[name][truth] - prior[name][rival]
        x = original[truth] - original[rival]
        y = final[truth] - final[rival]
        a, b = x - prior_gap, y - prior_gap
        result[name] = dict(
            owner=owner,
            positive=(a < -TOL) & (b > TOL),
            negative=(a > TOL) & (b < -TOL),
            after=(y > TOL) & (x < -TOL),
            before=(x > TOL) & (y < -TOL),
            past=a,
            present=b,
        )
    return result


def summarize(mask, rows, losses, anchored):
    hit = mask & rows["cross"]["match"]
    values = {}
    for name, row in rows.items():
        s, f = losses[name]
        values[name] = dict(
            rr=float(row["rr"][mask].mean()),
            within=float(row["within"][mask].mean()),
            first=float(row["first"][mask].mean()),
            formula_nll=float(f[hit].mean()) if hit.any() else None,
            structure_nll=float(s[hit].mean()) if hit.any() else None,
        )
    incidence = {}
    for old, parts in anchored.items():
        incidence[old] = {}
        for index, term in enumerate(("structure", "formula")):
            event = parts[term]
            owner = event["owner"]
            eligible = mask[owner]
            component = losses["cross"][index] - losses[old + "_local"][index]
            strata = {}
            for kind, select in (
                ("all", eligible),
                ("positive", eligible & event["positive"]),
                ("negative", eligible & event["negative"]),
                ("neither", eligible & ~event["positive"] & ~event["negative"]),
            ):
                ii = owner[select]
                strata[kind] = dict(
                    count=len(ii),
                    surpassed=int(event["after"][select].sum()),
                    fell_behind=int(event["before"][select].sum()),
                    loss_sum=float(component[ii].sum()),
                    rr_sum=float((rows["cross"]["rr"][ii] - rows[old + "_local"]["rr"][ii]).sum()),
                    mean_old=float(event["past"][select].mean()) if len(ii) else None,
                    mean_new=float(event["present"][select].mean()) if len(ii) else None,
                )
            require(
                abs(strata["all"]["loss_sum"] - component[hit].sum()) < 1e-8,
                "unmatched loss attributed to rival",
            )
            incidence[old][term] = strata
    return dict(n=int(mask.sum()), hit=int(hit.sum()), scores=values, rivals=incidence)


def assess(role):
    require(role in REFERENCE, "not an exposed development role")
    actual, receipt = issue.load(PIN)
    menu, values = actual[role]
    del actual
    path = issue.event.ROOT / issue.cross.TRIAL / f"{role}_grade.json"
    require(data.digest(path) == REFERENCE[role], "wrong signed control")
    control = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    require(
        data.sha(bank.ids) == receipt["reports"][role]["owners"] == control["owners"]
        and control["pin"] == issue.PIN,
        "wrong raw roster",
    )
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        data.sha(labels.family) == control["family"] and data.sha(labels.truth_key) == control["truth"],
        "changed retained identities",
    )
    slot = ladder.target_slots(menu, labels)
    rows = common.outcomes(values, menu, slot)
    losses = audit.costs(menu, values, slot, rows)
    rr = attribution({k: v["rr"] for k, v in rows.items()})
    points, comparisons = common.intervals(role, labels.family, labels.cells, rr, tuple(issue.pairs()))
    require(
        all(abs(points[a] - control["prices"]["products." + a]) < 1e-12 for a in (*issue.OLD, "cross")),
        "different original orders",
    )
    anchors = {}
    for old in issue.OLD:
        require(
            np.allclose(losses[old + "_anchor"], losses["cross"], rtol=0, atol=1e-10)
            and np.allclose(losses[old + "_within"][0], losses["cross"][0], rtol=0, atol=1e-10)
            and np.allclose(losses[old + "_within"][1], losses[old][1], rtol=0, atol=1e-10)
            and np.allclose(losses[old + "_formula"][0], losses[old][0], rtol=0, atol=1e-10)
            and np.allclose(losses[old + "_formula"][1], losses["cross"][1], rtol=0, atol=1e-10),
            "incorrect isolated component",
        )
        anchors[old] = rivals(menu, slot, values[old], values["cross"])
    details = {
        key: summarize(mask, rows, losses, anchors)
        for key, mask in labels.cells.items()
        if mask.any() and (rows["cross"]["match"] & mask).any()
    }
    return dict(
        issue=PIN,
        reference=REFERENCE[role],
        role=role,
        families=control["family"],
        truth=control["truth"],
        prices=points,
        anchor_changed={a: int(np.sum(rr[a + "_anchor"] != rr["cross"])) for a in issue.OLD},
        contrasts=comparisons,
        loss=endpoints(labels.family, rows, losses),
        draws=8192,
        details=details,
        grader=data.digest(__file__),
        helpers={m.__name__: data.digest(m.__file__) for m in (audit, common, ladder, round_grade)},
        allow_promotion=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=issue.event.ROLES)
    args = cli.parse_args()
    with usage.Scope() as scope:
        result = assess(args.role)
    result.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / f"{args.role}_grade.json"
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print("graded", data.digest(path), result["usage"], result["scope"], result["anchor_changed"])
    for old in issue.OLD:
        print(old, "scale", result["contrasts"][old + "_local - " + old])
        print(old, "remaining", result["contrasts"]["cross - " + old + "_local"])
