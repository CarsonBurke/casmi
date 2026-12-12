"""Open both physical score tapes before diagnosing formula and isomer decisions."""

import argparse
import json

import numpy as np

from casmi import chem, usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_path_mass as mass
from scripts.discovery import observed_search_release as search
from scripts.discovery import observed_transfer_grade as grader
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "b0abef7a0d55d7aa57cb43b5f2a1d2f78e97a887e71be7cd2dd299246c8d5663"
CONTROL = {
    "history": "1fe7677796a80ddcfdc38e7b3941d234760a968383c79671f4066cccfb5cf671",
    "prospective": "28b4a1ca26be0b7b47a154397e570475d2bd5fa34ec798ef453874a8fb3be46e",
}


def costs(menu, scores, slot, rows):
    """Exact identity on every retained answer, not just in the mean."""
    idx = np.flatnonzero(slot < menu.sid.shape[1])
    col = slot[idx]
    valid = menu.sid[idx] >= 0
    member = menu.groups[idx] == menu.groups[idx, col, None]
    out = {}
    for name, z in scores.items():
        a = z[idx]
        total = np.logaddexp.reduce(np.where(valid, a, -np.inf), axis=1)
        amount = np.logaddexp.reduce(np.where(member, a, -np.inf), axis=1)
        structure = np.zeros(len(slot))
        formula = np.zeros(len(slot))
        structure[idx] = amount - z[idx, col]
        formula[idx] = total - amount
        require(
            np.allclose(rows[name]["nll"], structure + formula, atol=1e-10, rtol=0),
            "unaccounted probability",
        )
        out[name] = (structure, formula)
    for name, (s, f) in out.items():
        if name == "base":
            continue
        reader = name.replace("_at_", ".").split(".")[0]
        source = name.split("_at_")[-1] if "_at_" in name else "base" if name.endswith(".fixed") else None
        require(np.allclose(s, out[reader][0], atol=1e-10, rtol=0), "changed conditional odds")
        if source is not None:
            require(np.allclose(f, out[source][1], atol=1e-10, rtol=0), "changed retained mass")
    return out


def summary(mask, rows, losses):
    control = rows["hazard"]
    hit = mask & control["match"]
    measures = {}
    for name, r in rows.items():
        s, f = losses[name]
        gain = hit & (r["rank"] == 1) & (control["rank"] != 1)
        loss = hit & (r["rank"] != 1) & (control["rank"] == 1)
        measures[name] = dict(
            rr=float(r["rr"][mask].mean()),
            first=float(r["first"][mask].mean()),
            paid=float(r["paid"][mask].mean()),
            within=float(r["within"][mask].mean()),
            formula_nll=float(f[hit].mean()) if hit.any() else None,
            structure_nll=float(s[hit].mean()) if hit.any() else None,
            nll=float(r["nll"][hit].mean()) if hit.any() else None,
            true_group_first=int((r["correct_group"] & hit).sum()),
            rescue_group=int((gain & ~control["correct_group"]).sum()),
            rescue_same=int((gain & control["correct_group"]).sum()),
            spoil_group=int((loss & ~r["correct_group"]).sum()),
            spoil_same=int((loss & r["correct_group"]).sum()),
            extreme_group=int((hit & (f > 5)).sum()),
            extreme_structure=int((hit & (s > 5)).sum()),
        )
    return dict(n=int(mask.sum()), retained=int(hit.sum()), scores=measures)


def quantiles(x):
    if not len(x):
        return dict(n=0)
    return dict(
        n=len(x), mean=float(np.mean(x)), quantiles=np.quantile(x, [0, 0.1, 0.5, 0.9, 0.99, 1]).tolist()
    )


def scales(menu, scores, slot, rows):
    live = menu.sid >= 0
    i = np.flatnonzero(slot < menu.sid.shape[1])
    answer = slot[i]
    rival = live[i] & (menu.groups[i] != menu.groups[i, answer, None])
    competitor = rival.any(1)
    out = {}
    for name in mass.READERS:
        d = scores[name] - scores["base"]
        group_shift = scores[name] - scores[name + ".fixed"]
        top = rows[name]["top"][i]
        worst = np.argmax(np.where(rival, scores[name][i], -np.inf), axis=1)
        gap = scores[name][i, worst] - scores[name][i, answer]
        within = rows[name]["within"][i] == 1
        loss = within & competitor & ~rows[name]["correct_group"][i]
        off = group_shift[i, worst] - group_shift[i, answer]
        out[name] = dict(
            slots=quantiles(d[live]),
            truth=quantiles(d[i, answer]),
            first=quantiles(d[i, top]),
            cross_margin=quantiles(gap[competitor]),
            true_group_shift=quantiles(group_shift[i, answer]),
            best_other_shift_minus_true=quantiles(off[competitor]),
            pure_cross_loss=quantiles(gap[loss]),
            pure_cross_shift=quantiles(off[loss]),
        )
    return out


def cases(role, search_bank, menu, scores, slot, rows, losses):
    """Retain development row indices only, for cross-formula reversals and large shifts."""
    routes = search_bank.routes
    products = search.adjustments(role, routes)["products"]
    vectors = catalogue._read("group_formula")
    offset = routes.offsets

    def candidate(i, j):
        g = menu.groups[i]
        group = g[j]
        where = (routes.group[offset[i] : offset[i + 1]] == group).nonzero()[0]
        require(len(where) == 1, "ambiguous physical evidence")
        ix = offset[i] + where[0]
        v = vectors[group].astype(int)
        formula = chem.hill(dict(zip(chem.ELEMENTS, v.tolist(), strict=True)))
        return dict(
            formula=formula,
            mass=float(v @ chem.ELEMENT_MASSES),
            retained=int((g == group).sum()),
            visible=int(routes.visible[ix]),
            channel_bits=int(routes.channels[ix]),
            distance=float(routes.distance[ix]),
            likelihood=float(routes.evidence[ix]),
            chemistry=float(products[ix]),
            native=float(menu.native[i, j]),
            base=float(menu.scores[i, j]),
            increments={a: float(scores[a][i, j] - menu.scores[i, j]) for a in mass.READERS},
            shifts={a: float(scores[a][i, j] - scores[a + ".fixed"][i, j]) for a in mass.READERS},
        )

    changed = rows["hazard"]["correct_group"] != rows["independent"]["correct_group"]
    large = np.abs(losses["independent"][1] - losses["hazard"][1]) >= 5
    out = []
    for i in np.flatnonzero(changed | large):
        target = int(slot[i])
        require(target < menu.sid.shape[1], "unoffered disagreement")
        g = menu.groups[i]
        other = (g != g[target]) & (g >= 0)
        require(other.any(), "no cross-formula competitor")

        answer = candidate(i, target)
        rivals = {}
        for a in ("independent", "hazard"):
            j = np.argmax(np.where(other, scores[a][i], -np.inf))
            rival = candidate(i, j)
            rivals[a] = dict(
                competitor=rival,
                mass_delta=float(rival["mass"] - answer["mass"]),
                margin=float(scores[a][i, j] - scores[a][i, target]),
                true_rank=int(rows[a]["rank"][i]),
                correct_group=bool(rows[a]["correct_group"][i]),
                formula_nll=float(losses[a][1][i]),
                structure_nll=float(losses[a][0][i]),
                fixed_rank=int(rows[a + ".fixed"]["rank"][i]),
                agreement_rank=int(rows[a + ".agreement"]["rank"][i]),
            )
        out.append(
            dict(
                index=int(i),
                scans=int(search_bank.observed[i]),
                ions=int(search_bank.ions.valid[i].sum()),
                answer=answer,
                **rivals,
            )
        )
    return out


def assess(role):
    require(role in CONTROL, "development only")
    contents, doc = mass.load(PIN)
    menu, scores = contents[role]
    del contents
    control = event.ROOT / "path_reader_issue" / f"{role}_grade.json"
    require(data.digest(control) == CONTROL[role], "changed original scores")
    ref = json.loads(control.read_bytes())
    anchored.verify(role, ref)
    bank, layout, z, base = rank.open_all(role, *judge.closure()[role])
    del z
    require(
        ref["pin"] == mass.PATHS and ref["owners"] == doc["reports"][role]["owners"] == data.sha(bank.ids),
        "different search population",
    )
    labels = judge.labels(bank, layout, base)
    raw = bank.search
    del bank, layout, base
    require(
        ref["truth"] == data.sha(labels.truth_key) and ref["family"] == data.sha(labels.family),
        "changed assessment axes",
    )
    slot = grader.target_slots(menu, labels)
    rows = common.outcomes(scores, menu, slot)
    losses = costs(menu, scores, slot, rows)
    rr = {k: v["rr"] for k, v in rows.items()}
    points, ci = common.intervals(role, labels.family, labels.cells, rr, mass.contrasts())
    require(
        all(abs(points[k] - ref["prices"]["products." + k]) < 1e-12 for k in mass.READERS), "control mismatch"
    )
    details = {k: summary(v, rows, losses) for k, v in labels.cells.items() if v.any()}
    return dict(
        role=role,
        pin=PIN,
        control=CONTROL[role],
        owners=ref["owners"],
        family=ref["family"],
        truth=ref["truth"],
        prices=points,
        contrasts=ci,
        details=details,
        scales=scales(menu, scores, slot, rows),
        cases=cases(role, raw, menu, scores, slot, rows, losses),
        draws=8192,
        grader=data.digest(__file__),
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(CONTROL))
    role = parser.parse_args().role
    with usage.Scope() as scope:
        report = assess(role)
    report.update(usage=usage.process(), scope=scope.report())
    path = mass.ROOT / f"{role}_grade.json"
    raw = json.dumps(report, indent=2, allow_nan=False)
    with path.open("x") as f:
        f.write(raw)
    print(role, data.digest(path), report["usage"], report["scope"])
    print(report["prices"], report["contrasts"][" - ".join(mass.PRIMARY)])
