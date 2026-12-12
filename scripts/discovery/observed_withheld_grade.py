"""Judge raw endpoint-sharing updates and their matched posterior objectives."""

import argparse
import json

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_yield_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PARENT_FIT = "6a22030c494c2027fe3c4ae48086ce4af538481d1114a3a276a8bd6d694464a9"
PARENT = "baa9f8ae66e477b8b7df55b825ebd3bef53c8519a59a7f7022a3d9e3bf8634e7"
CONTROL = {
    "history": "d1022b474802251320fecbf39b406d8ca96ddaf99cab0d454f028b80cc280937",
    "prospective": "75597d325fe9e902e474c7fd8b7a57f8f2fb640028d0916b34a5b0a4232bedc3",
}


def replay(run, fit, pin):
    old_run = event.trial("yield_reader_issue")
    old, parent = direct.load(old_run, PARENT_FIT, PARENT)
    effects, current = direct.load(run, fit, pin)
    prior.references(
        effects,
        event.arms(run).index("repeat"),
        old,
        event.arms(old_run).index("repeat"),
        parent["reports"],
        current["reports"],
    )
    del old, effects
    prices, menus, doc = direct.prices(run, fit, pin)
    require(doc == current, "changed issue between reads")
    return prices, menus, doc


def comparisons(keys):
    pairs = grade.comparisons("topology", keys, direct.POLICIES)
    extras = [("global_pool", "repeat"), ("smooth", "sharp"), ("smooth", "repeat"), ("sharp", "repeat")]
    pairs += tuple((f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in extras)
    require(
        len(pairs) == len(set(pairs)) == 42 and all(a in keys and b in keys for a, b in extras),
        "different contrast family",
    )
    return pairs


def describe(mask, rows, losses, ref):
    result = common.summarize(rows, mask)
    base = rows[ref]
    hit = mask & base["match"]
    for k, row in rows.items():
        s, f = losses[k]
        gain = hit & (row["rank"] == 1) & (base["rank"] != 1)
        drop = hit & (row["rank"] != 1) & (base["rank"] == 1)
        score = result["scores"][k]
        score["formula_nll"] = float(f[hit].mean()) if hit.any() else None
        score["structure_nll"] = float(s[hit].mean()) if hit.any() else None
        score[f"vs_{ref}"] = dict(
            first_rescues=int(gain.sum()),
            first_losses=int(drop.sum()),
            cross_rescues=int((gain & ~base["correct_group"]).sum()),
            cross_losses=int((drop & ~row["correct_group"]).sum()),
            formula_worse_5=int((hit & (f - losses[ref][1] > 5)).sum()),
            formula_better_5=int((hit & (losses[ref][1] - f > 5)).sum()),
            within_worse_5=int((hit & (s - losses[ref][0] > 5)).sum()),
            within_better_5=int((hit & (losses[ref][0] - s > 5)).sum()),
            changed=int((mask & (row["top"] != base["top"])).sum()),
        )
    return result


def assess(run, fit, pin, role):
    require(role in event.ROLES and run.PRIMARY == ("topology", "repeat"), "wrong development grade")
    values, menus, doc = replay(run, fit, pin)
    p = event.ROOT / "yield_reader_issue" / f"{role}_grade.json"
    require(data.digest(p) == CONTROL[role], "invalid repeat control")
    old = json.loads(p.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(owner == old["owners"] == doc["reports"][role]["owners"], "different physical roster")
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        old["pin"] == PARENT
        and old["family"] == data.sha(labels.family)
        and old["truth"] == data.sha(labels.truth_key),
        "changed answer or family",
    )
    rows, losses = {}, {}
    for policy in direct.POLICIES:
        menu = menus[role][policy]
        slot = ladder.target_slots(menu, labels)
        scores = values[role][policy]
        rows[policy] = common.outcomes(scores, menu, slot)
        losses[policy] = audit.costs(menu, scores, slot, rows[policy])
    rr = {f"{k}.{a}": v["rr"] for k, base in rows.items() for a, v in base.items()}
    keys = tuple(rows["products"])
    require(all(tuple(x) == keys for x in rows.values()), "different alternatives")
    prices, ci = common.intervals(role, labels.family, labels.cells, rr, comparisons(keys))
    grade.reference(role, labels, prices, owner)
    require(
        all(abs(prices[k + ".repeat"] - old["prices"][k + ".repeat"]) < 1e-12 for k in direct.POLICIES),
        "repeat credit changed",
    )
    a, b = (rows[p]["repeat"]["match"] for p in ("products", "full"))
    cells = dict(labels.cells, product_only=a & ~b, early_only=b & ~a, both=a & b)
    report = dict(
        owners=owner,
        truth=old["truth"],
        family=old["family"],
        role=role,
        prices=prices,
        contrasts=ci,
        reference=CONTROL[role],
        primary=list(run.PRIMARY),
        draws=8192,
        details={
            k: {p: describe(mask, rows[p], losses[p], "repeat") for p in direct.POLICIES}
            for k, mask in cells.items()
            if mask.any()
        },
        sources={m.__name__: data.digest(m.__file__) for m in (audit, common, grade, anchored, prior)},
        grader=data.digest(__file__),
        allow_promotion=False,
    )
    anchored.verify(role, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("pin")
    parser.add_argument("role", choices=event.ROLES)
    args = parser.parse_args()
    run = event.trial("withheld_ion_issue")
    with usage.Scope() as scope:
        report = assess(run, args.fit, args.pin, args.role)
    grade.report(run, args.fit, args.pin, args.role, report, scope)
    for k in direct.POLICIES:
        print(k, report["contrasts"][f"{k}.topology - {k}.repeat"])
