"""Which Spec2FP components should the final choice use for each proposal source?"""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from scripts.discovery import arbitrate_sensitivity as contacts
from scripts.discovery import choice, choice_model, choice_observations, common_e
from scripts.discovery import inverse_cross as cross
from scripts.discovery import inverse_live_mean as reference
from scripts.discovery import system_grade as judge
from scripts.posterior import domains

CONTROL = "1c079a255ead24bf6ba92799bcb9cf5150e44adf45d2e5861469546bc34918b6"
PAIRS = (
    ("old_scalar", "direct"),
    ("bits_scalar", "old_scalar"),
    ("replace", "direct"),
    ("no_cosine", "direct"),
    ("sources", "direct"),
    ("sources", "old_scalar"),
)


def variants(menu, raw, tau, coefficient):
    """Decompose the *final* retrieval features without redoing upstream search."""
    require(
        raw.shape == (len(menu.owner), 7)
        and np.isfinite(raw).all()
        and np.isfinite([tau, coefficient]).all()
        and min(tau, coefficient) > 0,
        "invalid inverse components",
    )
    bit_energy = raw[:, 2].astype(float) * coefficient
    require(
        np.allclose(raw[:, 0], raw[:, 1].astype(float) * tau + bit_energy, rtol=0, atol=3e-5),
        "unmatched joint score",
    )
    ref = reference.substitute(menu, bit_energy).x
    x = ref["direct"]
    indicators = x[:, [2, 4]]
    require(
        np.isin(indicators, [0, 1]).all() and (indicators.sum(axis=1) <= 1).all(),
        "ambiguous provenance",
    )
    # Keep physical channels, source priors and auxiliary agreement. Replace
    # all three terms together, since two are interactions with provenance.
    replaced = x.copy()
    replaced[:, [6, 13, 14]] = ref["replacement"][:, -3:]
    channels = x[:, 7:9]
    role_terms = (indicators[:, :, None] * channels[:, None, :]).reshape(len(x), 4)
    arms = dict(
        direct=x,
        old_scalar=ref["old_scalar"],
        bits_scalar=ref["replacement"],
        replace=replaced,
        no_cosine=np.delete(replaced, 7, axis=1),
        sources=np.column_stack((np.delete(x, [6, 13, 14], axis=1), role_terms)),
    )
    return choice_model.Menu(
        menu.owner, menu.start, arms, dict.fromkeys(arms, menu.outside["direct"]), menu.fallback
    )


def project(data):
    ids, keys, direct = choice.numerical_menu()
    path = checked(
        data / "tmp/v32_full_slates_20261211/spec2fp_query_cache_1012q.npz", choice_observations.ENC
    )
    with np.load(path, allow_pickle=False) as enc:
        tau, coef = float(enc["tau_joint"][0]), float(enc["nb_coeff"][0])
    with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as obs:
        require(
            obs["slots"].item()
            == choice_observations.slot_hash(ids.gather(direct.owner), keys)
            == judge.SLOTS,
            "changed candidate order",
        )
        raw = obs["direct"]
    menu = variants(direct, raw, tau, coef)
    ranking = {
        k: judge.order(menu.start, keys, raw[:, j].astype(float)) for k, j in (("total", 0), ("bits", 2))
    }
    for ordered in ranking.values():
        judge.validate_rankings(ordered, judge.N)
    return ids, keys, menu, ranking


def run():
    data = reference.base.src.base.DATA
    ids, keys, menu, ranking = project(data)
    control = json.loads(checked(reference.ROOT / "mean.json", CONTROL).read_bytes())
    require(
        control["grade"] == common_e.sha(reference.__file__) and not control["allow_promotion"],
        "changed design or scope",
    )
    panel, masks = roster(data)
    frame, qids = domains._design(data, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    pop = panel.filter(pl.Series(exact))
    require(pop["uid"].equals(ids), "different query order")
    truth = pop["truth_key"].to_numpy()
    family = frame[qids]["family"].to_numpy()
    library = frame[qids]["library"].to_numpy()
    path = data / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    assignments = json.loads(checked(path, PINS["panel_meta"]).read_bytes())["uid_to_fold"]
    folds = np.asarray([assignments[i] for i in ids])
    fixed = {k: judge.paid(matrix, truth) for k, matrix in ranking.items()}
    keep = ~contacts.exclusion(ids, family)
    require(keep.sum() == 839 and len(ids) == 845, "different family exclusion")
    results = {}
    for name, active in (("refit", keep), ("full", np.ones(len(ids), bool))):
        cells = {k: masks[k][exact][active] for k in contacts.VIEWS}
        rates = {k: v[active] for k, v in fixed.items()}
        contrasts = [("bits", "total")]
        fits = {}
        for split, axis in (("ordinary", folds), ("library", library)):
            rr, fits[split] = choice_model.crossfit(
                menu, keys == truth[menu.owner], family, axis, active, arms=tuple(menu.x)
            )
            rates.update({f"{split}/{k}": v for k, v in rr.items()})
            contrasts.extend((f"{split}/{a}", f"{split}/{b}") for a, b in PAIRS)
        result = paired(family[active], cells, rates, contrasts, draws=judge.DRAWS)
        for cell, prev in control[name]["conditional"]["scores"].items():
            for k in ("ordinary/direct", "library/direct", "ordinary/old_scalar", "library/old_scalar"):
                require(abs(result["scores"][cell][k] - prev[k]) < 1e-11, "changed decision control")
        result["fits"] = fits
        results[name] = result
    return results


def main():
    with usage.Scope() as scope:
        results = run()
    payload = dict(
        results=results,
        code=common_e.sha(__file__),
        controls=CONTROL,
        slots=judge.SLOTS,
        components=choice_observations.ENC,
        observations=judge.OBSERVATIONS,
        draws=judge.DRAWS,
        scope=scope.report(),
        usage=usage.process(),
        allow_promotion=False,
    )
    path = cross.ROOT / "source.json"
    with path.open("x") as f:
        json.dump(payload, f, allow_nan=False, indent=2)
        f.write("\n")
    print(common_e.sha(path), payload["usage"], payload["scope"])
    print(results["refit"]["scores"]["exact"])


if __name__ == "__main__":
    main()
