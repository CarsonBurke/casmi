"""Raw comparisons sharing the exact 40469 scalar reader and restored menu policy."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from scripts.discovery import observed_innovation_grade as previous
from scripts.discovery import observed_innovation_prices as base
from scripts.discovery import observed_matched_grade as matched
from scripts.discovery import observed_odds_grade as summary
from scripts.discovery import observed_support_innovation as support
from scripts.discovery import observed_support_innovation_grade as references
from scripts.discovery.refit_model_data import digest, require, sha


@dataclass(frozen=True)
class Study:
    name: str
    trained: tuple[str, ...]
    # Each raw response belongs to one fit. Erasures must retain that fit's calibration.
    readers: tuple[tuple[str, str], ...]
    pairs: tuple[tuple[str, str], ...]
    driver: str

    def __post_init__(self):
        roles = set(self.trained) | {"scalar"}
        require(
            "scalar" not in self.trained
            and len(roles) == len(self.trained) + 1
            and len(set(self.arms)) == len(self.readers)
            and all((k, k) in self.readers for k in roles)
            and all(k in roles for _, k in self.readers),
            "invalid source models",
        )
        choices = self.choices
        require(
            self.pairs
            and self.pairs[0][0] in self.trained
            and self.pairs[0][1] == "scalar"
            and len(set(map(frozenset, self.pairs))) == len(self.pairs)
            and all(a != b for a, b in self.pairs)
            and {x for pair in self.pairs for x in pair} == set(choices),
            "missing or repeated contrast",
        )

    @property
    def root(self):
        return base.event.ROOT / self.name

    @property
    def arms(self):
        return tuple(x for x, _ in self.readers)

    @property
    def choices(self):
        result = {arm: (arm, model) for arm, model in self.readers}
        for a in self.trained:
            result[a + "_scalar"] = (a, "scalar")
            result["scalar_" + a] = ("scalar", a)
        require(len(result) == len(self.readers) + 2 * len(self.trained), "overwritten intervention")
        return result

    @property
    def comparisons(self):
        return tuple((p + "." + a, p + "." + b) for p in base.direct.POLICIES for a, b in self.pairs) + tuple(
            ("products." + a, "full." + a) for a in self.pairs[0]
        )

    def calibration(self, current, prior):
        require(tuple(current["reports"]) == self.trained, "different trained models")
        coeff = {k: tuple(map(float, v["calibration"])) for k, v in current["reports"].items()}
        coeff["scalar"] = tuple(prior["coefficients"]["scalar"])
        require(
            all(len(v) == 3 and 0 <= v[0] <= 1 and 0 <= v[1] <= 1 and v[2] == 0 for v in coeff.values()),
            "invalid scalar correction",
        )
        return coeff

    def decisions(self, m, effects, coeff):
        require(
            tuple(effects) == self.arms
            and all(
                x.shape == m.scores.shape
                and x.dtype == np.float32
                and np.isfinite(x).all()
                and not x[~m.valid].any()
                for x in effects.values()
            ),
            "invalid physical increment",
        )
        scores = {}
        audits = {}
        for name, (reader, trained) in self.choices.items():
            d = effects[reader].astype(np.float64)
            z = base.correction.price(m.groups, m.weighted, m.scores, d, coeff[trained])
            scores[name] = z
            audits[name] = dict(reader=reader, calibration=trained, **base.audit(m, d, z, coeff[trained]))
        return scores, audits

    def _responses(self, fit, pin):
        path = base.ROOT / "prices.json"
        require(path.absolute() == path.resolve() and digest(path) == support.PIN, "different parent")
        old = json.loads(path.read_bytes())["proof"]
        trial = base.event.trial(self.name)
        require(
            base.event.arms(trial) == self.arms
            and tuple(trial.PRIMARY) == self.pairs[0]
            and tuple(base.ORDER) == base.event.ROLES,
            "unexpected comparison",
        )
        raw, doc = base.direct.load(trial, fit, pin)
        ancestor = base.event.trial(base.TRIAL)
        controls, ref = base.direct.load(ancestor, old["fit"], old["raw"])
        base.align.references(
            raw,
            self.arms.index("scalar"),
            controls,
            base.event.arms(ancestor).index("scalar"),
            ref["reports"],
            doc["reports"],
        )
        params = self.calibration(base.event_fit.verify(trial.TRAIN, fit), old)
        return raw, doc, old, params

    def prepare(self, fit, pin):
        raw, doc, old, params = self._responses(fit, pin)
        issued = {}
        reports = {}
        for role, detail in doc["reports"].items():
            menus, beta = base.menus(role, detail)
            reference = old["reports"][role]
            owner = detail["owners"]
            require(owner == reference["owners"] and beta == reference["beta"], "changed prior")
            signature = support.support(role, menus["products"], owner)
            policy, effects, values = {}, {}, {}
            for name, m in menus.items():
                effects[name] = dict(zip(self.arms, raw[role][name], strict=True))
                values[name], audits = self.decisions(m, effects[name], params)
                control = reference["policies"][name]
                columns = dict(native=sha(m.weighted), rows=sha(m.sid), groups=sha(m.groups))
                hashes = {k: sha(v) for k, v in values[name].items()}
                require(
                    all(v == control[k] for k, v in columns.items())
                    and hashes["scalar"] == control["scores"]["scalar"],
                    "scalar replay failed",
                )
                policy[name] = dict(
                    **columns,
                    scores=hashes,
                    diagnostics=audits,
                    physical={k: sha(v) for k, v in effects[name].items()},
                )
            issued[role] = (menus, values, owner, signature, effects)
            reports[role] = dict(owners=owner, beta=beta, signature=sha(signature), policies=policy)
        proof = dict(
            schema="casmi.observed.scalar.v1",
            issuer=digest(__file__),
            trial=self.name,
            driver=digest(self.driver),
            raw=pin,
            fit=fit,
            control=support.PIN,
            coefficients={k: list(v) for k, v in params.items()},
            readers=[list(v) for v in self.readers],
            prior=base.ORDER,
            anchor=list(self.pairs[0]),
            pairs=[list(p) for p in self.comparisons],
            reports=reports,
            helpers={
                m.__name__: digest(m.__file__)
                for m in (
                    base,
                    support,
                    support.occupancy,
                    base.correction,
                    base.direct,
                    base.event,
                    base.event_fit,
                    base.native,
                    base.align,
                    base.order,
                )
            },
            allow_promotion=False,
        )
        return issued, proof

    def load(self, pin):
        path = self.root / "prices.json"
        require(path.absolute() == path.resolve() and digest(path) == pin, "changed price release")
        frozen = json.loads(path.read_bytes())["proof"]
        issued, proof = self.prepare(frozen["fit"], frozen["raw"])
        require(frozen == proof, "post-issue drift")
        return issued, proof


def verify(role, owner, points, details):
    path = base.ROOT / (role + "_grade.json")
    require(path.resolve() == path.absolute() and digest(path) == references.CONTROL[role], "changed control")
    old = json.loads(path.read_bytes())
    require(old["grade_pin"] == support.PIN and old["owner"] == owner, "different exposure")
    for p, policy in details["all"].items():
        before = old["details"]["all"][p]["scores"]["scalar"]
        after = policy["scores"]["scalar"]
        require(
            abs(points[p + ".scalar"] - old["prices"][p + ".scalar"]) < 1e-12
            and all(
                abs(before[k] - after[k]) < 1e-10
                for k in ("rr", "first", "paid", "within_rr", "structure", "formula")
            ),
            "changed published score",
        )


def grade(study, role, pin, *, extra, dependencies):
    """Check all decisions and comparator grades before running the products supplement."""
    require(role in references.CONTROL, "unavailable population")
    closed, proof = study.load(pin)
    menus, values, owners, signature, effects = closed.pop(role)
    del closed
    classes, y, heavy, _ = previous.orders(role, (menus, values, owners))
    require(np.array_equal(signature, classes), "changed measured support")
    slots, rows, losses = {}, {}, {}
    for p, m in menus.items():
        slots[p] = matched.ladder.target_slots(m, y)
        rows[p] = matched.common.outcomes(values[p], m, slots[p])
        losses[p] = matched.audit.costs(m, values[p], slots[p], rows[p])
    rr = {f"{p}.{k}": v["rr"] for p, policy in rows.items() for k, v in policy.items()}
    points, ci = matched.common.intervals(role, y.family, y.cells, rr, study.comparisons)
    cells = dict(y.cells, heavy_pmz=heavy, other=~y.cells["tims"])
    details = {
        k: {p: summary.summary(rows[p], losses[p], mask) for p in menus}
        for k, mask in cells.items()
        if mask.any()
    }
    verify(role, owners, points, details)
    intervals = {
        p: matched.objective.intervals(y.family, rows[p]["scalar"]["match"], losses[p], study.pairs)
        for p in menus
    }
    m = menus["products"]
    t = slots["products"]
    z = values["products"]
    rivals = matched.competition(m, z, t, y.family, study.pairs)
    for level in rivals.values():
        for contrast in level["contrasts"].values():
            contrast["above_frozen_prior"] = contrast.pop("physical")
    supplement = extra(role, owners, m, classes, y.family, t, rows["products"], z, effects["products"])
    return dict(
        role=role,
        owners=owners,
        family=sha(y.family),
        grade_pin=pin,
        raw=proof["raw"],
        fit=proof["fit"],
        previous=references.CONTROL[role],
        primary=list(study.pairs[0]),
        draws=8192,
        calibration=proof["coefficients"],
        prices=points,
        contrasts=ci,
        conditional_intervals=intervals,
        details=details,
        rivals=rivals,
        extra=supplement,
        program=digest(__file__),
        sources={
            s.__name__: digest(s.__file__)
            for s in (
                previous,
                references,
                summary,
                matched,
                matched.common,
                matched.audit,
                matched.objective,
                matched.ladder,
                matched.judge,
                matched.rivals,
                matched.round_grade,
                *dependencies,
            )
        },
        allow_promotion=False,
    )
