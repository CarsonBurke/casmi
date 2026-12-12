"""Price conditional retrieval evidence only on complete restored raw supports."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.inverse import conditional_innovation_price as correction
from scripts.discovery import event_fit
from scripts.discovery import observed_cooperative_cleavage_grade as earlier
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_search_rank as order
from scripts.discovery import observed_yield_grade as align
from scripts.discovery import prospective_native_issue as native
from scripts.discovery.refit_model_data import digest, require, sha

TRIAL = "conditional_innovation_issue"
ROOT = event.ROOT / TRIAL
ORDER = {
    "history": "12320a191283e3c33a773c1741adc8d679d2538a576b4a63ca9dbf3b6a9c5c1b",
    "prospective": "b141c7aea361fd02ab96088ba33a4e0b4d765fef7e41e6875b942a4f9ca67c99",
}
ARMS = ("angular", "half", "scalar", "conditional", "like")
PRIMARY = ("conditional", "angular")
PAIRS = (
    PRIMARY,
    ("conditional", "scalar"),
    ("conditional", "half"),
    ("conditional", "angular_half"),
    ("half", "angular"),
    ("scalar", "angular"),
    ("angular", "like"),
    ("conditional", "like"),
    ("conditional", "conditional_scalar"),
    ("conditional", "conditional_off"),
    ("conditional", "conditional_half"),
    ("scalar", "scalar_off"),
    ("half", "half_off"),
    ("half", "angular_half"),
    ("angular_half", "angular"),
    ("angular_within", "angular"),
    ("angular_half", "angular_within"),
    ("like_half", "like"),
    ("like_within", "like"),
    ("angular_zero", "angular"),
    ("angular_extra", "angular"),
)
COMPARISONS = tuple((p + "." + a, p + "." + b) for p in direct.POLICIES for a, b in PAIRS) + tuple(
    ("products." + a, "full." + a) for a in PRIMARY
)
ZERO = (0.0, 0.0, 0.0)
HALF = (0.5, 0.5, 0.0)
WITHIN = (0.5, 0.0, 0.0)


def constants(doc):
    records = doc["reports"]
    require(tuple(records) == ARMS[:-1], "different fitted intervention")
    coeff = {k: tuple(map(float, d["calibration"])) for k, d in records.items()}
    require(
        all(len(v) == 3 and 0 <= v[0] <= 1 and 0 <= v[1] <= 1 and 0 <= v[2] <= 21 for v in coeff.values())
        and coeff["angular"] == ZERO
        and coeff["half"] == HALF
        and coeff["scalar"][2] == 0
        and coeff["conditional"][2] > 0,
        "invalid fitted correction",
    )
    coeff["like"] = ZERO
    return coeff


def menus(role, raw):
    """Read only one exposed policy archive and verify the prior decomposition."""
    require(role in ORDER, "no other population")
    prior = native.ROOT / (role + "_issue.json")
    require(
        prior.absolute() == prior.resolve() and digest(prior) == ORDER[role], "different native components"
    )
    proof = json.loads(prior.read_bytes())["proof"]
    receipt = order.ROOT / "receipt.json"
    require(
        receipt.absolute() == receipt.resolve()
        and digest(receipt) == event.products.PRODUCTS == proof["products"],
        "different physical menu",
    )
    doc = json.loads(receipt.read_bytes())
    desc = doc["roles"][role]
    path = order.ROOT / (role + ".npz")
    require(
        doc["binding"] == order.binding()
        and desc["owners"] == raw["owners"] == proof["owners"]
        and not path.is_symlink()
        and digest(path) == desc["checksum"],
        "misaligned prior",
    )
    beta = float(native.cap.weights.load_weights()[0])
    require(beta == proof["details"]["agreement"]["coeff"], "different native transfer coefficient")
    bank = {}
    with np.load(path, allow_pickle=False) as f:
        columns = {}
        for name, dtype in order.early.FIELDS.items():
            col = f[name]
            require(
                col.dtype == dtype and col.shape == (len(order.ARMS), desc["n"], 128), "invalid physical tape"
            )
            columns[name] = col
        for p in direct.POLICIES:
            m = SimpleNamespace(**{k: col[order.ARMS.index(p)].copy() for k, col in columns.items()})
            m.valid = m.sid >= 0
            m.weighted = m.native.astype(np.float64) * beta
            require(
                sha(m.sid) == raw["rows"][p]
                and np.array_equal(m.valid, m.groups >= 0)
                and np.array_equal(m.valid, m.positions >= 0)
                and not m.native[~m.valid].any()
                and not m.scores[~m.valid].any()
                and np.array_equal(m.scores, m.gate),
                "wrong raw offers",
            )
            if p == "products":
                require(
                    sha(m.groups) == proof["groups"]
                    and sha(m.positions) == proof["positions"]
                    and sha(m.weighted) == proof["components"]["native"],
                    "native term drift",
                )
            bank[p] = m
    return bank, beta


def audit(m, physical, output, calibration):
    """Independently verify both pieces of the total energy contract."""
    a, b, width = calibration
    require(
        physical.shape == output.shape == m.scores.shape
        and physical.dtype == output.dtype == np.float64
        and np.isfinite(output).all()
        and not output[~m.valid].any(),
        "bad corrected scores",
    )
    plain = m.scores + physical
    desired = plain - b * m.weighted
    before = native.FixedGroups(m.groups, desired)
    after = native.FixedGroups(m.groups, output)
    require(np.allclose(before.mass, after.mass, atol=1e-10, rtol=0), "moved formula mass")
    r, c = before.r, before.c
    unary = before.single
    require(np.array_equal(output[r[unary], c[unary]], desired[r[unary], c[unary]]), "singleton drift")
    if not width:
        direct_value = before.change(m.weighted, 1.0 - a + b)
        require(np.allclose(direct_value, output, rtol=0, atol=1e-10), "scalar differs from native control")
        if a == b:
            require(np.array_equal(output, desired), "unexpected rounding on common scale")
    else:
        # Equal physical prices imply identical kernels and therefore identical
        # updates. Sorting within each owner and group catches non-adjacent ties.
        i, j = np.nonzero(m.valid)
        seq = np.lexsort((physical[i, j], m.groups[i, j], i))
        i, j = i[seq], j[seq]
        equal = (np.diff(i) == 0) & (np.diff(m.groups[i, j]) == 0) & (np.diff(physical[i, j]) == 0)
        require(
            np.max(abs(np.diff((output - plain)[i, j])[equal]), initial=0.0) < 1e-10, "physically tied drift"
        )
    return dict(
        singletons=len(unary),
        groups=len(before.starts),
        formula_error=float(np.max(abs(before.mass - after.mass), initial=0.0)),
    )


def decide(m, inc, coeff):
    require(
        tuple(inc) == tuple(coeff) == ARMS
        and all(
            x.dtype == np.float32
            and x.shape == m.scores.shape
            and np.isfinite(x).all()
            and not x[~m.valid].any()
            for x in inc.values()
        ),
        "missing physical corrections",
    )
    extra = {
        "conditional_scalar": ("conditional", (*coeff["conditional"][:2], 0.0)),
        "conditional_off": ("conditional", ZERO),
        "conditional_half": ("conditional", HALF),
        "scalar_off": ("scalar", ZERO),
        "half_off": ("half", ZERO),
        "angular_half": ("angular", HALF),
        "angular_within": ("angular", WITHIN),
        "like_half": ("like", HALF),
        "like_within": ("like", WITHIN),
    }
    choices = {k: (k, v) for k, v in coeff.items()} | extra
    outputs = {}
    diagnostics = {}
    for key, (name, calibration) in choices.items():
        y = inc[name].astype(np.float64)
        output = correction.price(m.groups, m.weighted, m.scores, y, calibration)
        diagnostics[key] = audit(m, y, output, calibration)
        outputs[key] = output
    fixed = native.FixedGroups(m.groups, outputs["angular"])
    outputs["angular_zero"] = fixed.change(m.weighted, 0.0)
    outputs["angular_extra"] = fixed.change(m.weighted, 1.5)
    require(set(outputs) == {k for pair in PAIRS for k in pair}, "incomplete intervention family")
    return outputs, diagnostics


def release(fit, pin):
    trial = event.trial(TRIAL)
    require(
        event.arms(trial) == ARMS and tuple(trial.PRIMARY) == PRIMARY and tuple(ORDER) == event.ROLES,
        "unexpected raw intervention",
    )
    raw, doc = direct.load(trial, fit, pin)
    ancestor = event.trial(earlier.TRIAL)
    controls, ref = direct.load(ancestor, earlier.FIT, earlier.PIN)
    align.references(
        raw, ARMS.index("like"), controls, event.arms(ancestor).index("like"), ref["reports"], doc["reports"]
    )
    del controls
    coeff = constants(event_fit.verify(trial.TRAIN, fit))
    issues = {}
    report = {}
    for role in ORDER:
        detail = doc["reports"][role]
        offers, beta = menus(role, detail)
        prices = {}
        policy = {}
        for p, m in offers.items():
            terms = dict(zip(ARMS, raw[role][p], strict=True))
            prices[p], proof = decide(m, terms, coeff)
            policy[p] = dict(
                control=sha(terms["like"]),
                native=sha(m.weighted),
                rows=sha(m.sid),
                groups=sha(m.groups),
                scores={k: sha(v) for k, v in prices[p].items()},
                diagnostics=proof,
            )
        issues[role] = (offers, prices, detail["owners"])
        report[role] = dict(owners=detail["owners"], beta=beta, policies=policy)
    proof = dict(
        schema="casmi.observed.innovation1",
        issuer=digest(__file__),
        raw=pin,
        fit=fit,
        control=earlier.PIN,
        coefficients={k: list(v) for k, v in coeff.items()},
        prior=ORDER,
        arms=list(ARMS),
        anchor=list(PRIMARY),
        pairs=[list(p) for p in COMPARISONS],
        reports=report,
        helpers={
            m.__name__: digest(m.__file__)
            for m in (
                correction,
                direct,
                event,
                event_fit,
                native,
                native.cap,
                native.transfer,
                align,
                order,
                earlier,
            )
        },
        allow_promotion=False,
    )
    return issues, proof


def load(pin):
    path = ROOT / "prices.json"
    require(path.absolute() == path.resolve() and digest(path) == pin, "changed calibrated issue")
    expected = json.loads(path.read_bytes())["proof"]
    issues, proof = release(expected["fit"], expected["raw"])
    require(proof == expected, "post-issue price or assignment drift")
    return issues, proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("raw")
    args = parser.parse_args()
    with usage.Scope() as scope:
        _, proof = release(args.fit, args.raw)
    doc = dict(proof=proof, scope=scope.report(), usage=usage.process())
    path = ROOT / "prices.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), proof["coefficients"], doc["scope"], doc["usage"])
