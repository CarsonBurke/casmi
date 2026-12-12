"""Optional post-admission composition priors on three production-only exposed menus.

Separate from the physics and gate releases. The density table is a frozen
competition aggregate for these diagnostics. Neither prior influences admission.
"""

from __future__ import annotations

import numpy as np

from casmi import usage
from scripts.discovery import deployment_regate_context as context
from scripts.discovery import observed_search_acquisition as source
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = context.ROOT / "density"
PRIOR = "29c5248bb2bdf5f1d227d3b4e138f7c627b7bc0cc497e0cba6c45525444eadb7"
NAMES = ("D", "compact")
ARMS = context.ALL
ROLES = context.ROLES
issue = context.support.issuer


def reference():
    doc = context.receipt(source.ROOT, PRIOR)
    require(doc["binding"] == source.proof() and tuple(doc["roles"]) == ROLES, "different signed offsets")
    return doc["roles"]


def binding():
    return dict(
        schema="casmi.deployment.regate.density.v1",
        deployment_only=True,
        allow_evaluation=False,
        allow_promotion=False,
        orders=context.support.ORDER,
        offsets=PRIOR,
        projection=source.proof(),
        policy="products",
        treatments=list(NAMES),
        issuer=digest(__file__),
        code={
            m.__name__: digest(m.__file__)
            for m in (context, issue, source, source.field, source.frozen.selection.schema.density)
        },
    )


def signature(orders, columns):
    report, result = {}, {}
    controls = reference()
    require(set(columns) == {role + "_" + name for role in ROLES for name in NAMES}, "extra treatment")
    for role in ROLES:
        matrices = {k: np.hsplit(columns[role + "_" + k], len(ARMS)) for k in NAMES}
        report[role] = {}
        result[role] = {}
        for i, arm in enumerate(ARMS):
            m = orders[role][arm][0]["products"]
            prices = {k: z[i] for k, z in matrices.items()}
            for z in prices.values():
                require(
                    z.dtype == np.float64
                    and z.shape == m.groups.shape
                    and np.isfinite(z).all()
                    and not z[~m.valid].any(),
                    "different physical menu",
                )
                z.flags.writeable = False
            report[role][arm] = dict(
                groups=sha(m.groups),
                sid=sha(m.sid),
                base=sha(m.scores),
                D=sha(prices["D"]),
                compact=sha(prices["compact"]),
                combined=sha(m.scores + prices["D"] + prices["compact"]),
            )
            result[role][arm] = prices
        r = report[role][ARMS[0]]
        ctrl = controls[role]
        require(
            all(r[k] == ctrl[k] for k in ("groups", "sid", "D"))
            and r["compact"] == ctrl["shifts"]["compact"],
            "prior structure shift not identical",
        )
    return result, report


def run(meter):
    proof = binding()
    require(not ROOT.exists(), "previously issued")
    orders, authority = issue.load(context.support.ORDER)
    w = source.fit.load(source.COMPACT)[0]
    table = source.frozen.selection.schema
    dense = table.load(source.frozen.selection.TABLE).dense()
    grid = source.obs.obs.catalogue()
    controls = reference()
    columns = {}
    for role in ROLES:
        raw = source.obs.obs.load(role, source.obs.chemistry.PINS[role])
        require(
            sha(raw.ids) == controls[role]["owners"] == authority["reports"][role]["owners"],
            "measurement axis drift",
        )
        g = np.hstack([orders[role][arm][0]["products"].groups for arm in ARMS])
        columns[role + "_D"] = table.density.project(dense, g)
        columns[role + "_compact"] = source.field.correction(raw.batch, raw.observed, grid, g, w)
    _, checks = signature(orders, columns)
    require(proof == binding(), "changed offset code")
    context.publish(ROOT, proof, columns, checks=checks, costs=meter.report())


def load(pin, orders):
    doc = context.receipt(ROOT, pin)
    require(binding() == doc["binding"], "different late prices")
    shifts, proof = signature(orders, context.packet(ROOT, doc))
    require(proof == doc["checks"], "different product orders")
    return shifts, doc


if __name__ == "__main__":
    with usage.Scope() as meter:
        run(meter)
    print(meter.report(), flush=True)
