"""Read only the two exposed development populations, independently of any grader."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np

from scripts.discovery import (
    observed_bundle,
    observed_early_release,
    observed_transfer,
    path_contamination,
    path_gradient,
    rel_issue,
    transfer_prior_lookup,
)
from scripts.discovery import (
    observed_physical_resolve as resolve,
)
from scripts.discovery import (
    observed_search_rank as gate,
)
from scripts.discovery import (
    observed_search_release as search,
)
from scripts.discovery import (
    observed_two_channel_issue as two,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

ROLES = {"history": 845, "prospective": 1438}
POLICIES = ("full", "products")
OFFSETS = ("joint", "transfer", "chemical", "physical")


def menu(role):
    """Unlike the general loader, do not open unrelated role payloads."""
    require(role in ROLES and gate.ROOT.resolve() == gate.ROOT.absolute(), "invalid development role")
    signed = resolve.products.PRODUCTS
    doc = json.loads(rel_issue._read(gate.ROOT / "receipt.json", signed, 1 << 20))
    require(doc["binding"] == gate.binding(), "changed raw order closure")
    info = doc["roles"][role]
    require(info["n"] == ROLES[role], "wrong owner count")
    raw = rel_issue._read(gate.ROOT / (role + ".npz"), info["checksum"], info["bytes"])
    shape = (len(gate.ARMS), info["n"], gate.rank.DEPTH)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        arrays = {}
        for key, dtype in gate.early.FIELDS.items():
            x = f[key]
            require(x.dtype == dtype and x.shape == shape, "wrong candidate order axes")
            x.flags.writeable = False
            arrays[key] = x
    result = {}
    for policy in POLICIES:
        j = gate.ARMS.index(policy)
        m = SimpleNamespace(**{k: x[j] for k, x in arrays.items()})
        m.valid = m.sid >= 0
        require(
            np.array_equal(m.valid, m.groups >= 0)
            and np.array_equal(m.scores, m.gate)
            and not np.isin(m.sid, search.obs.exclusions(role)).any(),
            "unapproved gate support",
        )
        result[policy] = m
    return result, info["owners"]


def virtual(role, orders, owner):
    """Restore the three disjoint physical projections onto these authorized orders only."""
    require(role in ROLES and tuple(orders) == POLICIES, "wrong population")
    previous = resolve.initial.load(role)
    old = previous.source
    require(data.sha(old.owners) == owner, "wrong physical owner axis")
    early = resolve.ext.load(resolve.products.EXTENDED)[0][role]
    novel = resolve.products.load(resolve.PIN)[0][role]
    layers = (previous, early[1], novel[1])
    mapping = resolve.addresses(layers, (early[0], novel[0]))
    sid = np.unique(np.r_[-1, orders["full"].sid.ravel(), orders["products"].sid.ravel()]).astype(np.int32)
    inventory = resolve.ext.inventory(sid, [v.source for v in layers])
    output = {}
    for policy, m in orders.items():
        raw = resolve.bridge.Inputs(
            **vars(inventory),
            index=np.searchsorted(sid, m.sid).astype(np.int32),
            values=old.values,
            hit_off=None,
            hits=None,
            role=role,
            owners=old.owners,
            policy=policy,
            sha256=resolve.PIN,
            menu=two.MENUS[policy],
            scores=m.scores,
            native=m.native,
            groups=m.groups,
        )
        output[policy] = resolve.resolve(m, raw, mapping[policy], layers)
    return output


def precursor(menu, routes, correction=None):
    """One physical branch log probability per retained drawing, no learned structural correction."""
    g = path_gradient.geometry(menu.groups)
    pos = path_contamination.coordinates(g, routes)
    logp = np.log(routes.probability[pos]) - np.log(routes.visible[pos])
    if correction is not None:
        require(
            correction.shape == routes.group.shape and np.isfinite(correction).all(), "wrong product axis"
        )
        logp = logp + correction[pos]
    prices = np.zeros_like(menu.scores)
    prices[g.pos] = logp[g.grp]
    return prices


def offsets(models, role, orders, raw):
    """Reprice the joint-selected orders with the frozen transfer residual.

    The joint price is rederived for a parity check but the original published
    score remains the anchor. A transfer result is conditional on this gate.
    """
    require(role in ROLES and tuple(orders) == POLICIES, "unauthorized scoring axis")
    panel = search.obs.load(role, search.chemistry.PINS[role])
    require(
        np.array_equal(panel.ids, raw.owners) and np.array_equal(panel.ions.values, raw.values),
        "different role or measured evidence",
    )
    product = search.adjustments(role, panel.routes)["products"]
    chemical = {}
    inputs = {}
    for policy, m in orders.items():
        chemical[policy] = precursor(m, panel.routes, product if policy == "products" else None)
        inputs[policy] = SimpleNamespace(
            sid=m.sid, groups=m.groups, native=m.native, scores=m.native.astype(float) + chemical[policy]
        )
    sweep = gate.sweep
    permission = json.loads(
        rel_issue._read(sweep.ROOT / "receipt.json", observed_early_release.SWEEP, 1 << 20)
    )
    require(
        permission["binding"] == sweep.binding() and permission["history"]["intersection"] == 0,
        "historical restricted public sources not screened",
    )

    def project(ids):
        require(np.array_equal(ids, raw.sid[1:]) and raw.sid[0] == -1, "different public projection")
        public = observed_bundle.read_public(sweep.ASSETS / "identity", ids, sweep.PINS["identity"])
        return raw.sites[1:], transfer_prior_lookup.decode(public)

    predicted = observed_transfer.score(models, raw.values, inputs, project, arms=("transfer", "joint"))
    result = {}
    parity = {}
    for policy, m in orders.items():
        transfer, joint = predicted[policy].cross
        parity[policy] = float(np.abs(joint - m.scores).max())
        require(
            np.allclose(joint, m.scores, atol=2e-5, rtol=1e-6),
            f"joint replay failed {role} {policy} {parity[policy]:.3g}",
        )
        result[policy] = dict(
            joint=m.scores, transfer=transfer, chemical=chemical[policy], physical=np.zeros_like(m.scores)
        )
    return result, parity
