"""Authenticate score axes before loading the independent Direct answers and exposure masks."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.v34.receipt import CLOSURE, FORWARD, PACKAGE, TRANSFER, authenticated
from scripts.v34 import slate_inputs, slate_physics, slate_physics_domains, slate_prior

ROOT = slate_inputs.ROOT
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
PRIOR = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
ANCESTRY = "c9e8e16464c1b034bda0245e38ad2f77bb7847e15a6a9bb0455f37dc7dc01c6b"
NEURAL_GRID = "016779078d797e14abd91d26dd9d70cf68aa8566daa7fcdb818a59ec3cf74e4a"
SCHEMA = "casmi.v34.slate-scores.v1"
# Only complete menus from independently published receipts are admissible.
FROZEN = {
    "model": (ROOT / "model", "0f796d600748992ae7da0bcb582f2b93f623cb30d84fa8c6cc9745b9890a1dbc"),
    "balance": (
        ROOT.parent / "v34_slate_balance_20261211",
        "9d3dd71c79a04e4fc99902a2da2bbcf34698f9912257807133971dab2e32b500",
    ),
    "choice": (
        ROOT.parent / "v34_choice_stability_20261211/model",
        "2867897c101f0a1d5f744e87f414e44fe08ca011311287ecf8201fa805bfc396",
    ),
    "combined": (ROOT / "combined", "597861abe5223f58967f58d470d3f3fafd8820d93ea56a26a74a44c1f70325ec"),
    "model_domains": (
        ROOT / "model_domains",
        "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35",
    ),
    "combined_domains": (
        ROOT / "combined_domains",
        "9234b78e1d42e4797651f7579633342967b5d93439095293229d878d18696f44",
    ),
    "nomination": (
        ROOT.parent / "v34_nomination_20261211/slate",
        "1b261d141bf535e7e7b47eda776f5c9d5d11649b4e54b14938873cbe598b0dc9",
    ),
    "nomination_domains": (
        ROOT.parent / "v34_nomination_20261211/slate_domains",
        "168011a3b47b89b7bd2c5c4e0a588a7124217ce8738b5e9669f815abfb682369",
    ),
    "v35_domains": (
        ROOT.parent / "v35_slate_20261211",
        "b4e813c1627ce01a9b71286c8d6d6de9ebab659226d4aeded6220c419683e9b1",
    ),
    "hard_domains": (
        ROOT.parent / "v35_hard_nominees_20261211/slate",
        "1c34d14b0854c3f37f302522905ba96bd6ad9a418fb4df578048b8af74b20d09",
    ),
    "unary": (
        ROOT.parent / "v34_slate_unary_20261211",
        "4abe4ceeb9df7ed6c759e7d6162e4afa3fcc87c43c36b0278a26f888a248f825",
    ),
    "unary_domains": (
        ROOT.parent / "v34_slate_unary_20261211/domains",
        "2a52e37c3c9d96388963217f26d4d6929f85696cfcb481e595d64762243909a5",
    ),
    "balance_domains": (
        ROOT.parent / "v34_slate_balance_20261211/domains",
        "3e9191a6f9a65d78b9a9db541c547208d0db2c5a56c40b4a5cb888ef331c2aac",
    ),
}
PHYSICAL = ("model", "balance", "choice")
MENU = (*PHYSICAL, "combined")
DOMAINS = (
    *MENU,
    "model_domains",
    "combined_domains",
    "nomination",
    "unary",
    "unary_domains",
    "balance_domains",
)
V35 = (*DOMAINS, "nomination_domains", "v35_domains")
MENUS = {
    "physical": PHYSICAL,
    "combined": MENU,
    "domains": DOMAINS,
    "v35": V35,
    "hard": (*V35, "hard_domains"),
}


def registered(menu):
    return [(name, FROZEN[name][0] / "receipt.json", FROZEN[name][1]) for name in MENUS[menu]]


def archive(path, digest):
    with np.load(io.BytesIO(authenticated(path, digest)), allow_pickle=False) as data:
        require(data.files and len(data.files) == len(set(data.files)), "duplicate or empty archive")
        return dict(data)


def projection(digest):
    require(digest == PROJECTION, "unregistered Direct projection")
    meta = json.loads(authenticated(ROOT / "receipt.json", digest))
    require(
        meta["schema"] == slate_inputs.SCHEMA
        and meta["transfer"] == TRANSFER
        and meta["allow_promotion"] is False,
        "wrong slate projection",
    )
    d = {name: np.load(checked(ROOT / name, sha), allow_pickle=False) for name, sha in meta["files"].items()}
    return meta, {k.removesuffix(".npy"): v for k, v in d.items()}


def ancestry(digest):
    require(digest == ANCESTRY, "unregistered ancestry")
    meta = json.loads(authenticated(ROOT / "ancestry.json", digest))
    require(
        meta["schema"] == "casmi.v34.slate-ancestry.v1"
        and meta["projection"] == PROJECTION
        and meta["forward"] == FORWARD
        and meta["closure"] == CLOSURE
        and meta["allow_promotion"] is False,
        "incompatible ancestry",
    )
    return archive(ROOT / "masks.npz", meta["masks"])


def read_scores(path, digest, slots, supported):
    """Each producer declares every score, in canonical Direct order, before judging."""
    meta = json.loads(authenticated(path, digest))
    require(
        meta["schema"] == SCHEMA
        and meta["direction"] == "higher"
        and meta["projection"] == PROJECTION
        and meta["slots"] == slots
        and meta["allow_promotion"] is False,
        "wrong sign, projection or slot order",
    )
    vectors = archive(path.parent / "scores.npz", meta["predictions"])
    require(
        list(vectors) == meta["arms"] and all(re.fullmatch("[a-z][a-z0-9_]*", k) for k in vectors),
        "undeclared arm or changed score order",
    )
    for name, x in vectors.items():
        require(
            x.dtype == np.float64
            and x.shape == supported.shape
            and np.isfinite(x[supported]).all()
            and np.isnan(x[~supported]).all(),
            f"invalid score support for {name}",
        )
    return meta, vectors


def verify_raw(d, values, raw):
    """Check sign, scale and assignment against the physical Forward channel."""
    ids = d["scan_ids"]
    require(values.shape == ids.shape and np.isfinite(values).all(), "invalid acquisition likelihoods")
    count = np.bincount(ids)
    center = np.bincount(ids, weights=values) / np.maximum(1, count)
    expected, _ = slate_inputs.aggregate(d, values - center[ids])
    np.testing.assert_allclose(raw, expected, atol=1e-11, rtol=0, equal_nan=True)


def _model(d, model, raw, *, corrected):
    require(
        model["arms"] == ["raw", "conditional", "shared"]
        and model["calibration"] == PACKAGE
        and model["forward"] == FORWARD,
        "changed registered model",
    )
    source = slate_physics_domains if corrected else slate_physics
    physics = json.loads(authenticated(source.ROOT / "receipt.json", model["physics"]))
    require(
        physics["schema"] == source.SCHEMA
        and physics["projection"] == PROJECTION
        and physics["forward"] == FORWARD
        and physics["training"] == slate_physics.TRAINING
        and physics["global_channels"][0] == "ll_fwd"
        and physics["allow_promotion"] is False,
        "wrong physical parent",
    )
    likelihood = np.load(
        checked(source.ROOT / "global.npy", physics["files"]["global.npy"]), allow_pickle=False
    )
    verify_raw(d, likelihood[:, 0], raw)
    if corrected:
        require(
            model["parent"] == FROZEN["model"][1]
            and physics["parent"] == source.PARENT
            and physics["mapper"] == source.MAPPER
            and np.bincount(physics["domain_id"]).tolist() == [1315, 330, 408],
            "wrong domain correction",
        )


def _all_scans(meta, physics):
    require(
        meta["model"] == FROZEN["model_domains"][1]
        and meta["physics"] == physics
        and meta["forward"] == FORWARD
        and (meta["scans"], meta["instances"], meta["peaks"]) == (2053, 84107, 3245385)
        and meta["scored"] == 34615
        and meta["empty"] == 0,
        "unregistered all-scan projection",
    )


def _neural(directory, meta, physics):
    """Check the registered uniform-grid fit and its all-acquisition V35 issue."""
    fit = json.loads(authenticated(directory / "receipt.json", meta["fit"]))
    require(
        fit["schema"] == "casmi.v35.fit.v1"
        and fit["role"] == meta["fit_role"] == "fit"
        and fit["allow_promotion"] is False
        and fit["arms"] == meta["arms"] == ["unary", "pooled", "full", "context"]
        and fit["weights"] == meta["weights"]
        and fit["uniform"] is True
        and fit["grid_sha"] == NEURAL_GRID
        and fit["epochs"] == 10
        and (fit["scans"], fit["slots"], fit["ions"]) == (27292, 139808, 6403104),
        "unregistered neural fit",
    )
    checked(directory / "weights.pt", meta["weights"])
    grid_path = directory.parent / "v35_provenance_20261211/fit/receipt.json"
    grid = json.loads(authenticated(grid_path, fit["grid_sha"]))
    require(
        grid["schema"] == "casmi.v35.uniform-grid.v1"
        and grid["role"] == "fit"
        and grid["allow_promotion"] is False
        and grid["graph_first"] is True
        and grid["training"] == slate_physics.TRAINING
        and grid["forward"] == FORWARD
        and grid["parent"] == "6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c",
        "changed neural fit grid",
    )
    _all_scans(meta, physics)


def _hard(path, meta, physics):
    """All five linear controls are embedded in a single immutable fit."""
    fit = json.loads(authenticated(path, meta["fit"]))
    require(
        fit["schema"] == "casmi.v35.hard-nominees.v1"
        and fit["fit_role"] == meta["fit_role"] == "fit"
        and fit["allow_promotion"] is False
        and fit["grid_sha"] == meta["grid_sha"] == NEURAL_GRID
        and fit["model"] == meta["model"]
        and fit["arms"] == ["uniform", "gap", "stable", "placebo", "censored"]
        and meta["arms"] == ["hard_" + k for k in fit["arms"]]
        and meta["weights"] == meta["fit"],
        "unregistered hard-choice fit",
    )
    _all_scans(meta, physics)


def read_all(tapes, slots, d):
    pins = {name: digest for name, _, digest in tapes}
    require(
        len(pins) == len(tapes)
        and any(pins == {name: FROZEN[name][1] for name in names} for names in MENUS.values()),
        "unregistered score menu",
    )
    supported = np.diff(d["slot_off"]) > 0
    receipts, vectors = {}, {}
    for name, source, sha in tapes:
        meta, scores = read_scores(Path(source), sha, slots, supported)
        receipts[name] = meta
        vectors.update({name + "/" + arm: x for arm, x in scores.items()})
    for name, meta in receipts.items():
        role = name.removesuffix("_domains")
        model = "model_domains" if role != name else "model"
        if role == "model":
            _model(d, meta, vectors[name + "/raw"], corrected=role != name)
        elif role == "v35":
            _neural(ROOT.parent / "v35_choices_20261211", meta, receipts[model]["physics"])
        elif role == "hard":
            _hard(FROZEN[name][0].parent / "fit.json", meta, receipts[model]["physics"])
        elif role == "unary":
            checked(FROZEN["unary"][0] / "model.json", meta["frozen"])
            require(meta["physics"] == receipts[model]["physics"], "wrong unary observation policy")
        elif role == "nomination":
            fit = json.loads(authenticated(FROZEN[name][0].parent / "fit.json", meta["model"]))
            require(
                fit["schema"] == "casmi.v34.nomination.fit.v1"
                and fit["folds"] == [1, 2, 3, 4]
                and meta["forward"] == FORWARD
                and meta["physics"] == receipts[model]["physics"],
                "unregistered nomination parent",
            )
            if role != name:
                original = receipts[role]
                require(
                    meta["parent"] == pins[role]
                    and meta["model"] == original["model"]
                    and meta["corrected"] == meta["physics"]
                    and meta["arms"] == [arm.replace("nom_", "nomd_", 1) for arm in original["arms"]],
                    "changed corrected nomination fit or controls",
                )
        else:
            require(meta["model"] == pins[model], "different control model")
        if role == "combined":
            require(meta["prior"] == PRIOR, "different prior")
    return vectors, pins


def check_projection(census, meta, d):
    require(meta["slots"] == census.slots, "different canonical key order")
    for k, target in dict(
        owner=census.owner,
        start=census.start,
        generated=census.generated,
        formula_id=slate_inputs.formula_groups(census.formula),
    ).items():
        require(np.array_equal(d[k], target), f"changed {k} axis")
    fixed = archive(ROOT / "judge.npz", meta["judge"])
    for k, target in dict(
        truth=census.truth,
        score=census.score,
        family=census.family,
        masked=census.cells["c3"],
        prior_rr=census.outcomes["direct"],
        weight=census.weight,
    ).items():
        require(np.array_equal(fixed[k], target), f"changed judge {k}")
    prior = slate_prior.load(PRIOR)
    for k in ("start", "owner", "generated", "formula_id"):
        require(np.array_equal(prior[k], d[k]), f"changed prior {k}")
    np.testing.assert_allclose(prior["direct"], census.score, atol=1e-11, rtol=0)
    return prior
