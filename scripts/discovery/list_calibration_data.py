"""Bind answer-independent catalogue evidence to the family-routed raw FIT exposure."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import fit_prior_honest_fit, fit_routes_menu, fit_routes_target, observed_bundle
from scripts.discovery import observed_early_issue as asset
from scripts.discovery import transfer_prior_lookup as public
from scripts.discovery import valence_indexed_fit as environmental
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_physical_list_calibration_20261212")
MENU = "076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba"
TARGET = "e1318749f12aba56675e38067a2a32d94372f51f361aca1f921d6102261511c8"
PRIOR = "be2f63c1046e335e3da2950f639764d0052966ac79ccc204379a0bda34e0278a"
SEARCH = "663d21efae0d06751a1f62ccc42fa5ad76a365e9cb4dd5277105d10b4039e4f6"
PRODUCT = "4e434a3d0bea1063a186a0f14cfd2ce3c1f8f1fd04c03e94731a6c8e8f2e7df4"
ENV = "6608c6984dae71829aabb93808ee83d9c50353ccf90cb786afabba16d8d5670e"
ISSUE = "d3586493c634aeb355bce8d1952b4f9c923190527d13e5ec7ccfb9c3ed31219e"
SOURCE = "38fb15b8ba6c68c9c40d0369623042b3dd142ab5b80eb474d568fda3b90f8591"


def validate_roles(labels, folds, routing):
    require(labels.menu == MENU and np.array_equal(labels.folds, folds), "changed FIT folders")
    require(
        len(np.unique(labels.family)) == sum(len(np.unique(labels.family[folds == j])) for j in range(1, 5)),
        "family crossing",
    )
    require(len(routing) == 4, "wrong number of routes")
    for i, r in enumerate(routing, 1):
        donor = (2, 1, 4, 3)[i - 1]
        require(
            r["receiver"] == i
            and r["donor"] == donor
            and r["held"] == np.count_nonzero(folds == i)
            and r["n"] == np.count_nonzero(folds == donor)
            and set(r["teacher"]) == {0, i, donor},
            "training ancestry includes a receiving owner",
        )


def project(bundle, sid, address, side, coefficients):
    """One public read, legacy public slope applied with the authenticated route per row."""
    require(
        address.shape == sid.shape
        and np.array_equal(address >= 0, sid >= 0)
        and coefficients.shape == (len(sid), 12),
        "wrong catalogue shape",
    )
    packed = observed_bundle.read_public(asset.ASSETS / "identity", sid.clip(min=0), SOURCE)
    packed[sid < 0] = 0
    require((packed[..., 6] < 64).all(), "invalid public field")
    offsets = np.empty(sid.shape, np.float32)
    env = np.empty((*sid.shape, 24), np.float16)
    for start in range(0, len(sid), 1024):
        s = slice(start, start + 1024)
        a = address[s]
        live = a >= 0
        require(
            np.array_equal(bundle.addresses[a[live]], (sid[s] * 3 + side[s, None])[live]),
            "wrong environment role",
        )
        v = bundle.features[a]
        v[~live] = 0
        env[s] = v
        x = public.decode(packed[s])
        offsets[s] = np.einsum("nki,ni->nk", x, coefficients[s], dtype=np.float64)
        require(np.isfinite(env[s]).all() and np.isfinite(offsets[s]).all(), "bad chemistry")
    return dict(packed=packed, environment=env, public=offsets)


def binding():
    return dict(
        menu=MENU,
        target=TARGET,
        prior=PRIOR,
        products=PRODUCT,
        structure=SEARCH,
        environment=ENV,
        public=SOURCE,
        program=digest(__file__),
        decoder=digest(public.__file__),
        reader=digest(observed_bundle.__file__),
        fields=list(public.NAMES),
    )


def run():
    start = perf_counter()
    d, folds, _ = fit_prior_honest_fit.verify(PRIOR)
    labels = fit_routes_target.load(TARGET)
    validate_roles(labels, folds, d["contract"]["roles"])
    coeff = np.asarray([r["models"]["joint"]["coeff"] for r in d["fits"]], np.float32)
    m = fit_routes_menu.load(MENU)
    nomination = json.loads((fit_routes_menu.ROOT / "receipt.json").read_bytes())["binding"]["proposal"]
    require(
        nomination["donor_only"]
        and nomination["prior"] == PRIOR
        and nomination["search"] == SEARCH
        and nomination["products"] == PRODUCT
        and nomination["roles"] == ["fit"],
        "wrong OOF gate",
    )
    selected = np.flatnonzero(labels.target < 128)
    require(
        len(selected) == 65960
        and m.valid[selected, labels.target[selected]].all()
        and m.valid.sum() == 9075427
        and np.array_equal(m.scores[m.valid].astype(np.float32), m.offsets.joint[m.valid]),
        "changed training targets",
    )
    require(environmental.PIN == ENV and asset.PINS["identity"] == SOURCE, "wrong evidence release")
    authorized = perf_counter()
    bundle, ref = environmental.load()
    require(ref["fit"] == sha(m.sid) and ref["binding"]["fit_target"] == TARGET, "crossed input menus")
    loaded = perf_counter()
    fields = project(bundle, m.sid, bundle.fit, (folds >= 3).astype(np.int32), coeff[folds - 1, -12:])
    del bundle
    projected = perf_counter()
    flags = fields["packed"][..., 6]
    target = labels.target[selected]
    freq = {
        name: dict(
            slots=int(((flags >> i) & 1).sum()), targets=int(((flags[selected, target] >> i) & 1).sum())
        )
        for i, name in enumerate(public.MEMBERS)
    }
    positions = m.sid[selected, target]
    negatives = {}
    for j in range(1, 5):
        rows = np.flatnonzero(folds == j)
        eligible = positions[folds[selected] == j]
        others = np.flatnonzero(folds != j)
        wrong = m.sid[others].copy()
        y = labels.target[others]
        present = np.flatnonzero(y < 128)
        wrong[present, y[present]] = -1
        negatives[j] = dict(
            owners=len(rows), reached=len(eligible), contacts=int(np.isin(eligible, wrong[wrong >= 0]).sum())
        )
    ROOT.mkdir(exist_ok=True, parents=True)
    receipt = dict(
        binding=binding(),
        owner=sha(m.owners),
        sid=sha(m.sid),
        groups=sha(m.groups),
        prior=sha(m.offsets.joint),
        negatives=negatives,
        membership=freq,
        seconds=[authorized - start, loaded - authorized, projected - loaded],
        payload=io.save(ROOT / "training.npz", **fields),
    )
    print(negatives, freq, receipt["seconds"], flush=True)
    return receipt


if __name__ == "__main__":
    with usage.Scope() as scope:
        io.publish(ROOT / "training.json", scope, **run())
