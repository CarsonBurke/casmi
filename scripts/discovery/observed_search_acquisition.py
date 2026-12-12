"""Immutable transfer of precursor evidence at the current production decision boundary."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.inverse import observed_search as chemistry
from scripts.discovery import deployment_repeat_issue as production
from scripts.discovery import observed_search_acquisition_fit as fit
from scripts.discovery import observed_search_regime_rank as source
from scripts.discovery import path_contamination, path_gradient
from scripts.discovery import refit_model_data as data
from scripts.discovery import selection_cross as frozen
from scripts.discovery.refit_model_data import require

COMPACT = "bb582afbbaab956d71ced1a97b9e7cf6ea4a246ddc7b393d961a6c09c0e65cac"
DENSITY = "28369ad49c9f3b6f21829da40e51b14afafa3095d6b63c8f88208edaf325776d"
DEPLOYMENT = "34980e17a82b08017fb92ba9e872480d0c9c1d1658653c61e66810522433ca50"
MIX = "969146d4a86ae5062dacd70244f6af9d05d57ba5ce65512271d9415ecae4979f"
ROOT = fit.ROOT / "offers"
MODELS = ("cross", "separated", "integrated", "hierarchy", "mixed", "mixed_int")
SPECIAL = ("integrated", "mixed")
RAW = ("control", "signed", "compact")
SHIFTS = ("reflected", "minus", "minus_signed", "plus", "plus_signed")
D = ("raw", "density")
field = fit.field
model = source.fit.measured
obs = model.observation


def proof():
    return dict(
        schema="casmi.discovery.acquisition.cross.v1",
        compact=COMPACT,
        fit=fit.proof(),
        signed=source.MODEL,
        signed_fit=source.fit.binding(),
        density=DENSITY,
        mixture=MIX,
        production=DEPLOYMENT,
        planned=list(MODELS),
        special=list(SPECIAL),
        shifts=list(SHIFTS),
        order=list(RAW),
        priors=list(D),
        code=data.digest(__file__),
        imports={
            m.__name__: data.digest(m.__file__)
            for m in (
                production,
                frozen,
                frozen.cross,
                production.path_marginal,
                chemistry,
                path_contamination,
                path_gradient,
            )
        },
        allow_promotion=False,
    )


def lift(g, values, shape):
    out = np.zeros(shape, np.float64)
    require(values.shape == (len(g.owner),) and np.isfinite(values).all(), "wrong adjustment")
    out[g.pos] = values[g.grp]
    return out


def perturb(context, ppm):
    change = context.mz * (ppm * 1.0e-6)
    x = context.values.copy()
    x[:, 3] -= change * (x[:, 2] > 0)
    return replace(context, mz=context.mz + change, values=x)


def shifts(role, menu, grid, weights):
    raw = obs.obs.load(role, obs.chemistry.PINS[role])
    r = raw.routes
    g = path_gradient.geometry(menu.groups)
    row = path_contamination.coordinates(g, r)

    def rows(x):
        return lift(g, x, menu.groups.shape)

    inc = source.fit.increments(source.MODEL, role, r)
    output = {"control": np.zeros_like(menu.scores)}
    output.update({k: rows(inc[k][row]) for k in ("signed", "reflected")})
    context = obs.load(model.CONTEXT, role)
    batch = raw.batch
    columns = field.observations(batch, raw.observed)
    require(
        np.array_equal(columns.counts, context.counts)
        and np.array_equal(columns.mz, context.mz)
        and np.array_equal(columns.adduct, context.adduct)
        and np.array_equal(columns.values[:, :2], context.values[:, :2]),
        "different acquisition observations",
    )
    compact = field.correction(batch, raw.observed, grid, menu.groups, weights)
    control, _, _ = model.load(source.fit.FULL, role)
    original = control[row]
    reference = field.transport(original[:, field.COLUMNS], weights)
    require(np.array_equal(compact, rows(reference)), "deployment field differs")
    output["compact"] = compact
    signed = source.fit.load(source.MODEL)["coefficients"]["signed"]["weights"]
    coef = np.asarray(signed, np.float64)
    vocab = batch._vocab
    counts = np.bincount(g.owner, minlength=len(menu.sid))

    def mass(x):
        return chemistry.evidence(grid, g.owner, g.fkey, x.owner, x.adduct, x.mz, vocab)[0]

    nominal = mass(context)
    require(np.allclose(nominal, r.evidence[row], atol=1e-9, rtol=0), "different physical evidence")
    for key, ppm in (("minus", -1.75), ("plus", 1.75)):
        x = perturb(context, ppm)
        changed = field.physical.project(x, vocab, grid, counts, g.fkey)[:, : len(coef)].astype(np.float16)
        adjustment = (changed.astype(np.float64) - original) @ coef
        output[key] = rows(mass(x) - nominal)
        output[key + "_signed"] = output[key] + output["signed"] + rows(adjustment)
    return output, data.sha(raw.ids)


def readers(menu, base, effects, mixed):
    """Prices after one prior, retaining absolute and difference channel semantics."""
    require(
        base.dtype == np.float64
        and mixed.dtype == np.float32
        and not base[~menu.valid].any()
        and np.isfinite(base).all()
        and not mixed[:, ~menu.valid].any(),
        "changed mixture channels",
    )
    return dict(
        cross=base + effects["cross"],
        separated=base + effects["separated"],
        integrated=base + effects["integrated"],
        hierarchy=frozen.cross.hierarchy(menu.groups, base, effects["separated"], effects["integrated"]),
        mixed=base + mixed[0],
        mixed_int=production.path_marginal.prices(menu.groups, base, mixed),
    )


def policies():
    for p in D:
        for k in MODELS:
            for shift in RAW:
                yield k, p, shift
    for k in SPECIAL:
        for shift in SHIFTS:
            yield k, D[0], shift


def prices(menu, effects, mixed, density, changes):
    output = {}
    for p in D:
        prior = menu.scores if p == "raw" else menu.scores + density
        for shift in RAW:
            for k, x in readers(menu, prior + changes[shift], effects, mixed).items():
                output[k, p, shift] = x
    for shift in SHIFTS:
        base = menu.scores + changes[shift]
        output["integrated", "raw", shift] = base + effects["integrated"]
        output["mixed", "raw", shift] = base + mixed[0]
    require(output.keys() == set(policies()), "missing scenario")
    return {".".join(key): output[key] for key in policies()}


def role_scores(role, controls, cross, mix, density, grid, w):
    menu, known = controls
    reference, base, responses = mix
    for field_name in frozen.order.early.FIELDS:
        require(
            np.array_equal(getattr(menu, field_name), getattr(reference, field_name)), "changed products menu"
        )
    signed, owner = shifts(role, menu, grid, w)
    change = frozen.selection.schema.density.project(density, menu.groups)
    effects = dict(zip(frozen.cross.MODELS, cross, strict=True))
    mixed = responses[production.READERS.index("mixed")]
    out = prices(menu, effects, mixed, change, signed)
    for k in MODELS[:4]:
        for p, suffix in zip(D, ("", "_D"), strict=True):
            require(np.array_equal(out[f"{k}.{p}.control"], known[k + suffix]), "changed original 39862")
    for name, z in production.prices(reference, base, responses):
        if name in ("joint.mixed.native", "joint.mixed.integrated"):
            k = "mixed" if name.endswith("native") else "mixed_int"
            require(np.array_equal(out[f"{k}.raw.control"], z), "changed original 39910")
    return out, dict(
        owners=owner,
        sid=data.sha(menu.sid),
        groups=data.sha(menu.groups),
        slots=int(menu.valid.sum()),
        shifts={k: data.sha(x) for k, x in signed.items()},
        D=data.sha(change),
    )


def issue(scope):
    require(not ROOT.exists(), "existing decision file")
    binding = proof()
    w = fit.load(COMPACT)[0]
    controls = frozen.load(DENSITY)
    density = frozen.selection.schema.load(frozen.selection.TABLE).dense()
    trial = frozen.cross.event.trial(frozen.cross.TRIAL)
    effects, doc = frozen.cross.direct.load(trial, frozen.sealed.FIT, frozen.sealed.PIN)
    release, prior = production.load(MIX, DEPLOYMENT)
    grid = obs.obs.catalogue()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / ROOT.name
        stage.mkdir()
        roles = {}
        for role in frozen.ROLES:
            z, report = role_scores(
                role, controls[role], effects[role]["products"], release[role]["products"], density, grid, w
            )
            require(
                report["owners"] == doc["reports"][role]["owners"] == prior["reports"][role]["owners"],
                "roster changed",
            )
            path = stage / (role + ".npz")
            np.savez(path, **z)
            report.update(bytes=path.stat().st_size, sha256=data.digest(path))
            roles[role] = report
            print(role, len(z), report["slots"], report["sha256"], flush=True)
            del z
        require(proof() == binding, "changed code")
        doc = dict(binding=binding, roles=roles, usage=usage.process(), scope=scope.report())
        p = stage / "receipt.json"
        p.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        pin = data.digest(p)
        stage.rename(ROOT)
    print(pin, doc["usage"], doc["scope"], flush=True)


def load(pin, role):
    p = ROOT / "receipt.json"
    require(
        role in frozen.ROLES and p.resolve() == p.absolute() and data.digest(p) == pin,
        "different policy transfer",
    )
    doc = json.loads(p.read_bytes())
    require(doc["binding"] == proof() and tuple(doc["roles"]) == frozen.ROLES, "different decision release")
    orders, owner = production.inputs.menu(role)
    menu = orders["products"]
    info = doc["roles"][role]
    file = ROOT / (role + ".npz")
    require(
        info["owners"] == owner
        and info["sid"] == data.sha(menu.sid)
        and info["groups"] == data.sha(menu.groups)
        and not file.is_symlink()
        and data.digest(file) == info["sha256"],
        "changed decisions",
    )
    with np.load(file, allow_pickle=False) as f:
        prices = dict(f)
    require(
        list(prices) == [".".join(key) for key in policies()]
        and all(
            z.shape == menu.scores.shape
            and z.dtype == np.float64
            and not z[~menu.valid].any()
            and np.isfinite(z).all()
            for z in prices.values()
        ),
        "misaligned price surface",
    )
    return menu, prices, info


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
