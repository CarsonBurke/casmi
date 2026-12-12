"""An identity-indexed likelihood layer over physical energies. No source class at decision time."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from scripts.discovery import observed_event as event
from scripts.discovery import observed_search
from scripts.discovery import reference_null_event as prices
from scripts.discovery import reference_null_expand as geometry
from scripts.discovery import reference_null_fit as fit
from scripts.discovery import reference_odds as model
from scripts.discovery import reference_odds_issue as first
from scripts.discovery.refit_model_data import digest, require, sha

FIT = "cc384748d87d287e4bdcbdbdaa6dfbdfd70654cfe933cc2e76770db9b9a6e699"
HAZARD = "9a801a74280a31d00a38062dd0493618861604bdb4dfcc197741c32b7a3a0522"
ROOT = fit.ROOT / "orders"
ARMS = (
    "base",
    "union",
    "old",
    "cross",
    "all",
    "low",
    "high",
    "conditional",
    "late",
    "transfer",
    "transfer_ref",
)
MODELS = ("all_sources", "cross_only", "old")
FIELDS = ("sid", "positions", "groups", "scores")
VIEWS = ("history", "prospective", "alternate")


def binding():
    return dict(
        schema="reference.access.raw.2",
        driver=digest(__file__),
        physical=prices.binding(),
        law=fit.binding(),
        fit=FIT,
        hazard=HAZARD,
        arms=list(ARMS),
        models=list(MODELS),
        views=list(VIEWS),
        allow_promotion=False,
    )


def observation(t, widths, ref_width, weights):
    """One role-free scalar per independently measured key and hypothesis."""
    require(
        first.tokens.FEATURES[:6]
        == ("full", "fragment", "matched", "matched_fragment", "ppm", "same_carrier")
        and len(ref_width) == len(t.reference),
        "reference layout",
    )
    x = model.encode(t.link, t.scan, t.reference, t.values[:, :6], widths[t.scan], ref_width)
    owner = np.empty(len(x), np.int64)
    owner[t.link] = t.owner
    require(
        np.array_equal(owner[t.link], t.owner) and (np.diff(owner) >= 0).all(), "nonlocal reference identity"
    )
    return owner, x @ weights


def normalized(weight, physical, keys):
    """Keep an explicit equal share outside the inventory for every missing identity."""
    inside = np.full(len(weight), -np.inf)
    np.maximum.at(inside, keys, physical)
    available = np.isfinite(inside)
    count = int(available.sum())
    prior = weight.copy()
    if count:
        prior[available] += inside[available] + np.log(count) - logsumexp(inside[available])
    return prior


def contact(base, exposure, key, *, check_score=True):
    """Map old addresses back to the measured identity index, leaving unsupported slots at -1."""
    require(
        len(exposure.positions) == len(key) and len(np.unique(exposure.positions)) == len(key),
        "duplicate reference address",
    )
    intersect, previous, fresh = np.intersect1d(
        base.positions, exposure.positions, return_indices=True, assume_unique=True
    )
    if len(intersect):
        for name in ("scores", "sid", "groups") if check_score else ("sid", "groups"):
            require(
                np.array_equal(getattr(base, name)[previous], getattr(exposure, name)[fresh]),
                "mismatched signed old physical evidence",
            )
    oldkey = np.full(len(base.positions), -1, np.int64)
    oldkey[previous] = key[fresh]
    return oldkey


def align(base, exposure, key):
    """Collapse every measured alias to its highest-energy representative."""
    oldkey = contact(base, exposure, key)
    order = np.lexsort((exposure.positions, -exposure.scores, key))
    first_index = np.unique(key[order], return_index=True)[1]
    select = order[first_index]
    result = SimpleNamespace(
        **{
            field: np.r_[getattr(base, field)[oldkey < 0], getattr(exposure, field)[select]]
            for field in FIELDS
        }
    )
    return result, np.r_[oldkey[oldkey < 0], key[select]], oldkey


def repriced(physical, key, log_z, weight, p):
    values = physical.copy()
    live = key >= 0
    values[live] = np.logaddexp(values[live], log_z + model.logit(p) + weight[key[live]])
    return values


def decision(base, transfer, exposure, key, logits):
    """Pure single-bag inference. Keys are local addresses unrelated to chemistry or source."""
    n = len(logits)
    require(
        logits.shape == (n, len(MODELS)) and np.isfinite(logits).all() and ((key >= 0) & (key < n)).all(),
        "unknown measurement address",
    )
    union, membership, late_key = align(base, exposure, key)
    transfer_key = contact(transfer, exposure, key, check_score=False)
    log_z = logsumexp(union.scores)
    w = logits - np.log(max(n, 1))
    primary = w[:, 0]
    conditional = normalized(primary, union.scores[membership >= 0], membership[membership >= 0])
    result = {"base": (base, base.scores), "union": (union, union.scores)}
    for arm, law, prior in (
        ("old", w[:, 2], 0.04),
        ("cross", w[:, 1], 0.04),
        ("all", primary, 0.04),
        ("low", primary, 0.01),
        ("high", primary, 0.15),
        ("conditional", conditional, 0.04),
    ):
        result[arm] = (union, repriced(union.scores, membership, log_z, law, prior))
    result["late"] = (base, repriced(base.scores, late_key, log_z, primary, 0.04))
    result["transfer"] = (transfer, transfer.scores)
    result["transfer_ref"] = (
        transfer,
        repriced(transfer.scores, transfer_key, logsumexp(transfer.scores), primary, 0.04),
    )
    return result


def menu_row(menu, energies, i):
    valid = menu.sid[i] >= 0
    return SimpleNamespace(
        sid=menu.sid[i, valid],
        positions=menu.positions[i, valid],
        groups=menu.groups[i, valid],
        scores=energies[i, valid].astype(np.float64),
    )


def evidence(view, weights, raw, spans):
    alt = view == "alternate"
    token = first.tokens.load(view, first.ALTERNATE if alt else first.BASE)
    require(np.array_equal(raw.ids, token.ids), "wrong raw roster")
    lib = first.library
    if alt:
        offsets = lib._arrays(first.panel_spectra.LIBRARY, {"peak_off": lib.PHYSICAL["peak_off"]}).peak_off
    else:
        offsets = lib._arrays(lib.REF, {"peak_off": lib.STAGE["peak_off"]}).peak_off
    widths = offsets[token.reference + 1] - offsets[token.reference]
    owner, logits = observation(token, raw.lengths, widths, weights)
    key = np.repeat(np.arange(len(owner)), np.diff(token.off))
    ix = np.searchsorted(spans.position, token.position)
    require(
        np.array_equal(spans.position[ix], token.position)
        and np.array_equal(spans.sid[ix], token.sid)
        and np.array_equal(spans.query[ix], owner[key]),
        "unknown reference projection",
    )
    return token.off, np.searchsorted(owner, np.arange(len(raw.ids) + 1)), key, ix, logits


def project(view, raw, weights, spans, menus, old, certs):
    off, starts, key, ix, logits = evidence(view, weights, raw, spans)
    n, d = menus["products"].sid.shape
    result = {
        k: np.full((len(ARMS), n, d), 0 if k == "scores" else -1, dtype=first.early.FIELDS[k]) for k in FIELDS
    }
    result["access"] = np.full((n, len(MODELS)), -np.inf)
    result["offered"] = np.zeros(n, np.int32)
    for i in range(n):
        a, b = starts[i : i + 2]
        selected = slice(off[a], off[b])
        ids = ix[selected]
        measured = SimpleNamespace(
            sid=spans.sid[ids],
            positions=spans.position[ids],
            groups=spans.groups[ids],
            scores=spans.score[ids] + spans.effect[ids],
        )
        if b > a:
            result["access"][i] = logsumexp(logits[a:b], axis=0) - np.log(b - a)
        base = menu_row(menus["products"], old["products"][prices.BRANCH], i)
        transfer = menu_row(menus["late"], old["transfer"][prices.BRANCH], i)
        out = decision(base, transfer, measured, key[selected] - a, logits[a:b])
        require(tuple(out) == ARMS, "incomplete decisions")
        result["offered"][i] = len(out["union"][1]) - len(base.sid)
        for j, (m, z) in enumerate(out.values()):
            require(np.isfinite(z).all(), "invalid price")
            order = np.lexsort((m.positions, -z))[:d]
            for k in FIELDS:
                col = z if k == "scores" else getattr(m, k)
                result[k][j, i, : len(order)] = col[order]
    repeats, _ = first.rank.repeats(result["sid"].reshape(-1, d), certs, certs.resolve)
    require(not repeats, "alias repetition after union")
    print(
        view,
        "new",
        int(result["offered"].sum()),
        "accepted",
        (result["access"] + model.logit(0.04) > 0).sum(0),
        "changed",
        (result["sid"][:, :, 0] != result["sid"][0, :, 0]).sum(1),
        usage.process(),
        flush=True,
    )
    return result


def publish():
    require(not ROOT.exists(), "duplicate release")
    proof = binding()
    w = fit.load(FIT)
    w["old"] = first.fit.load(first.FIT)
    weights = np.column_stack([w[k] for k in MODELS])
    expanded, doc = prices.load(HAZARD)
    old, menus, source = event.prices(geometry.trial(), geometry.MODEL, geometry.TAPE)
    certs = first.bundle.Certificates(first.sweep.ASSETS / "identity", first.sweep.PINS["identity"])
    reports = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp)
        for role in geometry.ROLES:
            search = observed_search.load(role, first.census.PINS[role][0])
            roster = sha(search.ids)
            require(
                roster == doc["reports"][role]["owners"] == source["reports"][role]["owners"],
                "different authenticated roster",
            )
            raw = SimpleNamespace(ids=search.ids, search=search)
            raw.lengths = first.length_index(role, raw)
            for view in first.VIEWS[role]:
                result = project(view, raw, weights, expanded[role], menus[role], old[role], certs)
                path = stage / f"{view}.npz"
                np.savez(path, **result)
                reports[view] = dict(role=role, n=len(raw.ids), owners=roster, sha256=digest(path))
        require(proof == binding() and tuple(reports) == VIEWS, "incomplete projection")
        (stage / "receipt.json").write_text(json.dumps(dict(binding=proof, reports=reports), indent=2))
        stage.rename(ROOT)
    print("published", digest(ROOT / "receipt.json"), usage.process(), flush=True)


def load(pin):
    doc = json.loads(first.library._bound(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding() and tuple(doc["reports"]) == VIEWS, "incomplete signed read")
    out = {}
    for view, info in doc["reports"].items():
        path = first.library._bound(ROOT / f"{view}.npz", info["sha256"])
        with np.load(path, allow_pickle=False) as f:
            row = dict(f)
        require(
            view in first.VIEWS[info["role"]]
            and all(
                row[k].dtype == first.early.FIELDS[k]
                and row[k].shape == (len(ARMS), info["n"], first.rank.DEPTH)
                for k in FIELDS
            )
            and row["access"].shape == (info["n"], len(MODELS)),
            "changed decision arrays",
        )
        for a in row.values():
            a.flags.writeable = False
        out[view] = row
    return out, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(scope.report())
