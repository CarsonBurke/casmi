"""One private assignment and a public design summary. No inference or grading endpoint.

The two prospective cohorts remain closed. A future comparison requires a
separate preregistered release against this exact receipt. Never project a
cohort by joining broad control masks to model inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from io import BytesIO
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr

from casmi import usage
from scripts.discovery import prospective_control_check as checks
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_transport as transport
from scripts.discovery import prospective_variant as variant
from scripts.discovery.prospective_frame import require, sha

PREFLIGHT = "f0c068d21e2e25dc1e66c424f1470a93aad7d7ab10cd513288811113c99ae451"
DESIGN = Path("docs/experiments/2026-12-12_discovery_prospective-transport.md")
PROTOCOL = "c4e400fb888b9288728703d1b6e3e1be3c6684ddee1ae93b209e132b8b835253"
OUT = checks.ROOT / "sealed"
ENTROPY = checks.ROOT / "private.entropy"
COHORTS = ("study", "repeat")


def sources():
    content = DESIGN.read_bytes()
    text = content[content.index(b"## ") :][:6797]
    require(hashlib.sha256(text).hexdigest() == PROTOCOL, "changed design")
    return dict(
        protocol=PROTOCOL,
        producer=sha(__file__),
        preflight=PREFLIGHT,
        check=sha(checks.__file__),
        reporting=sha(variant.__file__),
        strata=sha(transport.__file__),
        origin=checks.proof(),
    )


def preflight():
    record = json.loads(custody.bound(checks.OUT / "proof.json", PREFLIGHT))
    require(
        record["schema"] == "casmi.transport.preflight.v1"
        and record["inputs"] == checks.proof()
        and record["allow_release"] is False
        and record["allow_promotion"] is False,
        "changed control rules",
    )
    with np.load(
        BytesIO(custody.bound(checks.OUT / "positions.npz", record["axis"])), allow_pickle=False
    ) as f:
        positions = dict(f)
    data = checks.candidates()
    n = len(positions["raw"])
    require(
        np.array_equal(np.repeat(np.arange(len(data["unit"])), data["n_scans"]), positions["group"])
        and len(np.unique(positions["raw"])) == n == record["statistics"]["scans"]
        and len(positions["donors"]) == len(np.unique(positions["donors"]))
        and n + len(positions["donors"]) == len(positions["roots"]),
        "lost or duplicated physical observation",
    )
    unit = np.r_[data["unit"][positions["group"]], positions["donor_unit"]]
    deny = checks.quarantine(unit, positions["roots"], n)
    require(np.array_equal(deny, positions["cross_donor_veto"]), "inter-unit recording")
    return data, positions


def entropy(path):
    """An interrupted publication resumes the same draw. Exclusive creation prevents races."""
    require(not path.is_symlink(), "invalid entropy custody")
    if not path.exists():
        with path.open("xb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(secrets.token_bytes(32))
            stream.flush()
            os.fsync(stream.fileno())
    require(
        path.is_file() and path.stat().st_nlink == 1 and path.stat().st_size == 32, "invalid assignment key"
    )
    return path.read_bytes()


def draw(secret, domain, identifier, size):
    """Uniform integer without reducing nonmultiples of 'size' modulo 'size'."""
    require(len(secret) == 32 and 0 < size < 2**64, "invalid sampling range")
    modulus = 1 << 128
    limit = modulus - modulus % int(size)
    index = int(identifier).to_bytes(8, "little")
    counter = 0
    while True:
        value = int.from_bytes(
            hashlib.blake2b(
                index + counter.to_bytes(8, "little"), key=secret, person=domain, digest_size=16
            ).digest(),
            "little",
        )
        if value < limit:
            return value % int(size)
        counter += 1


def select(data, secret):
    """Equal chance for each identity in a component and each source within that identity."""
    owner = data["parent"]
    unit = data["unit"]
    values, first, index, ns = np.unique(owner, return_index=True, return_inverse=True, return_counts=True)
    require(
        np.array_equal(unit[first[index]], unit)
        and len(np.unique(np.stack((owner, data["source"])), axis=1).T) == len(owner),
        "identity split or duplicate acquisition group",
    )
    labels, which, nu = np.unique(unit[first], return_inverse=True, return_counts=True)
    by_unit = np.argsort(which, kind="stable")
    by_owner = np.argsort(index, kind="stable")
    begin_u = nu.cumsum() - nu
    begin_s = ns.cumsum() - ns
    selected = []
    for i, label in enumerate(labels):
        row = by_unit[begin_u[i] + draw(secret, b"component", label, nu[i])]
        selected.append(by_owner[begin_s[row] + draw(secret, b"source", values[row], ns[row])])
    return np.asarray(selected), nu[which[index]], ns[index]


def pair(data, chosen, secret):
    """Sort within source and chemistry, then pair odd residues globally."""
    count = len(chosen)
    polarity = (data["positive"] > 0).astype(np.int32) + 2 * (data["negative"] > 0)
    cell = data["source"].astype(np.int32) * len(transport.STRATA) + data["stratum"]
    tie = np.array([draw(secret, b"tiebreak", j, 1 << 60) for j in chosen])
    flags = (
        tie,
        data["n_scans"][chosen],
        data["mass"][chosen],
        polarity[chosen],
        (data["extra"][chosen, 1] > 0),
    )
    order = np.lexsort((*flags, cell[chosen]))
    edge = np.r_[0, 1 + np.flatnonzero(np.diff(cell[chosen[order]])), count]
    residual = []
    pairs = []
    for a, b in zip(edge[:-1], edge[1:], strict=True):
        if (b - a) % 2:
            b -= 1
            residual.append(order[b])
        pairs.extend(order[a:b].reshape(-1, 2))
    if residual:
        extra = np.asarray(residual)
        extra = extra[np.lexsort(tuple(k[extra] for k in flags))]
        pairs.extend(extra[i : i + 2] for i in range(0, len(extra), 2))
    assignment = np.full(len(cell), -1, np.int8)
    partner = np.full(len(cell), -1, np.int32)
    for i, members in enumerate(pairs):
        subset = chosen[members]
        assignment[subset] = np.arange(len(subset)) ^ draw(secret, b"orientation", i, 2)
        partner[subset] = i
    return assignment, partner


def allocation(data, secret):
    chosen, identities, sources_for_owner = select(data, secret)
    assignment, partner = pair(data, chosen, secret)
    probability = 0.5 / (identities * sources_for_owner)
    ordering = np.full(len(assignment), -1, np.int32)
    for k in range(2):
        groups = np.flatnonzero(assignment == k)
        order = np.argsort([draw(secret, b"query-order", row, 1 << 60) for row in groups])
        ordering[groups[order]] = np.arange(len(groups))
    return dict(
        cohort=assignment,
        pair=partner,
        identities=identities,
        sources=sources_for_owner,
        probability=probability,
        order=ordering,
    )


def checked(data, results):
    cohort = results["cohort"]
    used = cohort >= 0
    n = int(used.sum())
    require(
        np.isin(cohort, [-1, 0, 1]).all() and abs(int((cohort == 0).sum()) - int((cohort == 1).sum())) <= 1,
        "unbalanced allocation",
    )
    require(
        n == len(np.unique(data["unit"]))
        and all(len(np.unique(data[field][used])) == n for field in ("family", "unit", "parent", "formula")),
        "units overlap or incomplete",
    )
    cell = data["source"] * len(transport.STRATA) + data["stratum"]
    for level in np.unique(cell[used]):
        require(
            abs(int((cohort[cell == level] == 0).sum()) - int((cohort[cell == level] == 1).sum())) <= 1,
            "unbalanced source chemistry",
        )
    pairs = results["pair"]
    require(
        (pairs[used] >= 0).all()
        and (pairs[~used] == -1).all()
        and (results["order"][~used] == -1).all()
        and len(np.unique(pairs[used])) == (n + 1) // 2,
        "wrong pair roster",
    )
    for k in range(2):
        arm = cohort == k
        require(
            len(np.unique(pairs[arm])) == int(arm.sum())
            and np.array_equal(np.sort(results["order"][arm]), np.arange(int(arm.sum()))),
            "unpaired or repeated arm position",
        )
    probability = results["probability"]
    require(
        (probability > 0).all()
        and np.allclose(
            np.bincount(np.unique(data["unit"], return_inverse=True)[1], weights=probability), 0.5
        ),
        "wrong inclusion probabilities",
    )


def design_power(weights):
    """Conditional on independent selected units and illustrative paired SD, no hidden calibration."""
    weights = weights / weights.sum()
    effective = float(1 / np.dot(weights, weights))
    z = NormalDist().inv_cdf(0.975)
    result = {"effective_n": effective}
    for value in (0.35, 0.43):
        se = value / np.sqrt(effective)
        result[str(value)] = dict(
            mde80=float((z + NormalDist().inv_cdf(0.8)) * se),
            power_03=float(ndtr(0.03 / se - z) + ndtr(-0.03 / se - z)),
            power_06=float(ndtr(0.06 / se - z) + ndtr(-0.06 / se - z)),
        )
    return result


def marginal_support(mass, scans):
    """Minimal entropy tilt matching only mass/count margins. Sensor support remains absent."""
    ix = (mass >= 157) & (mass <= 1159) & (scans >= 1) & (scans <= 16)
    n = int(ix.sum())
    if not n:
        return dict(eligible=0, feasible=False)
    values = np.column_stack([mass[ix] <= 348, scans[ix], scans[ix] < 3, scans[ix] > 3]).astype(float)
    centered = values - [0.5, 3.75, 0.5, 0.5]

    def objective(theta):
        log_weight = centered @ theta
        norm = logsumexp(log_weight)
        return float(norm - np.log(n)), np.exp(log_weight - norm) @ centered

    fit = minimize(
        objective,
        np.zeros(4),
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None), (None, None), (None, 0), (None, 0)],
        options=dict(gtol=1e-9, ftol=1e-14),
    )
    log_weight = centered @ fit.x
    p = np.exp(log_weight - logsumexp(log_weight))
    errors = p @ centered
    ok = fit.success and np.max(np.abs(errors[:2])) < 1e-5 and np.max(errors[2:]) <= 1e-5
    if not ok:
        return dict(eligible=n, feasible=False)
    return dict(
        eligible=n,
        feasible=True,
        achieved=(p @ values).tolist(),
        max_weight=float(p.max()),
        kl=float(p @ (log_weight - logsumexp(log_weight) + np.log(n))),
        **design_power(p),
    )


def summarize(data, positions, assignment):
    # Only nonidentifying marginal statistics leave custody. All details stay recoverable from private arrays.
    result = {}
    for k, label in enumerate(COHORTS):
        ix = assignment["cohort"] == k
        subset = {name: x[ix] for name, x in data.items()}
        n = int(ix.sum())
        counts = {name: int((subset["stratum"] == i).sum()) for i, name in enumerate(transport.STRATA)}
        absent = subset["stratum"] == 0
        info = variant.bias(subset)
        del info["minmax_mass"]
        instruments = info.pop("instruments")
        reported = {key: count for key, count in instruments.items() if count >= 8}
        info["instrument_groups"] = {**reported, "other": n - sum(reported.values())}
        info["explicit_tims_scans"] = int(positions["tims"][ix].sum())
        m = subset["mass"]
        info["mass_bands"] = np.bincount(
            np.select([m < 157, m <= 348, m < 550, m <= 1159], [0, 1, 2, 3], default=4), minlength=5
        ).tolist()
        info["polarity_reference"] = int((subset["extra"][:, 2] > 0).sum())
        info["missing_formula"] = int((~subset["formula_available"]).sum())
        info["stored_missing_scans"] = int(positions["unstored"][ix].sum())
        power = {
            "components": design_power(np.ones(n)),
            "all_groups": design_power(1 / assignment["probability"][ix]),
        }
        if 0 < absent.sum() < n:
            for share in (0.15, 0.25, 0.39):
                power[str(share)] = design_power(
                    np.where(absent, share / absent.sum(), (1 - share) / (~absent).sum())
                )
        result[label] = dict(
            units=n,
            sources={custody.NAMES[j]: int((subset["source"] == j).sum()) for j in (2, 3)},
            strata=counts,
            scans=int(subset["n_scans"].sum()),
            qualifiers=info,
            power=power,
            mass_and_count_only=marginal_support(m, subset["n_scans"]),
        )
    return result


def moments(data, probability):
    out = {}
    for k in ("mass", "n_scans", "supported"):
        val = data[k].astype(np.float64)
        out[k] = dict(
            first=float(np.average(val, weights=probability)),
            second=float(np.average(val**2, weights=probability)),
        )
    out["component_count"] = int(round(2 * probability.sum()))
    out["assignment_probability_range"] = [float(probability.min()), float(probability.max())]
    return out


def report(data, positions, assignment):
    checked(data, assignment)
    return dict(
        profile=summarize(data, positions, assignment),
        expected_component_moments=moments(data, assignment["probability"]),
        allow_release=False,
        allow_promotion=False,
        registered_comparisons=[],
    )


def publish(scope):
    require(not OUT.exists(), "will not replace or redraw existing cohorts")
    upstream = sources()
    data, positions = preflight()
    secret = entropy(ENTROPY)
    assignment = allocation(data, secret)
    summary = report(data, positions, assignment)
    require(upstream == sources(), "methods changed before publication")
    with TemporaryDirectory(dir=checks.ROOT) as d:
        staged = Path(d) / "sealed"
        private = staged / "private"
        private.mkdir(mode=0o700, parents=True)
        np.savez(private / "allocation.npz", **assignment)
        doc = dict(
            schema="casmi.transport.sealed.v1",
            provenance=upstream,
            entropy_commitment=sha(ENTROPY),
            selection=sha(private / "allocation.npz"),
            **summary,
            process=usage.process(),
            scope=scope.report(),
        )
        (staged / "design.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        staged.rename(OUT)
    print(sha(OUT / "design.json"), {k: (v["units"], v["strata"]) for k, v in summary["profile"].items()})


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
