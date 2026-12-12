"""Training-only homolog exclusion and measured isomer ratio controls on B4."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import reaction_memory_supply as source
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

issue = source.issue
events = source.events
prior = issue.prior
PIN = "b37d3d6a4fe1d687c3ce76a276ad9986183e869fe5739fec1b489cc862c2b93f"


def group(a):
    return np.unique(a, axis=0, return_inverse=True)[1]


def enrich(raw, formula, split, adduct):
    require(chem.ELEMENTS[:2] == ("C", "H"), "element order")
    c, h = formula[:, :2].astype(np.int64).T
    other = formula[:, 2:]
    return dict(
        formula=group(formula),
        series=group(np.column_stack((h - 2 * c, other))),
        hetero=group(other),
        long=(c >= 18) & (2 * h >= 3 * c),
        split=split,
        raw=raw,
        carrier=adduct,
    )


@njit(cache=True)
def ratio(owner, mode, mass, raw):
    begin, adduct, off, mz, power, precursor = raw
    intensity = np.zeros_like(mass)
    for i in range(len(owner)):
        neg = mode[i] & 1
        sign = 1 - 2 * neg
        for s in range(begin[owner[i]], begin[owner[i] + 1]):
            if adduct[s] != (19 if neg else 6) or off[s + 1] - off[s] < 4:
                continue
            p = precursor[s]
            tol = max(0.003, 1e-5 * p)
            if abs(p - mass[i, 0] - mass[i, 1] - sign * events.PROTON) > tol:
                continue
            for j in range(off[s], off[s + 1]):
                if power[j] < 0.01:
                    continue
                for side in range(2):
                    d = mz[j] - mass[i, side] - sign * events.PROTON
                    k = round(d / events.H)
                    if (
                        -3 <= k <= 3
                        and max(abs(d - k * events.H), abs(p - mz[j] - mass[i, 1 - side] + k * events.H))
                        <= tol
                    ):
                        intensity[i, side] = max(power[j], intensity[i, side])
    return intensity


def reciprocal(x, predict):
    u, v = prior.paired(x)
    raw = x.raw
    power = np.maximum.reduceat(raw.intensity, raw.peak_off[:-1])
    participants = np.unique(np.r_[u, v])
    intensity = ratio(
        x.owner[participants],
        x.mode[participants],
        x.split[x.site[participants]],
        (raw.owner_offsets, x.carrier, raw.peak_off, raw.mz, raw.intensity, raw.pmz),
    )
    observed = (intensity[:, 0] > 0).astype(int) + 2 * (intensity[:, 1] > 0)
    consistent = np.zeros(len(x.owner), bool)
    consistent[participants] = observed == x.marked[participants]
    ok = consistent[u] & consistent[v] & (x.hashes[x.site[u], 2] != x.hashes[x.site[v], 2])
    u, v = u[ok], v[ok]
    measured = np.zeros(len(x.owner))
    measured[participants] = np.log(np.maximum(0.01, intensity[:, 0])) - np.log(
        np.maximum(0.01, intensity[:, 1])
    )
    difference = measured[u] - measured[v]
    out = {}
    for tag, select in x.groups.items():
        use = select[x.owner[u]] & select[x.owner[v]]
        ids = use & (np.abs(difference) >= np.log(2))
        f = x.formula[x.owner[u[ids]]]
        data = {}
        for key, p in predict.items():
            predicted = np.log(p[:, 1] + p[:, 3]) - np.log(p[:, 2] + p[:, 3])
            sign = (predicted[u[ids]] - predicted[v[ids]]) * np.sign(difference[ids])
            data[key] = dict(
                ratio=prior.accuracy(sign, f), **prior.reciprocal(x, np.log(p), x.marked, (u[use], v[use]))
            )
        out[tag] = dict(
            pairs=int(use.sum()),
            sites_changed=int(((x.marked[u] != x.marked[v]) & use).sum()),
            owners=len(np.unique(x.owner[np.r_[u[use], v[use]]])),
            methods=data,
        )
    return dict(
        peaks=np.quantile(power, [0, 0.5, 1]).tolist(),
        mismatches=int((~consistent[participants]).sum()),
        reports=out,
    )


def estimate(x):
    table = vars(events.archive.load(events.ROOT / "library.npz", source.TABLE))
    good = x.rival >= 0
    n = len(x.owner)
    which = np.r_[x.site, x.rival[good]]
    mode = np.r_[x.mode, x.mode[good]]
    owners = np.r_[x.owner, x.owner[good]]
    fold = x.fold[owners]
    p = {}
    support = {}
    for level in range(4):
        key = issue.key(mode, x.hashes[which, level - 1]) if level else mode
        keys = table[f"key{level}"]
        j = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        fit = table[f"count{level}"][j, 0].astype(float)
        fit[keys[j] != key] = 0
        code = np.unique(key, return_inverse=True)[1]
        all_b4 = source.cross_counts(code, x.owner, fold, x.marked)
        rules = dict(fit=fit, mix=fit + all_b4)
        for name, label in dict(
            formula=x.formula, homolog=x.series, hetero=x.hetero, nitrogen=x.groups["nfree"].astype(int)
        ).items():
            val = code * (int(label.max()) + 1) + label[owners]
            same = source.cross_counts(val, x.owner, fold, x.marked)
            diff = all_b4 - same
            require(diff.min() > -1.0e-7, "non-nested chemical count")
            rules[name] = fit + np.maximum(diff, 0)
        for name, count in rules.items():
            p[name] = source.smooth(count, p.get(name, 0.25))
            if level >= 2:
                support[f"{name}{level - 1}"] = count.sum(1)
    nll, margin = {}, {}
    for k, v in p.items():
        nll[k] = -np.log(v[np.arange(n), x.marked])
        contrasts = prior.compare(x.marked[good], v[:n][good], v[n:], np.full((good.sum(), 4), 0.25))
        for a in ("raw", "direction", "collapsed", "swapped"):
            z = np.zeros(n)
            z[good] = contrasts[a]
            margin[k + "_" + a] = z
    return p, margin, nll, support


def concentration(x, mask):
    selected = mask[x.owner]
    out = {}
    for tag, v in dict(
        formula=x.formula[x.owner], series=x.series[x.owner], hetero=x.hetero[x.owner], r2=x.hashes[x.site, 2]
    ).items():
        counts = np.sort(np.unique(v[selected], return_counts=True)[1])
        if len(counts):
            out[tag] = dict(n=len(counts), largest=int(counts[-1]), ten=int(counts[-10:].sum()))
    return out


def run(pool):
    proof = read_receipt(events.ROOT / "supplement.json", PIN)
    require(
        proof["deployment_only"]
        and not proof["allow_evaluation"]
        and not proof["allow_promotion"]
        and not proof["allow_inference"]
        and proof["table"] == source.TABLE,
        "untrusted frequencies",
    )
    x = source.source(pool, enrichment=enrich)
    o4 = x.groups["o4"]
    x.groups.update(long=o4 & x.long, other=o4 & ~x.long)
    p, margin, nll, support = estimate(x)
    groups = {}
    for tag, mask in x.groups.items():
        d = source.summarize(x, margin, nll, support, mask)
        if tag in proof["reports"]["summary"]:
            original = proof["reports"]["summary"][tag]
            require(
                original["sites"] == d["sites"]
                and original["changed"] == d["changed"]
                and abs(original["nll"]["combined"] - d["nll"]["mix"]) < 1.0e-10
                and original["matched"]["combined"] == d["matched"]["mix_raw"],
                "mismatch with 41724",
            )
        groups[tag] = dict(detail=d, concentration=concentration(x, mask))
        print(tag, d["sites"], d["nll"], flush=True)
    return dict(groups=groups, reciprocal=reciprocal(x, p))


if __name__ == "__main__":
    code = [digest(__file__), digest(source.__file__)]
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(3, grant())) as pool,
        threadpool_limits(limits=1),
    ):
        result = run(pool)
    require(code == [digest(__file__), digest(source.__file__)], "source changed")
    events.archive.publish(
        events.ROOT / "breadth.json",
        scope,
        code=code,
        parent=PIN,
        allow_protected_comparison=False,
        reports=result,
        **source.inputs.POLICY,
    )
