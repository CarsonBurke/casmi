"""Compare fixed peak support under two exposed searches on the same acquisitions."""

from __future__ import annotations

import json
import mmap
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_cleavage_peer_shift_20261212")
HISTORY_GRADE = "7aa20a52b92807a934b9ec3671210643d80a713060f4761295d639c3a296b781"
PRODUCT_GRADE = "a128b3e39e4dcc54e88e700830df707fb40d2d5983d7c20f9ad0b00cffecc91e"
SIZE = 20
WIDTH = 96
METRICS = ("rare", "common", "unique", "rare_repeated", "unique_repeated")


@njit(cache=True)
def support(size, hits, draw, probe, repeat):
    """Convolve independent hypergeometrics for each ion. Dependence among ions
    is immaterial for the expected count, by linearity of expectation.
    """
    n, g, p = hits.shape
    out = np.zeros((n, len(METRICS)))
    cap = 128
    c = np.zeros((cap + 1, cap + 1))
    for i in range(cap + 1):
        c[i, 0] = 1.0
        for j in range(1, i + 1):
            c[i, j] = c[i - 1, j - 1] + c[i - 1, j]
    a = np.empty(cap + 1)
    b = np.empty(cap + 1)
    for i in range(n):
        total = draw[i].sum()
        if total > cap or size[i].sum() > cap:
            raise ValueError("unexpected width")
        for j in range(g):
            if draw[i, j] < 0 or draw[i, j] > size[i, j]:
                raise ValueError("invalid draw")
        if total == 0:
            continue
        for k in range(p):
            if not probe[i, k]:
                continue
            a[0] = 1.0
            used = 0
            for j in range(g):
                m, h, r = size[i, j], hits[i, j, k], draw[i, j]
                if h < 0 or h > m:
                    raise ValueError("wrong support")
                if r == 0:
                    continue
                for t in range(used + r + 1):
                    b[t] = 0.0
                for d in range(max(0, r + h - m), min(r, h) + 1):
                    prob = c[h, d] * c[m - h, r - d] / c[m, r]
                    for t in range(used + 1):
                        b[d + t] += prob * a[t]
                used += r
                a, b = b, a
            if abs(a[: used + 1].sum() - 1.0) > 1e-10:
                raise ValueError("probability leak")
            rare = a[: total // 10 + 1].sum()
            out[i, 0] += rare
            out[i, 1] += a[(total + 1) // 2 : total + 1].sum()
            out[i, 2] += a[0]
            if repeat[i, k]:
                out[i, 3] += rare
                out[i, 4] += a[0]
    return out


def occupancy(offsets, hits, shape):
    """Coalesce all supported assignments to a single candidate and measured tuple."""
    require(len(offsets) == np.prod(shape) + 1 and offsets[0] == 0 and offsets[-1] == len(hits), "wrong CSR")
    out = np.zeros((*shape, WIDTH), bool)
    row = np.repeat(np.arange(out.shape[0] * out.shape[1]), np.diff(offsets))
    require(np.all(hits[:, 0] < WIDTH) and np.all(hits[:, 0] >= 0), "wrong peak")
    out.reshape(-1, WIDTH)[row, hits[:, 0]] = True
    return out


def repeats(values):
    mz, scan, adduct = (values[..., j] for j in (0, 5, 6))
    out = np.zeros(mz.shape, bool)
    for a in range(0, len(values), 64):
        sl = slice(a, a + 64)
        mass = mz[sl]
        out[sl] = (
            (np.abs(mass[:, :, None] - mass[:, None, :]) <= np.maximum(0.002, mass[:, :, None] * 5e-6))
            & (scan[sl, :, None] != scan[sl, None, :])
            & (adduct[sl, :, None] == adduct[sl, None, :])
            & (mass[:, None, :] > 0)
            & (mass[:, :, None] > 0)
        ).any(2)
    return out


@dataclass
class Menu:
    target: np.ndarray
    valid: np.ndarray
    covered: np.ndarray
    cuts: np.ndarray
    formula: np.ndarray
    fp: np.ndarray

    def __post_init__(self):
        require(
            self.target.shape == self.valid.shape
            and (self.target.sum(1) <= 1).all()
            and self.covered.shape == (*self.valid.shape, WIDTH)
            and not (self.target & ~self.valid).any()
            and not self.covered[~self.valid].any()
            and np.all(self.fp[self.valid].any(-1)),
            "unmatched menu",
        )
        self.present = self.target.any(1)
        self.at = np.arange(len(self.target)), self.target.argmax(1)
        self.peers = self.valid & ~self.target & self.present[:, None]
        self.equal = self.peers & (self.formula == self.formula[self.at][:, None])
        self.excess = self.cuts - self.cuts[self.at][:, None]
        truth = self.fp[self.at][:, None]
        both = np.bitwise_count(self.fp & truth).sum(-1)
        either = np.bitwise_count(self.fp | truth).sum(-1)
        self.sim = both / np.maximum(1, either)

    def partition(self, group, *, match):
        bins = np.digitize(self.sim, [0.4, 0.6, 0.8])
        parts = [group & (bins == j) for j in range(4)] if match else [group]
        sizes = np.stack([m.sum(1) for m in parts], axis=1)
        hits = np.stack([np.einsum("ij,ijp->ip", m, self.covered, dtype=np.int64) for m in parts], axis=1)
        require(np.array_equal(sizes.sum(1), group.sum(1)), "wrong chemistry bins")
        return sizes, hits


def signed(path, sha):
    require(
        not path.is_symlink() and path.resolve() == path.absolute() and data.digest(path) == sha,
        "wrong source",
    )
    return path


def product_layer(module, pin, raw):
    """Scope the overlay read to the requested history axis. Its dictionary
    is shared across releases and stores only physical drawing features.
    """
    root = module.ROOT / "inputs"
    proof = json.loads(signed(root / "receipt.json", pin).read_bytes())
    require(proof["binding"] == module.proof(), "wrong physical source")
    info = proof["reports"]["history"]
    with np.load(signed(root / "drawing.npz", proof["drawing"]["sha256"]), allow_pickle=False) as drawing:
        sid, cuts = drawing["sid"], np.diff(drawing["cut_off"])
    with np.load(signed(root / "history.npz", info["sha256"]), allow_pickle=False) as layer:
        v = SimpleNamespace(
            **{k: layer[k] for k in ("position", "index", "owner", "hit_off", "hits", "isotope")},
            source=SimpleNamespace(index=layer[raw]),
            sid=sid,
            lengths=cuts,
        )
        prior = layer["prior"]
    require(len(v.hits) == info["events"], "wrong product exposure")
    return v, prior, info


def products():
    from scripts.discovery import observed_physical_resolve as resolver

    first = resolver.initial.load("history")
    p = resolver.products
    extra, prev, base = product_layer(resolver.ext, p.EXTENDED, "raw")
    new, added, receipt = product_layer(p, resolver.PIN, "index_raw")
    layers = (first, extra, new)
    take = resolver.addresses(layers, (prev, added))["products"]
    source = first.source
    gate = p.gate
    proof = json.loads(signed(gate.ROOT / "receipt.json", p.PRODUCTS).read_bytes())
    info = proof["roles"]["history"]
    require(
        proof["binding"] == gate.binding()
        and info["owners"] == data.sha(source.owners) == base["owners"] == receipt["owners"],
        "owner axis changed",
    )
    with np.load(signed(gate.ROOT / "history.npz", info["checksum"]), allow_pickle=False) as z:
        j = gate.ARMS.index("products")
        sid, formula = z["sid"][j], z["groups"][j]
    valid = take >= 0
    rows = take[valid]
    old_ids = np.concatenate([v.sid[v.index].ravel() for v in layers])
    positions = np.concatenate([v.position.ravel() for v in layers])
    require(
        np.array_equal(valid, sid >= 0)
        and np.array_equal(old_ids[rows], sid[valid])
        and np.array_equal(positions[rows] // sid.shape[1], np.nonzero(valid)[0])
        and data.sha(sid) == receipt["menu"],
        "crossed physical assignments",
    )
    off, hits, isotope = resolver.gather(take.ravel(), layers)
    require(len(hits) == 1323642 and len(isotope) == len(hits), "unexpected products")
    covered = occupancy(off, hits, sid.shape)
    cuts = np.zeros_like(sid, dtype=np.int32)
    cuts[valid] = np.concatenate(
        [
            lengths[v.index].ravel()
            for v, lengths in zip(layers, (np.diff(source.cut_off), extra.lengths, new.lengths), strict=True)
        ]
    )[rows]
    # The 90M-row dictionary is read only for these 108k physical slots.
    fp = np.load("data/e2s/isomers/fp.npy", mmap_mode="r", allow_pickle=False)
    require(fp.dtype == np.uint64 and fp.shape == (90821723, 32), "wrong fingerprint inventory")
    fp._mmap.madvise(mmap.MADV_RANDOM)
    packed = np.zeros((*sid.shape, 32), np.uint64)
    ids, back = np.unique(sid[valid], return_inverse=True)
    packed[valid] = fp[ids][back]
    return SimpleNamespace(
        sid=sid,
        formula=formula,
        cuts=cuts,
        valid=valid,
        covered=covered,
        fp=packed,
        owners=source.owners,
        raw=source.values,
    )


def paired():
    import polars as pl

    from scripts.discovery import cleavage_opportunity_grade as judge
    from scripts.discovery import ion_bridge_live as bridge
    from scripts.discovery import observed_physical_products as product

    new = products()
    first = bridge.load()
    verify = signed(product.ROOT / "history_grade.json", PRODUCT_GRADE)
    report = json.loads(verify.read_bytes())
    ref = judge.opp.ROOT / "grade" / "historical" / "report.json"
    prior = json.loads(signed(ref, HISTORY_GRADE).read_bytes())
    require(
        prior["issue"] == judge.PINS["historical"] and report["owners"] == data.sha(new.owners),
        "unsigned reports",
    )
    _, _, axes = judge.opp.read("historical", judge.PINS["historical"])
    old = judge.audit.attach("historical")
    history = bridge.live.load(bridge.HISTORY)
    index = history.selected()
    physical = bridge.live.inverse_live_issue.load()["pooled"]
    require(
        np.array_equal(physical.owner, history.owner)
        and np.array_equal(index >= 0, old.valid)
        and np.array_equal(old.keys, history.keys[index]),
        "historical evidence drift",
    )
    raw = physical.bits[physical.drawing[index], :256].copy().view(np.uint64)
    t = judge.audit.live.population(judge.audit.live.inputs.source.base.DATA).sort("uid")
    xpos = {j: i for i, j in enumerate(new.owners)}
    order = np.array([xpos[k] for k in t["id"]])
    require(
        len(xpos) == len(order) == len(np.unique(order)) == 845
        and np.array_equal(first.values, new.raw[order]),
        "distinct acquisitions",
    )
    path = Path("data/tmp/discovery_observed_anatomy_20261212/fit/history.parquet")
    included = pl.read_parquet(
        signed(path, judge.SUPPORT), columns=["owner", "family", "sid", "np250", "fit_tan"]
    )
    pick = included["owner"].to_numpy()
    target = np.full(len(order), -1, int)
    target[pick] = included["sid"].to_numpy()
    fit = np.full(len(order), np.nan)
    fit[pick] = included["fit_tan"].to_numpy()
    slot = ((target[:, None] == new.sid) & new.valid)[order]
    inv = np.argsort(order)
    require(
        np.array_equal(old.family[inv[pick]], included["family"])
        and np.array_equal(old.masks["np250"][inv[pick]], included["np250"])
        and np.all(old.masks["v13_C1C2"][inv[pick]])
        and slot.sum() == report["details"]["all"]["scores"]["old.paired"]["retained"] == 519,
        "misaligned historical reference",
    )
    a = Menu(
        np.arange(old.valid.shape[1]) == old.target[:, None],
        old.valid,
        occupancy(first.hit_off, first.hits, old.valid.shape),
        np.diff(first.cut_off)[first.index].astype(np.int32),
        old.formulas,
        raw,
    )
    b = Menu(slot, new.valid[order], new.covered[order], new.cuts[order], new.formula[order], new.fp[order])
    rep = repeats(first.values)
    count = dict(zip(judge.opp.COUNTS, axes, strict=True))
    require(
        np.array_equal(a.covered.sum(-1), count["covered"])
        and np.array_equal((a.covered & rep[:, None, :]).sum(-1), count["repeated"])
        and np.array_equal(a.cuts, count["cuts"]),
        "different original peak counts",
    )
    keep = a.present & b.present
    old_hit, new_hit = a.covered[a.at], b.covered[b.at]
    same_fp = (a.fp[a.at] == b.fp[b.at]).all(1)
    same_hit = (old_hit == new_hit).all(1)
    controls = {
        k: v for k, v in old.masks.items() if k in ("all", "np250", "v13_C2_np", "v13_C2_nonnp", "e180")
    }
    controls.update(
        matched_target=same_hit & same_fp,
        fp=same_fp,
        different_fp=~same_fp,
        altered_hit=~same_hit,
        fit_far=fit[order] < 0.4,
        fit_other=fit[order] >= 0.4,
        same_cuts=a.cuts[a.at] == b.cuts[b.at],
    )
    proof = dict(
        owners=len(a.target),
        old_reached=int(a.present.sum()),
        new_reached=int(b.present.sum()),
        shared=int(keep.sum()),
        exact_values=True,
        same_target_fp=int((same_fp & keep).sum()),
        same_target_support=int((same_hit & keep).sum()),
        same_target_cuts=int((controls["same_cuts"] & keep).sum()),
        old_only=int((old_hit & ~new_hit)[keep].sum()),
        new_only=int((new_hit & ~old_hit)[keep].sum()),
        shared_peaks=int((old_hit & new_hit)[keep].sum()),
        observed_fingerprints=data.sha(b.fp),
        old_fingerprints=data.sha(a.fp),
        historical=HISTORY_GRADE,
        products=PRODUCT_GRADE,
        reference=judge.SUPPORT,
    )
    return (a, b), rep, old_hit & new_hit, old.family, {k: v & keep for k, v in controls.items()}, proof


def native(menu, rep):
    """Within each original menu, compare against non-target competitors."""
    size = menu.valid.sum(1)[:, None, None] - 1
    freq = menu.covered.sum(1)[:, None, :]
    r = (freq - 1) * 10 <= size
    common = (freq - 1) * 2 >= size
    features = dict(
        count=menu.covered.sum(-1),
        rare=(menu.covered & r).sum(-1),
        common=(menu.covered & common).sum(-1),
        unique=(menu.covered & (freq == 1)).sum(-1),
        repeats=(menu.covered & rep[:, None, :]).sum(-1),
        rare_repeats=(menu.covered & r & rep[:, None, :]).sum(-1),
        cuts=menu.cuts,
    )
    groups = dict(
        all=menu.peers,
        shared_formula=menu.equal,
        high=menu.peers & (menu.excess >= 5),
        shared_formula_high=menu.equal & (menu.excess >= 5),
    )
    out = {}
    for name, keep in groups.items():
        n = keep.sum(1)

        def means(x, keep=keep, n=n):
            return (x * keep).sum(1) / np.maximum(1, n)

        out[name] = dict(
            n=n,
            sim=means(menu.sim),
            near65=means(menu.sim >= 0.65),
            **{"target_" + k: x[menu.at] for k, x in features.items()},
            **{"rival_" + k: means(x) for k, x in features.items()},
        )
    return out


def means(x, keep):
    return {k: float(v[keep].mean()) for k, v in x.items()}


def overview(menus, rep, masks):
    old, new = (native(m, rep) for m in menus)
    report = {}
    for label, a in old.items():
        b = new[label]
        report[label] = {}
        for name, mask in masks.items():
            keep = mask & (a["n"] > 0) & (b["n"] > 0)
            if keep.any():
                report[label][name] = dict(n=int(keep.sum()), old=means(a, keep), products=means(b, keep))
    return report


def design(menus, label):
    a, b = (m.partition(m.equal if label == "same_formula" else m.peers, match=True) for m in menus)
    # Match the frequency histogram by drawing an equal number in each bin.
    draw = np.minimum(a[0], b[0])

    def total(pair):
        return tuple(x.sum(1, keepdims=True) for x in pair)

    natural = (total(a), total(b))
    shared = np.minimum(natural[0][0], natural[1][0])
    yield "twenty", natural, np.where(shared >= SIZE, SIZE, 0)
    yield "matched", (a, b), draw
    yield "matched_size", natural, draw.sum(1, keepdims=True)


def summaries(family, kinds, delta, use):
    from scripts.discovery import round_grade

    n = int(use.sum())
    out = dict(n=n, families=len(np.unique(family[use])), peers=float(kinds[use].mean()))
    for tag, x in zip(("old", "products"), delta, strict=True):
        out[tag] = dict(zip(METRICS, x[use].mean(0).tolist(), strict=True))
    if out["families"] >= 20:
        point, band = round_grade.intervals(family[use], (delta[1] - delta[0])[use, :, None], draws=8192)
        out["point95"] = dict(zip(METRICS, point[:, 0].tolist(), strict=True))
        out["simultaneous95"] = dict(zip(METRICS, band[:, 0].tolist(), strict=True))
    return out


def trial(menus, probe, repeat, masks, family, start):
    result = {}
    shared = masks["all"]
    for scope in ("all", "same_formula"):
        for label, tables, draw in design(menus, scope):
            kinds = draw.sum(1)
            ok = (kinds >= 5) & shared
            selected = np.flatnonzero(ok)
            values = np.zeros((2, len(ok), len(METRICS)))

            def compute(block, tables=tables, draw=draw, values=values):
                for j, (n, x) in enumerate(tables):
                    values[j, block] = support(n[block], x[block], draw[block], probe[block], repeat[block])

            if not result:
                compute(selected[:32])
                before = perf_counter()
                compute(selected[32:64])
                kernel = perf_counter() - before
                consumed = perf_counter() - start
                print("Measured", consumed, "kernel", kernel, usage.process(), flush=True)
                require(consumed + kernel * len(selected) * 6 / 32 < 34, "cost above projection")
                compute(selected[64:])
            else:
                compute(selected)
            cells = {}
            for name, mask in masks.items():
                use = ok & mask
                if not use.any():
                    continue
                valueset = summaries(family, kinds, values, use)
                valueset["hits"] = float(probe[use].sum(1).mean())
                valueset["repeats"] = float((probe[use] & repeat[use]).sum(1).mean())
                cells[name] = valueset
            result[scope + "_" + label] = cells
    return result


def run(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "already measured")
    start = perf_counter()
    menus, rep, common, family, masks, proof = paired()
    print("Verified", proof, perf_counter() - start, flush=True)
    analyses = trial(menus, common, rep, masks, family, start)
    report = dict(
        inputs=proof,
        raw=overview(menus, rep, masks),
        fixed=analyses,
        grader=data.digest(__file__),
        role="historical",
        allow_promotion=False,
        process=usage.process(),
        scope=scope.report(),
    )
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        d = Path(tmp) / "output"
        d.mkdir()
        (d / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        d.rename(ROOT)
    print("Published", data.digest(ROOT / "report.json"), report["process"], report["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(scope)
