"""Post-grade interventions on the trained local catalogue towers, TRAIN only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from casmi import metric, usage
from scripts.discovery import catalogue_replay as catalogue
from scripts.discovery import (
    fit_projection,
    isomer_support,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    round_fit,
    round_grade_issue,
    round_models,
    weight_pairs,
)
from scripts.discovery import isomer_weights as old
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

FIT = "f2e57ab3a99f574c999d040202f4f24ec4ec59856cbc379d9ad6662c152a9109"
GRADE = "9405efa699d54fcb74957fc16f79668eea98468e4f4fed76fe0bdbee19a5f95f"
BATCH = 128


def load_model(plan):
    root = round_fit.ROOT / "fit"
    doc = old.exchange.prior.entry(root / "fit.json", FIT)
    parent = panel_ancestry.Parent(**doc["parent"])
    decl = round_fit.declaration(root)
    round_grade_issue.check_recipe(doc, fit_projection._binding(), round_models.ARMS)
    require(
        doc["contract"] == round_fit.contract()
        and doc["trainer"] == data.digest(round_fit.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and plan.sha256 == data.PLAN
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["allow_promotion"] is False
        and Path(parent.artifact) == decl["output"] == root / "weights.pt"
        and Path(parent.receipt) == decl["receipt"]
        and not decl["parents"]
        and decl["schedule"] == ("fit",),
        "changed local training contract",
    )
    sha = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == sha, "changed checkpoint")
    states = torch.load(parent.artifact, map_location="cpu", weights_only=True, mmap=True)
    require(tuple(states) == round_models.ARMS, "missing training arm")
    return round_grade_issue.restore({"local": states["local"]}, ("local",), round_models.make, "cpu")[
        "local"
    ]


def anchors():
    root = round_grade_issue.ROOT / "grade"
    record = old.exchange.prior.entry(root / "grade.json", GRADE)
    path = root / "order.i32"
    require(
        record["fit"] == FIT
        and record["catalogue"] == catalogue.RECEIPT_SHA
        and record["answers"] == catalogue.ANSWER_SHA
        and record["allow_promotion"] is False
        and record["arms"] == ["catalogue", *round_models.ARMS]
        and data.digest(path) == record["order"],
        "incorrect rank payload",
    )
    order = np.fromfile(path, dtype="<i4").reshape(record["payload_shapes"]["order"])
    idx = [record["arms"].index(k) for k in ("catalogue", "local", "pair", "views")]
    return order[idx, :, :2].transpose(1, 0, 2).astype(np.int64)


def pick_rivals(first, target):
    """Columns 1–2 check replay. Only columns 3–4 challenge the target."""
    other = first[:, 2:, 0]
    rivals = np.where(other == target[:, None], first[:, 2:, 1], other)
    require((rivals != target[:, None]).all(), "nominee equals the answer")
    return np.column_stack((first[:, :2, 0], rivals))


def win(s, addresses):
    # Deduplicate pair and view nominees. Preserve the judge's tie rule.
    better, tied = metric.place(s[:, 3:], s[:, :1])
    keep = np.column_stack((np.ones(len(s), bool), addresses[:, 3] != addresses[:, 4]))
    return (~(better & keep).any(1)) / (1 + (tied & keep).sum(1))


def pack(spectra, rows):
    """Stage the exact token values and the issuer's BF16 round trip."""
    count = np.diff(spectra.indptr)[rows]
    start = spectra.indptr[rows]
    loc = np.arange(int(count.max()))
    live = loc < count[:, None]
    take = np.where(live, start[:, None] + loc, 0)
    ids = torch.tensor(np.where(live, spectra.indices[take], spectra.width), dtype=torch.long)
    weight = torch.tensor(np.where(live, spectra.values[take], 0.0)).bfloat16().float()
    return ids, weight


def compact(bank, g, physical):
    lo = bank.off[g]
    size = bank.off[g + 1] - lo
    local = physical - bank.rep_start[g, None]
    require((local >= 0).all() and (local < size[:, None]).all(), "answer escaped formula")
    return lo[:, None] + local


@dataclass
class Population:
    a: np.ndarray
    b: np.ndarray
    matched: np.ndarray
    receive: tuple
    train: tuple
    drawings: np.ndarray
    indexed: np.ndarray
    represented: np.ndarray
    original: np.ndarray
    matched_ids: np.ndarray
    fitted: np.ndarray
    rivals: np.ndarray


def roster(plan):
    x, _, _ = data.receiver(plan)
    left, right, tan = weight_pairs.load(x)
    pair = np.stack((left[tan >= 0.65], right[tan >= 0.65]))
    ids, pos = np.unique(pair, return_inverse=True)
    a, b = pos.reshape(2, -1)
    obs, _ = old.exchange.measurements(x.spectra.owners)
    exact = obs.exact[ids]
    matched = (exact[a] >= 0) & (exact[a] == exact[b])
    require((len(ids), len(a), matched.sum()) == (823, 441, 175), "unrecognized sample")
    receive = pack(x.spectra, ids)
    drawings = x.bits[ids]
    bank = catalogue.load()
    require(np.array_equal(x.spectra.owners, bank.owners), "receiver coverage mismatch")
    del x
    target = catalogue.answers(bank)[ids]
    covered = np.flatnonzero(target >= 0)
    group = bank.group[ids]
    width = np.diff(bank.off)[group[covered]]
    covered = covered[width > 1]
    g = group[covered]
    target_address = target[covered] - bank.off[g] + bank.rep_start[g]
    chosen = compact(bank, g, pick_rivals(anchors()[ids[covered]], target_address))
    addresses, inv = np.unique(np.column_stack((target[covered], chosen)), return_inverse=True)
    original = inv.reshape(len(g), 5)
    print("distinct nominees including validation", len(addresses))
    indexed = bank.bits[addresses]
    # Select at most one FIT example and a uniformly indexed, distinct sampled
    # rival per receiver. Compare both target scores to exactly that rival.
    fitting = fit_projection.load()
    pool = isomer_support.load()
    require(
        np.array_equal(pool.owners, fitting.spectra.owners) and np.array_equal(pool.group, fitting.groups),
        "changed fitting bank",
    )
    match = {row.tobytes(): i for i, row in enumerate(pool.formula)}
    gid = np.array([match.get(row.tobytes(), -1) for row in bank.formula[group]])
    candidates = np.flatnonzero((gid >= 0) & (np.diff(pool.off)[gid] > 1) & (target >= 0))
    g = gid[candidates]
    require(np.array_equal(pool.rep_start[g], bank.rep_start[group[candidates]]), "catalogue offsets differ")
    rng = np.random.default_rng(38161)
    sizes = np.bincount(pool.group)
    fit_order = pool.group.argsort(kind="stable")
    pick = fit_order[(sizes.cumsum() - sizes)[g] + rng.integers(sizes[g])]
    rival = rng.integers(pool.off[g], pool.off[g + 1])
    target_physical = target[candidates] - bank.off[group[candidates]] + pool.rep_start[g]
    valid = pool.address[rival] != target_physical
    pick, rival, candidates = pick[valid], rival[valid], candidates[valid]
    require(np.array_equal(pool.group[pick], gid[candidates]), "wrong fitting formula")
    train = pack(fitting.spectra, pick)
    print(
        "support",
        len(ids),
        len(covered),
        len(candidates),
        len(np.unique(pick)),
        len(np.unique(gid[candidates])),
    )
    return Population(
        a,
        b,
        matched,
        receive,
        train,
        drawings,
        indexed,
        covered,
        original,
        candidates,
        fitting.bits[pick],
        pool.bits[rival],
    )


def encode(model, p):
    def bases(packed):
        return torch.cat(
            [
                model.candidate(torch.from_numpy(np.unpackbits(packed[i : i + BATCH], axis=1)).float())
                for i in range(0, len(packed), BATCH)
            ]
        )

    def query(pair):
        return torch.cat(
            [
                model.spectrum(ix, w)[0]
                for ix, w in zip(pair[0].split(BATCH), pair[1].split(BATCH), strict=True)
            ]
        )

    return (query(p.receive), query(p.train)), (
        bases(p.drawings),
        bases(p.fitted),
        bases(p.rivals),
        bases(p.indexed),
    )


def dots(a, b):
    return torch.einsum("ij,ij->i", a, b).numpy().astype(float)


def compare(p, query, structure):
    rq, tq = query
    rs, ts, rival, indexed = structure
    a, b = p.a, p.b
    pair = torch.stack((rq[a], rq[b]))
    delta = rs[a] - rs[b]
    margins = (pair * delta).sum(-1).T.numpy().astype(float)
    w = rq[p.represented]
    slate = np.column_stack([dots(w, indexed[col]) for col in p.original.T])
    v = p.matched_ids
    receive = dots(rq[v], rs[v])
    fit = dots(tq, ts)
    read = np.column_stack(
        (
            fit,
            receive,
            fit - dots(tq, rival),
            receive - dots(rq[v], rival),
            fit - dots(tq, rs[v]),
            receive - dots(rq[v], ts),
        )
    )
    cosine = F.cosine_similarity(rq[a, -256:], rq[b, -256:]).numpy()
    return margins, slate, read, cosine


def summary(p, outputs, reference, check=None):
    m, s, r, c = outputs
    e, h = old.split(m)
    if check is not None:
        # The original winners must dominate the restricted replay.
        drift = s.max(1) - s[:, check]
        require(drift.max() < 1e-4, "stored winner no longer wins")
    native = win(s, p.original)
    base = win(reference[1], p.original)
    y = reference[0]
    changed = (m > 0) != (y > 0)
    return dict(
        close=[int((e > 0).sum()), int((e > abs(h)).sum()), int(changed.sum())],
        matched=[
            int((e[p.matched] > 0).sum()),
            int((e[p.matched] > abs(h[p.matched])).sum()),
            int(changed[p.matched].sum()),
        ],
        cos_matched=round(float(np.median(c[p.matched])), 4),
        challengers=[
            float(native.sum()),
            int((native > base).sum()),
            int((native < base).sum()),
            float((s[:, 0] - s[:, 3:].max(1)).mean()),
        ],
        common=np.round(r.mean(0), 4).tolist(),
        common_versus_fit=np.round(r[:, 2:].mean(0) - reference[2][:, 2:].mean(0), 4).tolist(),
        common_sign=(r[:, 2:] > 0).sum(0).tolist(),
    )


def watch(module, stats):
    def norm(_, args, output):
        stats["norm"] = output

    def correction(_, args, output):
        base = stats.pop("norm")
        ratio = (output - base).norm(dim=-1) / base.norm(dim=-1).clamp_min(1.0e-8)
        stats.setdefault("rows", []).append(ratio)

    return module.norm.register_forward_hook(norm), module.register_forward_hook(correction)


def median(a):
    return np.quantile(a, [0.1, 0.5, 0.9]).round(5).tolist()


@torch.inference_mode()
def assay(model, p):
    qlayer = model.spectral_cross
    slayer = model.structure[0].cross
    originals = [a.gain.clone() for a in (qlayer, slayer)]
    stats = [{}, {}]
    hooks = [h for layer, b in zip((qlayer, slayer), stats, strict=True) for h in watch(layer, b)]
    try:
        q, s = encode(model, p)
    finally:
        for hook in hooks:
            hook.remove()
    ref = compare(p, q, s)
    print("local", summary(p, ref, ref, check=2), flush=True)
    for name, b, g in zip(("spectrum", "structure"), stats, originals, strict=True):
        ratio = torch.cat(b["rows"]).numpy()
        nr, nt = len(q[0]), len(q[1])
        print(
            name,
            "gain",
            median(g.numpy()),
            "receiver",
            median(ratio[:nr]),
            "fit",
            median(ratio[nr : nr + nt]),
        )
    result = {}
    try:
        for amount in (0.0, 0.5):
            for layer, g in zip((qlayer, slayer), originals, strict=True):
                layer.gain.copy_(g * amount)
            qi, si = encode(model, p)
            for name, pair in (("joint", (qi, si)), ("spectrum", (qi, s)), ("structure", (q, si))):
                out = compare(p, *pair)
                print(name, amount, summary(p, out, ref), flush=True)
                result[name, amount] = out
            del qi, si, pair
    finally:
        for layer, g in zip((qlayer, slayer), originals, strict=True):
            layer.gain.copy_(g)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bf = encode(model, p)
    print("bf16", summary(p, compare(p, *bf), ref), flush=True)
    return ref, result


@torch.inference_mode()
def main():
    plan = panel_nested.Plan()
    p = roster(plan)
    baseline, _ = old.checkpoint(plan)
    control = compare(p, *encode(baseline, p))
    del baseline
    local = load_model(plan)
    require(not any(layer.training for layer in local.modules()), "training mode active")
    ref, changes = assay(local, p)
    print("catalogue", summary(p, control, ref, check=1))
    # Paired decomposition of the products. Keep direction by fitting status.
    joint = ref[2] - changes["joint", 0.0][2]
    qeff = (
        (ref[2] - changes["spectrum", 0.0][2]) + (changes["structure", 0.0][2] - changes["joint", 0.0][2])
    ) / 2
    for name, x in (
        ("joint", joint),
        ("spectrum", qeff),
        ("structure", joint - qeff),
        ("local_minus_control", ref[2] - control[2]),
    ):
        print("contribution", name, np.round(x.mean(0), 5).tolist())


if __name__ == "__main__":
    with usage.Scope() as scope:
        main()
    print(usage.process(), scope.report())
