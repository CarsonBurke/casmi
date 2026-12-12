"""Authenticated TRAIN receiver inference on fixed per-owner graph menus."""

import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_issue as issue
from scripts.discovery import inverse_writer_score as base
from scripts.discovery import panel_nested, refit_spectra, round_models
from scripts.discovery import round_grade_issue as ensemble
from scripts.discovery.frontier_real import require

ROOT = wide.ROOT
SUPPORT = "5271681c63462eeaa84667225a1679cfd046810e70f5c5eab1c9837068e8e805"
FIT = "f2e57ab3a99f574c999d040202f4f24ec4ec59856cbc379d9ad6662c152a9109"


def support():
    raw = (ROOT / "release.json").read_bytes()
    require(grammar.sha(raw) == SUPPORT, "untrusted graph support")
    meta = json.loads(raw)
    file = ROOT / "menus.npz"
    require(
        meta["role"] == wide.ROLE
        and meta["code"] == grammar.digest(issue.__file__)
        and meta["menu"] == grammar.digest(file)
        and meta["oracle_inventory"] is True
        and meta["allow_promotion"] is False,
        "changed support",
    )
    with np.load(file, allow_pickle=False) as f:
        data = dict(f)
    require(np.array_equal(wide.load()["owners"], data["owners"]), "changed owners")
    return data, meta


def subset(x, owners):
    ix = np.searchsorted(x.owners, owners)
    require(np.array_equal(x.owners[ix], owners), "wrong observations")
    lengths = np.diff(x.indptr)[ix]
    local = np.arange(lengths.max())[None]
    valid = local < lengths[:, None]
    addr = np.where(valid, x.indptr[ix, None] + local, 0)
    idx = torch.tensor(np.where(valid, x.indices[addr], x.width), device="cuda", dtype=torch.long)
    val = torch.tensor(np.where(valid, x.values[addr], 0), device="cuda", dtype=torch.bfloat16)
    return idx, val.float()


def observations(plan, models, owners):
    x = refit_spectra.load().for_fit(plan.rows(0))
    plain = ensemble._observations(x, x)
    tables = {}
    output = []
    for name, model in models.items():
        smooth = name in round_models.SMOOTH
        if smooth not in tables:
            observations = round_models.receiver(name, plain).spectra
            require(
                observations.sha256 == ensemble.continuous_spectra.RECEIVER if smooth else observations is x,
                "inconsistent observations",
            )
            tables[smooth] = subset(observations, owners)
        q = model.spectrum(*tables[smooth], kernel=ensemble.base.KERNEL)[0]
        output.append(torch.cat([q, q.mean(0, keepdim=True)], dim=0))
    return torch.stack(output)


def addresses(data):
    g, off, ptr = data["group"], data["off"], data["ptr"]
    length = np.diff(off)[g]
    base = np.r_[0, np.cumsum(length)]
    counts = np.diff(ptr)
    local = data["slots"] - np.repeat(off[g], counts)
    require(
        ptr[0] == 0 and ptr[-1] == len(local) and np.all((local >= 0) & (local < np.repeat(length, counts))),
        "cross-formula addresses",
    )
    sel = local + np.repeat(base[:-1], counts)
    require((np.diff(sel) > 0).all(), "duplicated physical slot")
    return sel


@torch.inference_mode()
def run():
    before = perf_counter()
    data, meta = support()
    selected = addresses(data)
    plan = panel_nested.Plan()
    models = ensemble.load(plan, FIT)
    require(tuple(models) == ("catalogue", *round_models.ARMS) and ensemble.CONTROL == base.FIT, "wrong arms")
    q = observations(plan, models, data["owners"])
    g, off = data["group"], data["off"]
    path = ROOT / "bits.u8"
    require(
        grammar.digest(path) == meta["projection"]["sha"] and meta["projection"]["count"] == off[-1],
        "changed features",
    )
    matrix = np.memmap(path, dtype=np.uint8, mode="c", shape=(off[-1], base.bits.WIDTH))
    packed = torch.from_numpy(matrix).cuda()
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    prices = torch.full((len(models) + 1, meta["comparisons"]), torch.nan, device="cuda")
    tiles = list(base.windows(g, off, 8192))
    gather = torch.tensor(np.concatenate([np.r_[ids, len(g)] for _, ids, _ in tiles]), device="cuda")
    active = tuple(models.values())
    share = tuple(map(ensemble.can_share, active))
    torch.cuda.synchronize()
    start = perf_counter()
    k = 0
    for sl, ids, slices in tiles:
        end = k + len(ids) + 1
        values = ensemble.compare(q[:, gather[k:end]], active, packed[sl], shifts, share)
        k = end
        for j, (inside, out) in enumerate(slices):
            prices[:-1, out] = values[j, :, inside]
            prices[-1, out] = values[-1, 0, inside]
    scores = prices.cpu().numpy()
    require(np.isfinite(scores).all() and k == len(gather), "missing scores")
    finished = perf_counter()
    output = ROOT / "scores.f32"
    with output.open("xb") as f:
        f.write(np.ascontiguousarray(scores[:, selected]))
    return dict(
        support=SUPPORT,
        fit=FIT,
        control=base.FIT,
        arms=[*models, "mean"],
        slots=len(selected),
        code=grammar.digest(__file__),
        reader=grammar.digest(ensemble.__file__),
        queries=grammar.sha(q.cpu().numpy()),
        prices=grammar.digest(output),
        prepare_s=start - before,
        score_s=finished - start,
        allow_promotion=False,
    )


if __name__ == "__main__":
    base.refit_model.configure()
    with usage.Scope() as scope:
        doc = run()
    doc.update(
        process=usage.process(), scope=scope.report(), reserved_gib=torch.cuda.max_memory_reserved() / 2**30
    )
    grammar.stamp(ROOT / "scores.json", doc)
    print(doc)
