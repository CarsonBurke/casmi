"""Three exact physical scorers share a parent CSR and public donor graph decompression."""

import argparse
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import duplex_donors as baseline
from scripts.discovery import duplex_donors_acquire as compare
from scripts.discovery import observed_writer_w_acquire as acquire
from scripts.discovery import observed_writer_w_issue as io
from scripts.discovery import retrieval_race_writer as source
from scripts.discovery.refit_model_data import digest, require

ROOT = io.ROOT.with_name("discovery_race_donors_20261212")
ROLES = io.audit.ROLES
WRITER = "ea365da4220dde546fc6fc46d3c19ab8be9e3fe6d6b9f4ec190bc1c6f088d722"
CONTROL = "135bd5c5611a4c02174cbfad4b8ca97bc9206de0d6aaa6c31898d77d484188c8"


def signature():
    require(digest(source.__file__) == WRITER and ROLES == source.raw.ROLES, "different ensemble issuer")
    return dict(
        code=digest(__file__),
        scorer=WRITER,
        raw=source.ISSUE,
        fit=source.FIT,
        writer=digest(io.writer.__file__),
        issue=digest(io.__file__),
        project=digest(acquire.__file__),
        control=CONTROL,
        allow_promotion=False,
        allow_evaluation=False,
    )


def scorer():
    model = source.structure("diagnostic")
    owners = []
    start = 0
    for r in ROLES:
        projection = io.observed_search.load(r, io.observed_issue_release.PINS[r][0])
        owners.append(io.routes.digest(projection.ids))
        end = start + len(projection)
        for member in model.members:
            active = member.query[start:end].any(1).cpu().numpy()
            require(np.array_equal(active, projection.observed > 0), "unmeasured projection")
        start = end
    require(all(len(m.query) == start for m in model.members), "mixed panel order")
    return model, dict(owners=owners, query=[io.routes.digest(m.query.cpu().numpy()) for m in model.members])


def prices(asset, plans, model):
    started = perf_counter()
    sid, plan = io.writer.law.spans(plans, io.writer.TILE)
    ptr, q_ptr, owners, src, dst = plan
    q, a, b = [torch.as_tensor(x, device="cuda") for x in (owners, src, dst)]
    total = torch.full((len(src),), float("nan"), device="cuda")
    del plan, src, dst
    ready = perf_counter()
    checked = []
    seen = 0
    for i, packed in enumerate(asset.bits(sid, grant())):
        rows = q[q_ptr[i] : q_ptr[i + 1]]
        sl = slice(ptr[i], ptr[i + 1])
        words = torch.as_tensor(packed, device="cuda")
        accumulator = None
        for m in model.members:
            selected = m.query.index_select(0, rows)
            code = m.embed(words)
            tile = selected @ code.T
            if i % 19 == 0:
                test = a[sl][:: max(1, (sl.stop - sl.start) // 16)]
                direct = (selected[test // len(code)] * code[test % len(code)]).sum(1)
                checked.append(torch.stack((direct, tile.flatten()[test])))
            values = tile.flatten()[a[sl]]
            accumulator = values if accumulator is None else accumulator + values
            del code, tile, selected
        total[b[sl]] = accumulator / len(model.members)
        seen += len(words)
    sample = torch.cat(checked, dim=1)
    result = total.cpu().numpy()
    require(
        seen == len(sid) and np.isfinite(result).all() and torch.allclose(*sample, atol=2e-5, rtol=1e-6),
        "parent error",
    )
    return result, dict(
        parents=len(sid),
        prices=len(result),
        sid=io.routes.digest(sid),
        maximum=float((sample[0] - sample[1]).abs().max()),
        checks=sample.shape[1],
        layout_s=ready - started,
        price_s=perf_counter() - ready,
    )


def price(root, pin):
    require(pin == source.ISSUE, "wrong panel receipt")
    model, proof = scorer()
    asset = io.proof.reader(io.routes.PARENT)
    plans = [io.routes.archived(r) for r in ROLES]
    names = io.prior(io.audit.ROOT / "routes.json", io.ROUTE)["reports"]
    require([names[r]["owners"] for r in ROLES] == proof["owners"], "wrong route axis")
    values, parent = prices(asset, plans, model)
    old = io.prior(
        io.ROOT / "diagnostic/price.json", "a6a71603da86a3384643293d9ae061f24a5a3fe03ceafc622b57e0038817507f"
    )["parent"]
    require(all(old[k] == parent[k] for k in ("sid", "prices", "parents")), "parent support")
    rows = io.writer.select(plans, asset, values)
    return dict(**proof, parent=parent, rows=io.save(root / "rows.npz", **rows))


def geometry(root, pin):
    first = io.prior(root / "price.json", pin)
    require(first["binding"] == signature() and first["upstream"] == source.ISSUE, "foreign nominations")
    return io.geometry(root, ROLES, pin)


def seal(root, pin):
    geometry = io.prior(root / "geometry.json", pin)
    first = io.prior(root / "price.json", geometry["upstream"])
    model, proof = scorer()
    require(
        geometry["binding"] == signature() == first["binding"]
        and first["upstream"] == source.ISSUE
        and first["owners"] == proof["owners"] == geometry["owners"]
        and first["query"] == proof["query"],
        "query drift",
    )
    x = io.load(root / "data.npz", geometry["data"])
    path = root / "bits.u8"
    require(
        digest(path) == geometry["bits"] and path.stat().st_size == len(x["digest"]) * 1152,
        "changed geometry",
    )
    bits = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 1152)
    owner = np.repeat(np.arange(sum(geometry["counts"]), dtype=np.int32), np.diff(x["ptr"]))
    start = perf_counter()
    values = model(bits, owner, x["slots"])
    elapsed = perf_counter() - start
    control = baseline.ROOT / "diagnostic"
    old = io.prior(control / "acquire.json", CONTROL)
    require(old["owners"] == proof["owners"], "wrong baseline")
    reports = {}
    for r, m in zip(ROLES, acquire.project(x, values, geometry["counts"]), strict=True):
        fields = vars(m).copy()
        fields.pop("receipt")
        name = r + ".npz"
        previous = io.load(control / name, old["reports"][r]["sha256"])
        moved = compare.changes(previous, m)
        reports[r] = dict(
            physical=len(m.digest),
            active=int((m.index > 0).sum()),
            supported=int((m.gain > 0).sum()),
            queries=len(m.index),
            sha256=io.save(root / name, **fields),
            changed=moved,
        )
    return dict(
        **proof, reports=reports, price_s=elapsed, issue=source.ISSUE, fit=source.FIT, baseline=CONTROL
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    steps = dict(price=price, geometry=geometry, acquire=seal)
    parser.add_argument("step", choices=steps)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    root = ROOT / "diagnostic"
    root.mkdir(exist_ok=True, parents=True)
    binding = signature()
    with usage.Scope() as scope, torch.inference_mode():
        doc = steps[args.step](root, args.pin)
        if args.step != "geometry":
            doc["reserved"] = torch.cuda.max_memory_reserved() / 2**30
    require(binding == signature(), "changed source")
    doc.update(roles=ROLES, upstream=args.pin, binding=binding, scope=scope.report(), usage=usage.process())
    print(doc, flush=True)
    io.audit.stamp(root / (args.step + ".json"), doc)
