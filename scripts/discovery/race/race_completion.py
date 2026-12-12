"""Reissue rooted completion on the two exposed populations with three exact inverse readers."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import analog_memory_portable_caps as previous
from scripts.discovery import duplex_completion, duplex_donors_acquire
from scripts.discovery import observed_writer_c_graph as graph
from scripts.discovery import observed_writer_c_issue as io
from scripts.discovery import observed_writer_c_rank as ranking
from scripts.discovery import observed_writer_control as control
from scripts.discovery import retrieval_race_gate as gate
from scripts.discovery import retrieval_race_writer as race
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest, sha

ROOT = Path("data/tmp/discovery_race_completion_20261212")
ROLES = io.query.DEV
BASE = {
    "history": "6f8c939607bd3b6c5711c72946d43799ba3c5d848aa473d1db19c0ab928af31c",
    "prospective": "ca15706aabf27be65afa86ad1ff135f94f481b9c027decee6a0a48d9672ce9f2",
}
SCORER = "ea365da4220dde546fc6fc46d3c19ab8be9e3fe6d6b9f4ec190bc1c6f088d722"


def binding():
    return dict(
        bank=io.PIN,
        fit=race.FIT,
        issue=race.ISSUE,
        gates=race.GATES,
        plan=previous.PLAN,
        scorer=SCORER,
        program=digest(__file__),
        writer=digest(io.writer.__file__),
        graph=digest(graph.__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def read(role, step, pin):
    doc = io.read(ROOT / role, step, role, pin)
    require(all(doc[k] == v for k, v in binding().items()), "changed completion source")
    return doc


def prepare(role):
    root = ROOT / role
    pin = race.GATES[role]
    doc = json.loads(verified(gate.ROOT / role / "receipt.json", pin))
    require(
        doc["contract"] == gate.contract(race.FIT, race.ISSUE, role) and not doc["promotion"], "wrong orders"
    )
    bank, layout, prices, _ = race.raw.load_full(role, race.FIT, race.ISSUE)
    # The public gate loader substitutes selection priorities for late.scores.
    # Recover the joint leaders on that same late prefix for the edit grammar.
    data = gate.io.load(gate.ROOT / role / "three.npz", doc["results"]["three"]["payload"])
    j = gate.ORDERS.index("late")
    menu = gate.gate.menu({k: getattr(data, k)[j] for k in gate.gate.FIELDS})
    native = np.add(prices["free"], prices["rank"])
    native += prices["adaptive"]
    native /= 3
    require(
        sha(bank.ids) == doc["owners"]
        and np.array_equal(native[menu.positions[menu.valid]], menu.native[menu.valid]),
        "wrong owner or physical row",
    )
    source = SimpleNamespace(ids=bank.ids, routes=bank.search.routes, layout=layout, z=native, menu=menu)
    req = io.writer.prepare(source)
    prior = gate.previous.load(role, gate.DUPLEX)["late"]
    changed = changed_gate = 0
    active = np.flatnonzero(np.diff(req.ptr))
    for i in active:
        sl = slice(*req.ptr[i : i + 2])
        old = io.writer.seeds(prior.sid[i], prior.groups[i], prior.scores[i], req.group[sl])
        direct = io.writer.seeds(menu.sid[i], menu.groups[i], data.gate[j, i], req.group[sl])
        changed += int(not np.array_equal(old, req.seed[sl]))
        changed_gate += int(not np.array_equal(direct, req.seed[sl]))
    return dict(
        upstream=pin,
        owners=doc["owners"],
        requests=io.save(root / "requests.npz", **vars(req)),
        count=len(req.owner),
        seeds=int((req.seed >= 0).sum()),
        active=len(active),
        changed=changed,
        gate_only_change=changed_gate,
    )


@torch.inference_mode()
def caps():
    reader = race.structure(ROLES)
    p, _ = previous.proof.load(previous.PLAN)
    require(
        len(reader.members) == 3
        and all(
            len(m.query) == p.begin[-1] and torch.any(m.query != 0, dim=1).cpu().numpy()[p.owner].all()
            for m in reader.members
        ),
        "inactive measurement",
    )
    values = np.empty(len(p.addresses), np.float32)
    cursors = p.ptr[:-1].copy()
    start = 0
    t0 = perf_counter()
    for block in io.plan.bank.bits(io.BANK / "completion", io.PIN):
        bits = torch.as_tensor(block, device="cuda")
        first, *others = reader.members
        raw = first.query @ first.embed(bits).T
        for member in others:
            raw.add_(member.query @ member.embed(bits).T)
        # Match the native FP32 division on CPU, only for collected addresses.
        tile = raw.cpu().numpy()
        io.plan.search.collect(values, cursors, p.ptr, p.addresses, tile, start)
        if start == 0:
            print("first cap block", tile.shape, perf_counter() - t0, flush=True)
        start += len(block)
        del tile, raw
    values /= 3
    require(np.array_equal(cursors, p.ptr[1:]) and np.isfinite(values).all(), "different active addresses")
    path = ROOT / "diagnostic/caps.npy"
    with path.open("xb") as f:
        np.save(f, values, allow_pickle=False)
    return dict(
        upstream=race.ISSUE,
        caps=digest(path),
        size=len(values),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def build(role, pin, cap):
    root = ROOT / role
    inputs = read(role, "prepare", pin)
    proof = read("diagnostic", "caps", cap)
    req = io.load(root / "requests.npz", inputs["requests"])
    p, _ = previous.proof.load(previous.PLAN)
    path = ROOT / "diagnostic/caps.npy"
    require(digest(path) == proof["caps"], "changed raw caps")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    lex = io.plan.bank.fragments(io.BANK / "completion", io.PIN)
    inventory = control.inventory(role)
    attempted = 0

    def count(*args):
        nonlocal attempted
        attempted = sum(len(routes) for routes, _, _ in args[-1])

    with (root / "bits.u8").open("xb") as f:
        ledger = graph.build(
            lex,
            req,
            p,
            values,
            inventory,
            grant(),
            lambda data, _: f.write(data),
            start=p.begin[ROLES.index(role)],
            proof=count,
        )
    n = len(ledger.off) - 1
    refused = attempted - int(ledger.mass[:, 2].sum())
    require((root / "bits.u8").stat().st_size == n * 1152 and refused >= 0, "incomplete projection")
    return dict(
        upstream=pin,
        caps=cap,
        physical=n,
        attempted=attempted,
        refused=refused,
        duplicate=int(ledger.duplicate.sum()),
        positions=len(ledger.slots),
        bits=digest(root / "bits.u8"),
        ledger=io.save(root / "ledger.npz", **vars(ledger)),
    )


@torch.inference_mode()
def score(reader, role, pin, start):
    root = ROOT / role
    doc = read(role, "build", pin)
    prep = read(role, "prepare", doc["upstream"])
    req = io.load(root / "requests.npz", prep["requests"])
    require(
        digest(root / "ledger.npz") == doc["ledger"] and digest(root / "bits.u8") == doc["bits"],
        "changed projection",
    )
    with np.load(root / "ledger.npz", allow_pickle=False) as f:
        owner = np.repeat(req.owner + start, np.diff(f["cut"]))
        slots = f["slots"]
    bits = np.memmap(root / "bits.u8", mode="r", dtype="u1", shape=(doc["physical"], 1152))
    t0 = perf_counter()
    native = reader(bits, owner, slots)
    print(role, len(native), perf_counter() - t0, flush=True)
    with (root / "native.npy").open("xb") as f:
        np.save(f, native, allow_pickle=False)
    return dict(
        upstream=pin,
        native=digest(root / "native.npy"),
        positions=len(native),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    ), len(req.ptr) - 1


def rank(role, pin):
    read(role, "score", pin)
    root = ROOT / role
    prep, req, ledger, raw, models = ranking.inputs(root, role, pin)
    menu = io.writer.rank(io.query.observed_search.catalogue(), req, ledger, raw, models)
    require(np.array_equal(np.isfinite(menu.before), menu.index > 0), "missing selection prices")
    base = duplex_completion.ROOT / role
    doc = io.read(base, "rank", role, BASE[role])
    require(doc["owners"] == prep["owners"], "changed control owners")
    old = io.load(base / "proposals.npz", doc["proposals"])
    return dict(
        upstream=pin,
        owners=prep["owners"],
        retained=int(np.count_nonzero(menu.index)),
        unique=len(menu.off) - 1,
        proposals=gate.io.save(root / "proposals.npz", **vars(menu)),
        control=BASE[role],
        changed=duplex_donors_acquire.changes(vars(old), menu),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "caps", "build", "score", "rank"))
    parser.add_argument("role", choices=(*ROLES, "diagnostic"))
    parser.add_argument("pins", nargs="*")
    args = parser.parse_args()
    step, role, pins = args.step, args.role, args.pins
    require(
        (role == "diagnostic") == (step in ("caps", "score"))
        and digest(race.__file__) == SCORER
        and race.raw.ROLES == ROLES
        and race.raw.ARMS == ("free", "rank", "adaptive"),
        "wrong score authority",
    )
    (ROOT / role).mkdir(exist_ok=True, parents=True)
    cfg = binding()
    start = perf_counter()
    with usage.Scope() as scope:
        if step == "score":
            reader = race.structure(ROLES)
            offset = 0
            outputs = {}
            for r, pin in zip(ROLES, pins, strict=True):
                outputs[r], size = score(reader, r, pin, offset)
                offset += size
            require(offset == len(reader.query), "incomplete role sweep")
        elif step == "caps":
            outputs = {role: caps()}
        else:
            outputs = {role: dict(prepare=prepare, build=build, rank=rank)[step](role, *pins)}
    require(cfg == binding(), "source drift")
    for name, doc in outputs.items():
        doc.update(
            cfg, role=name, elapsed=perf_counter() - start, process=usage.process(), scope=scope.report()
        )
        path = ROOT / name / (step + ".json")
        with path.open("x") as f:
            json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        path.chmod(0o400)
        print(digest(path), name, step, doc, flush=True)


if __name__ == "__main__":
    main()
