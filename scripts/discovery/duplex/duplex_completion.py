"""Reissue completion using Duplex projections, with disjoint diagnostic and visible plans."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_writer_c_graph as graph
from scripts.discovery import observed_writer_c_issue as io
from scripts.discovery import observed_writer_c_rank as ranking
from scripts.discovery import observed_writer_control as control
from scripts.discovery import observed_writer_score
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest, sha

ROOT = Path("data/tmp/discovery_duplex_completion_20261212")
VISIBLE = Path("data/tmp/discovery_observed_duplex_20261212/visible/search.npz")
FIT = "ee3aa6a5294897c51b74cb4c816eca518c7ad5d42693435ec8abe81684f3eeeb"


def visible(pin):
    require(digest(VISIBLE) == pin, "different visible projection")
    return np.load(VISIBLE, allow_pickle=False)


def prepare(root, role, pin):
    if role == "test":
        p = io.query.observed_search.load(role, io.query.observed_issue_release.PINS[role][0])
        with visible(pin) as f:
            require(np.array_equal(p.ids, f["ids"]), "different visible axes")
            layout = SimpleNamespace(**{k: f[k] for k in ("offsets", "route_off", "routes", "slot")})
            menu = SimpleNamespace(**{k: f[k] for k in ("sid", "groups", "scores")})
            x = SimpleNamespace(ids=p.ids, routes=p.routes, z=f["z"], layout=layout, menu=menu)
        lex = io.plan.bank.fragments(io.BANK / "completion", io.PIN)
        plan = io.plan.plan(lex, io.query.observed_search.catalogue(), [x])
        extra = dict(plan=io.save(root / "plan.npz", **vars(plan)), issue=pin)
    else:
        from scripts.discovery import duplex_regate as gate
        from scripts.discovery import retrieval_production_issue as source

        doc = json.loads(verified(gate.ROOT / "receipt.json", pin))
        require(doc["fit"] == FIT, "different projection model")
        bank, layout, z, _ = source.load_full(role, FIT, doc["issue"])
        menu = gate.load(role, pin)["late"]
        require(
            sha(bank.ids) == doc["reports"][role]["owners"]
            and np.array_equal(z[menu.positions[menu.valid]], menu.native[menu.valid]),
            "different gate axes",
        )
        x = SimpleNamespace(ids=bank.ids, routes=bank.search.routes, z=z, layout=layout, menu=menu)
        extra = dict(issue=doc["issue"])
    req = io.writer.prepare(x)
    return dict(
        requests=io.save(root / "requests.npz", **vars(req)),
        owners=sha(x.ids),
        count=len(req.owner),
        seeds=int((req.seed >= 0).sum()),
        **extra,
    )


def requests(root, role, pin):
    if role == "test":
        doc = io.read(root, "prepare", role, pin)
        return io.load(root / "plan.npz", doc["plan"]), doc["issue"]
    from scripts.discovery import analog_memory_portable_caps as caps

    plan, _ = caps.proof.load(caps.PLAN)
    return plan, pin


def reader(role, issue):
    from scripts.discovery import observed_issue, retrieval_production
    from scripts.discovery import retrieval_production_issue as source

    torch.set_float32_matmul_precision("highest")
    if role == "test":
        with visible(issue) as f:
            q = f["query"]
    else:
        roles = io.query.DEV if role == "diagnostic" else (role,)
        q = np.concatenate([source.queries(r, FIT, issue) for r in roles])
    return observed_writer_score.Structure(
        retrieval_production.load(FIT), torch.from_numpy(q).cuda(), observed_issue.refit.unpack
    )


@torch.inference_mode()
def caps(root, role, pin):
    require(role in ("diagnostic", "test"), "use joint diagnostic caps")
    plan, issue = requests(root, role, pin)
    scorer = reader(role, issue)
    active = torch.any(scorer.query != 0, dim=1).cpu().numpy()
    require(active[plan.owner].all(), "unmeasured active completion query")
    vals = io.plan.project(io.BANK / "completion", io.PIN, plan, scorer)
    with (root / "caps.npy").open("xb") as f:
        np.save(f, vals, allow_pickle=False)
    return dict(
        issue=issue,
        caps=digest(root / "caps.npy"),
        size=len(vals),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def build(root, role, pin, cap_pin):
    prep = io.read(root, "prepare", role, pin)
    req = io.load(root / "requests.npz", prep["requests"])
    cohort = "test" if role == "test" else "diagnostic"
    target = ROOT / cohort
    prices = io.read(target, "caps", cohort, cap_pin)
    plan, issue = requests(target, cohort, prices["upstream"])
    require(
        issue == prep["issue"] == prices["issue"]
        and prices["fit"] == prep["fit"] == FIT
        and digest(target / "caps.npy") == prices["caps"],
        "changed source or caps",
    )
    values = np.load(target / "caps.npy", mmap_mode="r", allow_pickle=False)
    if role == "test":
        inventory = control.reader.Table.read(
            control.ASSET,
            control.PIN,
            control.observed_search.catalogue(),
            control.reader.exclusions([]),
            control.mount.CATALOGUE / "graph",
            control.GRAPH,
        )
        start = 0
    else:
        inventory = control.inventory(role)
        start = plan.begin[io.query.DEV.index(role)]
    lex = io.plan.bank.fragments(io.BANK / "completion", io.PIN)
    attempted = 0

    def count_direct(_lex, _req, _plan, _prices, _start, _parents, choices):
        nonlocal attempted
        attempted = sum(len(rows) for rows, _, _ in choices)

    with (root / "bits.u8").open("xb") as f:
        ledger = graph.build(
            lex,
            req,
            plan,
            values,
            inventory,
            grant(),
            lambda data, _: f.write(data),
            start=start,
            proof=count_direct,
        )
    n = len(ledger.off) - 1
    refused = attempted - int(ledger.mass[:, 2].sum())
    require(refused >= 0, "duplicated action support")
    require((root / "bits.u8").stat().st_size == n * 1152, "incomplete tiles")
    return dict(
        graph=digest(graph.__file__),
        caps=cap_pin,
        bits=digest(root / "bits.u8"),
        physical=n,
        attempted=attempted,
        refused=refused,
        duplicate=int(ledger.duplicate.sum()),
        positions=len(ledger.slots),
        ledger=io.save(root / "ledger.npz", **vars(ledger)),
    )


@torch.inference_mode()
def score(root, role, pin):
    report = io.read(root, "build", role, pin)
    prep = io.read(root, "prepare", role, report["upstream"])
    req = io.load(root / "requests.npz", prep["requests"])
    require(
        digest(root / "ledger.npz") == report["ledger"]
        and digest(root / "bits.u8") == report["bits"]
        and prep["fit"] == report["fit"] == FIT,
        "different graph release",
    )
    with np.load(root / "ledger.npz", allow_pickle=False) as f:
        owner = np.repeat(req.owner, np.diff(f["cut"]))
        addresses = f["slots"]
    bits = np.memmap(root / "bits.u8", mode="r", dtype="u1", shape=(report["physical"], 1152))
    scorer = reader(role, prep["issue"])
    require(len(scorer.query) + 1 == len(req.ptr), "different query axis")
    native = scorer(bits, owner, addresses)
    with (root / "native.npy").open("xb") as f:
        np.save(f, native, allow_pickle=False)
    return dict(
        native=digest(root / "native.npy"),
        positions=len(native),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def main():
    actions = dict(prepare=prepare, caps=caps, build=build, score=score, rank=ranking.rank)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*io.query.DEV, "diagnostic", "test"))
    parser.add_argument("step", choices=actions)
    parser.add_argument("pin")
    parser.add_argument("--caps")
    args = parser.parse_args()
    require(
        (args.step == "build") == bool(args.caps) and (args.role != "diagnostic" or args.step == "caps"),
        "wrong step",
    )
    root = ROOT / args.role
    root.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with usage.Scope() as scope:
        report = actions[args.step](root, args.role, args.pin, *([args.caps] if args.caps else []))
    report.update(
        role=args.role,
        upstream=args.pin,
        bank=io.PIN,
        fit=FIT,
        program=digest(__file__),
        writer=digest(io.writer.__file__),
        elapsed=perf_counter() - start,
        usage=usage.process(),
        scope=scope.report(),
    )
    path = root / (args.step + ".json")
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report, flush=True)


if __name__ == "__main__":
    main()
