"""Issue balanced C on separately authenticated development and visible-only exposures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import analog_memory_portable_plan as plan
from scripts.discovery import observed_writer_c as writer
from scripts.discovery import observed_writer_query as query
from scripts.discovery import observed_writer_release
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest, sha

ROOT = Path("data/tmp/discovery_portable_c_20261212")
BANK = Path("data/tmp/discovery_analog_portable_20261212")
PIN = "a5b92d04c7edc38a910f7e21e265df4e1e240b51201f282f33c1c803880c83fd"
CAPS = "331cde944c6035f7636ecc7ec00f152b6ba9d4da609a740a3d405a7a21cc387d"


def save(path, **data):
    with path.open("xb") as f:
        np.savez(f, **data)
    return digest(path)


def inputs(role):
    from scripts.discovery import observed_early_rank
    from scripts.discovery import observed_product_gate as gate

    if role in query.DEV:
        from scripts.discovery import deployment_inverse_issue, deployment_regate_issue

        regate = json.loads(verified(deployment_regate_issue.ROOT / "receipt.json", query.GATE))
        pins = regate["binding"]
        bank, layout, z, _ = deployment_inverse_issue.load(role, pins["inverse"], pins["upstream"])
        native = z["balanced"][:1]
        sweep = deployment_regate_issue.IssuingSweep()
        # Reuse the complete signed late prefix. Its gate is the native evidence order.
        path = deployment_regate_issue.ROOT / (role + "_balanced.npz")
        record = regate["reports"][role]
        require(
            digest(path) == record["models"]["balanced"]["sha256"] and sha(bank.ids) == record["owners"],
            "wrong evidence release",
        )
        j = pins["orders"].index("evidence")
        with np.load(path, allow_pickle=False) as f:
            sid, groups, positions, raw, evidence = [
                f[k][j] for k in ("sid", "groups", "positions", "native", "scores")
            ]
        valid = sid >= 0
        require(np.array_equal(raw[valid], native[0, positions[valid]]), "different native positions")
        graph = sweep.read(role)
        scores = np.zeros_like(evidence)
        scores[valid] = (
            raw[valid].astype(float) * sweep.coeffs["joint"]
            + (evidence[valid] - raw[valid])
            + sweep.public[sid[valid]]
            + graph[positions[valid]]
        )
        menu = SimpleNamespace(sid=sid, groups=groups, scores=scores)
    else:
        require(role == "test", "unknown input")
        bank = gate.observed_bank.open_bank(role, gate.observed_issue_release.PINS[role][0])
        layout = gate.observed_issue.Layout(bank)
        doc = gate.observed_product_inputs.receipt(query.VISIBLE)
        native = np.load(
            gate.observed_product_inputs.file(doc, "native.npy"), mmap_mode="r", allow_pickle=False
        )
        cert = gate.observed_bundle.Certificates(
            gate.observed_geometry_isolated.CATALOGUE / "identity", gate.observed_early_issue.PINS["identity"]
        )
        arrays, _ = observed_early_rank.order(
            bank,
            layout,
            native,
            gate.prior(role),
            gate.prior("public"),
            float(gate.observed_early_table.load_weights()[0]),
            cert,
            cert.resolve,
            arms=("late",),
        )
        menu = SimpleNamespace(**{k: v[0] for k, v in arrays.items()})
    return SimpleNamespace(ids=bank.ids, routes=bank.search.routes, z=native[0], layout=layout, menu=menu)


def prepare(root, role, pin):
    source = inputs(role)
    x = writer.prepare(source)
    cfg = dict(
        requests=save(root / "requests.npz", **vars(x)),
        owners=sha(source.ids),
        count=len(x.owner),
        seeds=int((x.seed >= 0).sum()),
    )
    if role == "test":
        lex = plan.bank.fragments(BANK / "completion", PIN)
        p = plan.plan(lex, query.observed_search.catalogue(), [source])
        cfg["plan"] = save(root / "plan.npz", **vars(p))
    return cfg


def read(root, step, role, pin):
    doc = json.loads(verified(root / (step + ".json"), pin))
    require(doc["role"] == role and doc["bank"] == PIN, "changed authority")
    return doc


def load(path, pin):
    require(digest(path) == pin, "changed " + str(path))
    with np.load(path, allow_pickle=False) as f:
        return SimpleNamespace(**dict(f))


def caps(root, role, pin):
    import torch

    require(role == "test", "development caps already exist")
    source = read(root, "prepare", role, pin)
    p = load(root / "plan.npz", source["plan"])
    with query.reader(query.TEST) as scorer:
        require(scorer.proof["reports"][role]["owners"] == source["owners"], "changed owner axis")
        vals = plan.project(BANK / "completion", PIN, p, scorer)
    with (root / "caps.npy").open("xb") as f:
        np.save(f, vals, allow_pickle=False)
    return dict(
        caps=digest(root / "caps.npy"), size=len(vals), reserved=torch.cuda.max_memory_reserved() / 2**30
    )


def main():
    from scripts.discovery.observed_writer_c_build import build
    from scripts.discovery.observed_writer_c_rank import rank
    from scripts.discovery.observed_writer_c_score import score

    actions = {"prepare": prepare, "caps": caps, "build": build, "score": score, "rank": rank}
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=(*query.DEV, *query.TEST))
    parser.add_argument("step", choices=actions)
    parser.add_argument("--pin")
    args = parser.parse_args()
    role = args.role
    root = ROOT / role
    root.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    with usage.Scope() as scope:
        report = actions[args.step](root, role, args.pin)
    report.update(
        role=role,
        upstream=args.pin,
        bank=PIN,
        program=digest(__file__),
        writer=digest(writer.__file__),
        query=observed_writer_release.PINS[query.TEST if role == "test" else query.DEV],
        elapsed=perf_counter() - start,
        usage=usage.process(),
        scope=scope.report(),
    )
    target = root / (args.step + ".json")
    with target.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(target), report, flush=True)


if __name__ == "__main__":
    main()
