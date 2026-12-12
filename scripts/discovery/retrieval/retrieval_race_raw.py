"""One physical read for three production sets of scores, without labels or admission."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_bank_io, observed_issue, panel_ancestry, refit_model
from scripts.discovery import retrieval_production_issue as control
from scripts.discovery import retrieval_race_production as train
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = train.ROOT / "issue"
routing = control.routing
old = control.old
ROLES = routing.ROLES
ARMS = ("free", *train.ARMS)


def contract(fit):
    doc = read_receipt(train.FIT / "receipt.json", fit)
    require(doc["contract"] == train.contract(), "changed fit")
    return dict(
        schema="casmi.production.race.raw.v1",
        fit=fit,
        free=train.FREE,
        baseline=old._contract(train.free.old.PIN),
        producer=digest(__file__),
        receiver=digest(control.__file__),
        arms=list(ARMS),
        **train.bank.source.POLICY,
    )


def publish(outputs, report):
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp)
        files = {}
        for key, out in outputs.items():
            for kind, tensor in (("query", out.query), ("native", out.prices)):
                name = f"{key}_{kind}.f32"
                path = stage / name
                h = hashlib.sha256()
                with path.open("xb", buffering=0) as f:
                    for block in tensor.flatten().split(1 << 23):
                        data = block.cpu().numpy()
                        h.update(data)
                        require(f.write(data) == data.nbytes, "short frame")
                path.chmod(0o400)
                files[name] = dict(sha256=h.hexdigest(), shape=list(tensor.shape))
        (stage / "receipt.json").write_bytes(panel_ancestry._encode(dict(report, files=files)))
        stage.rename(ROOT)
    return digest(ROOT / "receipt.json")


def load_full(role, fit, pin, kind="native"):
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(
        role in ROLES
        and kind in ("native", "query")
        and doc["contract"] == contract(fit)
        and doc["stream"]["packed"] == old.UNION
        and doc["stream"]["rows"] == old.COUNT,
        "untrusted release",
    )
    bank, layout, _ = routing.inputs(role)
    require(observed_issue.binding(role, bank, layout) == doc["axes"][role], "changed observations")
    shape = (len(bank.ids), 10240) if kind == "query" else (int(layout.offsets[-1]),)
    prices = {}
    for arm in ARMS:
        key = f"{role}_{arm}"
        name = f"{key}_{kind}.f32"
        info = doc["files"][name]
        path = ROOT / name
        check = doc["checks"][key]
        before = panel_ancestry._identity(path)
        require(
            list(shape) == info["shape"]
            and before[2] == 4 * np.prod(shape)
            and not path.stat().st_mode & 0o222
            and digest(path) == info["sha256"]
            and before == panel_ancestry._identity(path)
            and check["positions"] == layout.offsets[-1]
            and check["verified"] > 0,
            "changed prices",
        )
        prices[arm] = np.memmap(path, mode="r", dtype="<f4", shape=shape)
    return bank, layout, prices, doc


def compact_query(queries):
    fixed = [x[:, :9216] for x in queries]
    learned = [x[:, 9216:] for x in queries]
    return torch.cat([sum(fixed), *learned], dim=1) / len(queries)


def compact_candidate(codes):
    require(all(torch.equal(codes[0][:, :9216], x[:, :9216]) for x in codes[1:]), "different fixed parts")
    return torch.cat([codes[0][:, :9216], *(x[:, 9216:] for x in codes)], dim=1)


@torch.inference_mode()
def run(fit, profile):
    require(not ROOT.exists(), "occupied")
    started = perf_counter()
    refit_model.configure()
    with usage.Scope() as scope:
        proof = contract(fit)
        sources = {r: routing.inputs(r) for r in ROLES}
        stream = routing.prepare(sources)
        require(stream.proof["rows"] == old.COUNT and stream.proof["packed"] == old.UNION, "wrong inventory")
        models = {"free": train.free.load(train.FREE), **{arm: train.load(arm, fit) for arm in train.ARMS}}
        outputs = {
            f"{role}_{arm}": control.Receiver(stream.plans[role], *sources[role][:2], model)
            for role in ROLES
            for arm, model in models.items()
        }
        shifts = torch.arange(7, -1, -1, device="cuda").byte()
        reader = observed_issue.Retiring(observed_bank_io.Stream(stream, stream), stream.bits)
        windows = []
        errors = []
        print("Ready", perf_counter() - started, flush=True)
        for start, stop in old.windows(stream, profile):
            for out in outputs.values():
                out.cursor = None
            torch.cuda.synchronize()
            then = perf_counter()
            cursor = start
            for a, b, tasks, packed in reader.read(start, stop):
                require(
                    a == cursor and b - a == len(packed) and tasks is stream.copies[a // old.TILE],
                    "wrong tile",
                )
                cursor = b
                bits = old.refit.unpack(packed, shifts).float()
                verify = a == start or (a // old.TILE) % 512 == 0
                if verify:
                    codes = []
                for arm, model in models.items():
                    code = model.candidate(bits)
                    if verify:
                        codes.append(code)
                    for part in tasks:
                        outputs[f"{part.role}_{arm}"].push(part, code, packed, model, shifts, profile)
                if verify:
                    qs = [outputs[f"{tasks[0].role}_{arm}"].query[:32] for arm in ARMS]
                    ref = sum(q @ c.T for q, c in zip(qs, codes, strict=True)) / len(qs)
                    compact = compact_query(qs) @ compact_candidate(codes).T
                    errors.append(float((compact - ref).abs().max()))
                    del codes
                if not profile and (a // old.TILE + 1) % 1024 == 0:
                    print("Streamed", b, "of", stop, perf_counter() - then, flush=True)
            torch.cuda.synchronize()
            require(cursor == stop, "partial window")
            windows.append(dict(start=start, stop=stop, seconds=perf_counter() - then))
        checks = {key: out.check(profile) for key, out in outputs.items()}
        print("Sweep", windows, checks, "factor", max(errors), flush=True)
        require(proof == contract(fit), "changed sources")
        if not profile:
            axes = {r: observed_issue.binding(r, *sources[r][:2]) for r in ROLES}
            pin = publish(
                outputs,
                dict(
                    contract=proof,
                    axes=axes,
                    checks=checks,
                    stream=stream.proof,
                    windows=windows,
                    errors=errors,
                ),
            )
            print("Issue", pin, flush=True)
    print(
        "Elapsed",
        perf_counter() - started,
        torch.cuda.max_memory_reserved() / 2**30,
        usage.process(),
        scope.report(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("profile", "issue"))
    p.add_argument("--fit", required=True)
    args = p.parse_args()
    run(args.fit, args.command == "profile")
