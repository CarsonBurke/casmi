"""One Duplex physical sweep with exact 40174 role tile boundaries."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import deployment_inverse_issue as old
from scripts.discovery import deployment_inverse_layout as routing
from scripts.discovery import observed_bank_io, observed_issue, panel_ancestry, refit_model
from scripts.discovery import retrieval_production as train
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = train.ROOT / "issue"
ROLES = routing.ROLES


def contract(fit):
    doc = read_receipt(train.FIT / "receipt.json", fit)
    require(doc["contract"] == train.contract() and doc["model"]["steps"] == 3336, "changed production fit")
    return dict(
        schema="casmi.production.duplex.raw.v1",
        fit=fit,
        weights=doc["weights"],
        baseline=old._contract(train.old.PIN),
        producer=digest(__file__),
        scheduler=digest(old.__file__),
        arm="duplex",
        output=["native", "query"],
        **train.reference.deployment_menu_input.POLICY,
    )


class Receiver:
    """Scatter only a single native score, sharing catalogue projections between roles."""

    def __init__(self, plan, bank, layout, model):
        self.plan = plan
        self.query = observed_issue.encode(model, bank.search.sparse, layout)
        device = self.query.device
        sizes = [len(x.owners) for _, _, x in plan]
        self.ids = torch.as_tensor(np.concatenate([x.owners for _, _, x in plan]), device=device).split(sizes)
        self.codes = torch.empty((old.TILE, 10240), device=device)
        self.packed = torch.empty((old.TILE, old.observed_bank.WIDTH), device=device, dtype=torch.uint8)
        self.prices = torch.full((int(layout.offsets[-1]),), torch.nan, device=device)
        self.count = self.tiles = self.checked = 0
        self.cursor = None

    def push(self, part, codes, packed, model, shifts, profile):
        j, a, b, count = part.tile, part.src, part.dst, part.count
        lo, hi, span = self.plan[j]
        n = hi - lo
        if self.cursor is None:
            require(profile or j == b == 0, "bad opening slice")
            self.cursor = j, b
            self.partial = b != 0
        require(self.cursor == (j, b) and b + count <= n, "misaligned tile")
        self.cursor = j, b + count
        check = j % 1024 == 0 or j == len(self.plan) - 1
        if not self.partial:
            self.codes[b : b + count].copy_(codes[a : a + count])
            if check:
                self.packed[b : b + count].copy_(packed[a : a + count])
        if b + count != n:
            return
        self.cursor = j + 1, 0
        if self.partial:
            self.partial = False
            return
        q = self.query.index_select(0, self.ids[j])
        z = q @ self.codes[:n].T
        if check:
            original = observed_issue._projection(q, model, self.packed[:n], shifts, True)
            require(torch.equal(z, original[:, 0]), "native price differs")
            self.checked += 1
        for owner, src, dst, k in span.copies:
            self.prices[dst : dst + k].copy_(z[owner, src : src + k])
            self.count += k
        self.tiles += 1

    def check(self, profile):
        require(
            self.checked
            and self.count > 0
            and (profile or (self.tiles == len(self.plan) and self.count == len(self.prices))),
            "incomplete issue",
        )
        finite = sum(torch.isfinite(z).sum(dtype=torch.int32) for z in self.prices.split(1 << 22))
        require(int(finite) == self.count, "wrong number of finite scores")
        return dict(positions=self.count, tiles=self.tiles, verified=self.checked)


def publish(outputs, report):
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp)
        files = {}
        for role, out in outputs.items():
            for kind, tensor in (("query", out.query), ("native", out.prices)):
                key = f"{role}_{kind}.f32"
                path = stage / key
                h = hashlib.sha256()
                with path.open("xb", buffering=0) as f:
                    for block in tensor.flatten().split(1 << 23):
                        data = block.cpu().numpy()
                        h.update(data)
                        require(f.write(data) == data.nbytes, "short raw write")
                path.chmod(0o400)
                files[key] = dict(sha256=h.hexdigest(), shape=list(tensor.shape))
        (stage / "receipt.json").write_bytes(panel_ancestry._encode(dict(report, files=files)))
        stage.rename(ROOT)
    return digest(ROOT / "receipt.json")


def receipt(role, fit_sha, issue_sha):
    require(role in ROLES, "unregistered population")
    doc = read_receipt(ROOT / "receipt.json", issue_sha)
    proof = doc["checks"][role]
    require(
        doc["contract"] == contract(fit_sha)
        and doc["stream"]["packed"] == old.UNION
        and doc["stream"]["rows"] == old.COUNT
        and proof["positions"] == routing.EXPECTED[role][2]
        and proof["verified"] > 0,
        "untrusted raw release",
    )
    return doc


def read(doc, role, kind):
    key = f"{role}_{kind}.f32"
    path = ROOT / key
    proof = doc["files"][key]
    shape = (routing.EXPECTED[role][0], 10240) if kind == "query" else (routing.EXPECTED[role][2],)
    before = panel_ancestry._identity(path)
    require(
        list(shape) == proof["shape"]
        and before[2] == 4 * np.prod(shape)
        and not path.stat().st_mode & 0o222
        and digest(path) == proof["sha256"]
        and before == panel_ancestry._identity(path),
        "changed raw data",
    )
    return np.memmap(path, mode="r", dtype="<f4", shape=shape)


def load_full(role, fit_sha, issue_sha):
    doc = receipt(role, fit_sha, issue_sha)
    bank, layout, _ = routing.inputs(role)
    require(doc["axes"][role] == observed_issue.binding(role, bank, layout), "wrong owner or catalogue order")
    return bank, layout, read(doc, role, "native"), doc


def load(role, fit_sha, issue_sha):
    return read(receipt(role, fit_sha, issue_sha), role, "native")


def queries(role, fit_sha, issue_sha):
    return read(receipt(role, fit_sha, issue_sha), role, "query")


@torch.inference_mode()
def run(fit, profile):
    require(not ROOT.exists(), "already issued")
    started = perf_counter()
    refit_model.configure()
    with usage.Scope() as scope:
        proof = contract(fit)
        sources = {r: routing.inputs(r) for r in ROLES}
        stream = routing.prepare(sources)
        require(
            stream.proof["rows"] == old.COUNT and stream.proof["packed"] == old.UNION, "wrong inventory order"
        )
        print("Ready", perf_counter() - started, flush=True)
        model = train.load(fit)
        outputs = {r: Receiver(stream.plans[r], *sources[r][:2], model) for r in ROLES}
        shifts = torch.arange(7, -1, -1, device=model.mass.device).byte()
        reader = observed_issue.Retiring(observed_bank_io.Stream(stream, stream), stream.bits)
        windows = []
        for start, stop in old.windows(stream, profile):
            for out in outputs.values():
                out.cursor = None
            torch.cuda.synchronize()
            then = perf_counter()
            cursor = start
            for a, b, tasks, packed in reader.read(start, stop):
                require(
                    a == cursor and b - a == len(packed) and tasks is stream.copies[a // old.TILE],
                    "wrong physical slice",
                )
                cursor = b
                codes = model.candidate(old.refit.unpack(packed, shifts).float())
                for part in tasks:
                    outputs[part.role].push(part, codes, packed, model, shifts, profile)
                if not profile and (a // old.TILE + 1) % 1024 == 0:
                    print("Streamed", b, "of", stop, perf_counter() - then, flush=True)
            torch.cuda.synchronize()
            require(cursor == stop, "partial window")
            windows.append(dict(start=start, stop=stop, seconds=perf_counter() - then))
        checks = {r: out.check(profile) for r, out in outputs.items()}
        print("Sweep", windows, checks, flush=True)
        require(proof == contract(fit), "changed sources")
        if not profile:
            axes = {r: observed_issue.binding(r, *sources[r][:2]) for r in ROLES}
            pin = publish(
                outputs, dict(contract=proof, axes=axes, checks=checks, stream=stream.proof, windows=windows)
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
