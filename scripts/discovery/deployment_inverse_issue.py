"""One ordered physical projection over both exposed raw diagnostic populations.

The control stays in its original signed release. Each of the two independent
trained arms sees only the packed catalogue and its own spectrum encodings.
The score contractions retain the original role-specific owner and tile axes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import deployment_inverse_layout as routing
from scripts.discovery import (
    observed_bank,
    observed_bank_codec,
    observed_bank_io,
    observed_issue_rank,
    observed_issue_release,
    panel_ancestry,
    refit_model,
    round_grade_issue,
)
from scripts.discovery import observed_issue as old
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_deployment_inverse_20261212/issue")
ARMS = ("mixed", "balanced")
ROLES = routing.ROLES
TILE = routing.TILE
UNION = "458be2f3aa9beb164715bea5fa46fa65a10d0f7c8c3ef5c4c33f71103bffff6d"
COUNT = 65_049_779


def windows(stream, profile):
    """Representative contiguous windows and both terminal role tiles."""
    if not profile:
        return [(0, len(stream.bits))]
    n = len(stream.copies)
    sections = [(t, min(n, t + 32)) for t in (n // 16, n // 2, 7 * n // 8)]
    for role, plan in stream.plans.items():
        final = [
            i
            for i, pieces in enumerate(stream.copies)
            if any(x.role == role and x.tile == len(plan) - 1 for x in pieces)
        ]
        sections.append((final[0], final[-1] + 1))
    merged = []
    for a, b in sorted(sections):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return [(a * TILE, min(len(stream.bits), b * TILE)) for a, b in merged]


def project(models, packed, shifts, scratch):
    """Unpack and normalize the query-independent coordinates once per physical row."""
    bits = refit.unpack(packed, shifts).float()
    fixed = F.normalize(bits)
    out = scratch[:, : len(bits)]
    for model, dest in zip(models, out, strict=True):
        learned = F.normalize(model.structure(bits).float())
        torch.cat((fixed, learned), dim=1, out=dest)
    return out


def prices(query, code, split):
    """Retain the native single contraction rather than summing separately rounded terms."""
    return torch.stack(
        (
            query @ code.T,
            query[:, :split] @ code[:, :split].T,
            query[:, split:] @ code[:, split:].T,
        ),
        dim=1,
    )


class Receiver:
    """Reassemble the original local tile before scoring any of its requested pairs."""

    def __init__(self, plan, size, queries, models, tile=TILE, width=observed_bank.WIDTH):
        self.plan, self.models, self.queries = plan, models, queries
        device = queries[0].device
        ids = torch.as_tensor(np.concatenate([s.owners for _, _, s in plan]), device=device)
        self.owners = ids.split([len(s.owners) for _, _, s in plan])
        count = len(models)
        self.codes = torch.empty((count, tile, queries[0].shape[1]), device=device)
        self.packed = torch.empty((tile, width), device=device, dtype=torch.uint8)
        self.shifts = torch.arange(7, -1, -1, device=device).byte()
        self.z = torch.full((count, 3, size), torch.nan, device=device)
        self.expected = self.validated = self.tiles = 0
        self.compared = []
        self.cursor = None

    def push(self, part, codes, packed, *, profile):
        j, a, b, count = part.tile, part.src, part.dst, part.count
        left, right, span = self.plan[j]
        n = right - left
        if self.cursor is None:
            require(profile or (j == b == 0), "missing opening slice")
            self.cursor = j, b
            self.partial = b != 0
        require(self.cursor == (j, b) and b + count <= n, "missing or repeated role slice")
        self.cursor = j, b + count
        verify = j % 1024 == 0 or j == len(self.plan) - 1
        if not self.partial:
            self.codes[:, b : b + count].copy_(codes[:, a : a + count])
            if verify:
                self.packed[b : b + count].copy_(packed[a : a + count])
        if b + count != n:
            return
        self.cursor = j + 1, 0
        if self.partial:
            self.partial = False
            return
        out = []
        for model, q, code in zip(self.models, self.queries, self.codes, strict=True):
            local = q.index_select(0, self.owners[j])
            z = prices(local, code[:n], self.packed.shape[1] * 8)
            if verify:
                original = old._projection(local, model, self.packed[:n], self.shifts, True)
                require(torch.equal(z, original), "different native projection or summation order")
            out.append(z)
        all_prices = torch.stack(out)
        for owner, src, dst, k in span.copies:
            self.z[:, :, dst : dst + k].copy_(all_prices[:, owner, :, src : src + k])
            self.expected += k
            if profile:
                self.compared.append((dst, k))
        self.tiles += 1
        self.validated += int(verify)

    def finish(self, control, *, profile):
        require(self.validated > 0 and self.expected > 0, "no complete instrumented tiles")
        if profile:
            # Compare every issued score in both clone arms, including the
            # exact original terminal matrix widths. Keep outside timing.
            expected = np.concatenate([control[:, a : a + n] for a, n in self.compared], axis=1)
            got = torch.cat([self.z[:, :, a : a + n] for a, n in self.compared], dim=2).cpu().numpy()
            for row in got:
                require(np.array_equal(row, expected), "control price changed")
            round_grade_issue.stream.release_pages(control)
        else:
            require(self.tiles == len(self.plan) and self.expected == self.z.shape[2], "partial issue")
        checked = torch.zeros_like(self.z[:, :, 0], dtype=torch.int64)
        valid = torch.ones((), dtype=torch.bool, device=self.z.device)
        for part in self.z.split(1 << 22, dim=2):
            checked += torch.isfinite(part).sum(2, dtype=torch.int32)
            valid &= torch.isclose(
                part[:, 0], part[:, 1] + part[:, 2], rtol=1e-6, atol=2e-5, equal_nan=profile
            ).all()
        require((checked == self.expected).all().item() and valid.item(), "missing or inconsistent prices")
        return dict(tiles=self.tiles, verified=self.validated, positions=self.expected)


@torch.inference_mode()
def sweep(stream, sources, models, *, profile):
    require(
        len(models) == len(ARMS)
        and all(
            not model.training
            and model.policy == "catalogue"
            and model.query.out_features == 1024
            and model.mass.device.type == "cuda"
            for model in models
        ),
        "unexpected price model",
    )
    outputs = {}
    for role, (bank, layout, _) in sources.items():
        queries = tuple(old.encode(m, bank.search.sparse, layout) for m in models)
        outputs[role] = Receiver(stream.plans[role], int(layout.offsets[-1]), queries, models)
    device = models[0].mass.device
    scratch = torch.empty_like(outputs[ROLES[0]].codes)
    shifts = torch.arange(7, -1, -1, device=device).byte()
    reader = old.Retiring(observed_bank_io.Stream(stream, stream), stream.bits)
    stats = []
    for start, stop in windows(stream, profile):
        for receiver in outputs.values():
            receiver.cursor = None
        torch.cuda.synchronize()
        then = perf_counter()
        read, cursor = reader.read_seconds, start
        events = []
        for a, b, tasks, packed in reader.read(start, stop):
            require(
                a == cursor and b - a == len(packed) and tasks is stream.copies[a // TILE],
                "misordered union read",
            )
            cursor = b
            measure = (a - start) // TILE % (8 if profile else 128) == 1
            if measure:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
            codes = project(models, packed, shifts, scratch)
            for part in tasks:
                outputs[part.role].push(part, codes, packed, profile=profile)
            if measure:
                end.record()
                events.append((begin, end))
            if not profile and (a // TILE + 1) % 1024 == 0:
                print("Streamed", b, "of", stop, perf_counter() - then, flush=True)
        torch.cuda.synchronize()
        require(cursor == stop, "incomplete physical union")
        stats.append(
            dict(
                start=start,
                stop=stop,
                seconds=perf_counter() - then,
                reads=reader.read_seconds - read,
                sampled_ms=[a.elapsed_time(b) for a, b in events],
            )
        )
        print("Projection", stats[-1], flush=True)
    checks = {role: output.finish(sources[role][2], profile=profile) for role, output in outputs.items()}
    print("Coverage", checks, flush=True)
    return {role: output.z for role, output in outputs.items()}, dict(windows=stats, checks=checks)


def _contract(fit):
    """No production training module is imported for the frozen-clone profile."""
    from scripts.discovery import deployment_inverse_restore as trainer

    return dict(
        schema="casmi.deployment.inverse-diagnostic.v1",
        deployment_only=True,
        allow_evaluation=False,
        allow_promotion=False,
        fit=panel_ancestry._digest(fit),
        producer=data.digest(__file__),
        roles={r: list(observed_issue_release.PINS[r]) for r in ROLES},
        structure=old.rel_issue.STRUCTURE,
        arms=list(ARMS),
        channels=list(old.CHANNELS),
        tile=TILE,
        packed=UNION,
        rows=COUNT,
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                trainer,
                trainer.producer,
                routing,
                observed_issue_rank,
                old,
                observed_bank,
                observed_bank_io,
                observed_bank_codec,
                round_grade_issue,
                refit_model,
                data,
                refit,
                panel_ancestry,
            )
        },
    )


def publish(root, prices_by_role, report):
    require(not root.exists() and root.resolve() == root.absolute(), "existing or aliased release")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix=".prices-") as tmp:
        tmp = Path(tmp)
        files = {}
        for role in ROLES:
            z = prices_by_role[role]
            require(
                tuple(z.shape) == (len(ARMS), 3, routing.EXPECTED[role][2]) and z.dtype == torch.float32,
                "wrong output",
            )
            path = tmp / f"{role}.f32"
            h = hashlib.sha256()
            with path.open("xb", buffering=0) as out:
                for chunk in z.view(-1).split(1 << 24):
                    host = chunk.cpu().numpy()
                    require(out.write(host) == host.nbytes, "short price write")
                    h.update(host)
                os.fsync(out.fileno())
            path.chmod(0o400)
            files[role] = dict(bytes=path.stat().st_size, sha256=h.hexdigest(), shape=list(z.shape))
        receipt = tmp / "receipt.json"
        receipt.write_bytes(panel_ancestry._encode(dict(report, files=files)))
        tmp.rename(root)
    return data.digest(root / "receipt.json")


def _prices(root, role, proof, size):
    path = root / f"{role}.f32"
    identity = panel_ancestry._identity(path)
    shape = (len(ARMS), 3, size)
    require(
        identity[2] == proof["bytes"] == 4 * np.prod(shape)
        and list(shape) == proof["shape"]
        and not path.stat().st_mode & 0o222,
        "different tape shape or writable payload",
    )
    z = np.memmap(path, dtype="<f4", mode="r", shape=shape)
    h = hashlib.sha256()
    for arm in z:
        for row in arm:
            h.update(row)
            round_grade_issue.stream.release_pages(z)
    require(h.hexdigest() == proof["sha256"] and panel_ancestry._identity(path) == identity, "altered prices")
    return z


def load(role, fit_sha, issue_sha):
    """Read one diagnostic role only, with the untouched baseline and both new price tapes."""

    require(role in ROLES, "unauthorized diagnostic inventory")
    from scripts.discovery import deployment_inverse_restore as trainer

    path = ROOT / "receipt.json"
    panel_ancestry._identity(path)
    doc = read_receipt(path, issue_sha)
    shape = routing.EXPECTED[role]
    require(
        doc["contract"] == _contract(fit_sha)
        and doc["profile"] is False
        and doc["stream"]["packed"] == UNION
        and doc["stream"]["rows"] == COUNT
        and set(doc["files"]) == set(ROLES)
        and {x.name for x in ROOT.iterdir()} == {"receipt.json", *(f"{r}.f32" for r in ROLES)}
        and doc["checks"][role]["positions"] == shape[2]
        and doc["checks"][role]["verified"] > 0,
        "untrusted diagnostic release",
    )
    fit = trainer.verify(fit_sha)["contract"]
    require(
        fit["deployment_only"] is True and fit["allow_evaluation"] is fit["allow_promotion"] is False,
        "wrong ancestry",
    )
    bank, layout, control = routing.inputs(role)
    require(doc["axes"][role] == old.binding(role, bank, layout), "misaligned raw role")
    prices_by_arm = _prices(ROOT, role, doc["files"][role], shape[2])
    return bank, layout, dict(structure=control, **dict(zip(ARMS, prices_by_arm, strict=True))), doc


@torch.inference_mode()
def run(fit, *, profile):
    refit_model.configure()
    started = perf_counter()
    with usage.Scope() as scope:
        sources = {r: routing.inputs(r) for r in ROLES}
        stream = routing.prepare(sources)
        require(
            stream.proof["rows"] == COUNT and stream.proof["packed"] == UNION, "wrong projection ordering"
        )
        print("Schedule", stream.proof, "seconds", perf_counter() - started, flush=True)
        if profile:
            require(fit is None, "profiles use independently materialized controls")
            original = old.restore()
            models = (original, copy.deepcopy(original))
            require(models[0].mass.data_ptr() != models[1].mass.data_ptr(), "shared clone parameters")
        else:
            from scripts.discovery import deployment_inverse_restore as trainer

            require(not ROOT.exists(), "already published")
            contract = _contract(fit)
            trained = trainer.load(fit)
            require(tuple(trained) == ARMS, "wrong checkpoint set")
            models = tuple(trained.values())
        print("Models", perf_counter() - started, flush=True)
        z, report = sweep(stream, sources, models, profile=profile)
        if not profile:
            require(_contract(fit) == contract, "changed source")
            axes = {r: old.binding(r, *sources[r][:2]) for r in ROLES}
            pin = publish(
                ROOT, z, dict(report, axes=axes, contract=contract, profile=False, stream=stream.proof)
            )
            print("Issue", pin, flush=True)
    print(
        "Elapsed",
        perf_counter() - started,
        "device",
        torch.cuda.max_memory_allocated() / 2**30,
        torch.cuda.max_memory_reserved() / 2**30,
        usage.process(),
        scope.report(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--fit")
    args = parser.parse_args()
    run(args.fit, profile=args.command == "profile")
