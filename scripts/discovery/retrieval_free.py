"""Balanced 40125 production trajectory with the complete Duplex spectrum encoder."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import catalogue_fit, ion_decoder, isomer_fit, round_grade_issue
from scripts.discovery import deployment_inverse_fit as reference
from scripts.discovery import deployment_inverse_restore as old
from scripts.discovery import deployment_inverse_train as train
from scripts.discovery import retrieval_amplitude as amplitude
from scripts.discovery import retrieval_frame as frame
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_retrieval_free_20261212")
FIT = ROOT / "fit"
ARM = "duplex"
PARAMETERS = 202_415_104


def contract():
    return dict(
        schema="casmi.retrieval.free.v1",
        balanced=old.PIN,
        control=reference.contract(),
        architecture=amplitude.contract(),
        objective=ion_decoder.contract(),
        prior=digest(ROOT / "prior.npy"),
        arm=ARM,
        producer=digest(__file__),
        controller=digest(catalogue_fit.__file__),
        **reference.deployment_menu_input.POLICY,
    )


def compute_prior():
    root = ROOT
    root.mkdir(exist_ok=True)
    total = np.zeros(ion_decoder.FINE, dtype=np.float64)
    rows = 0
    for i in range(2):
        x = (
            train.fit_projection.load().spectra
            if i == 0
            else train.deployment_menu_projection.load(train.bank.INPUTS)
        )
        for a in range(0, len(x.owners), 4096):
            offsets = x.indptr[a : a + 4097]
            sl = slice(offsets[0], offsets[-1])
            cols = x.indices[sl]
            use = cols < ion_decoder.FINE
            weights = np.where(use, x.values[sl], 0).astype(np.float64)
            mass = np.add.reduceat(weights, offsets[:-1] - offsets[0])
            weights /= np.repeat(np.where(mass > 0, mass, 1.0), np.diff(offsets))
            total += np.bincount(cols[use], weights=weights[use], minlength=len(total))
        rows += len(x.owners)
        del x, cols, weights
    require(rows == train.bank.N and 0 < total.sum() <= rows + 1e-6, "wrong training prior")
    prior = np.log((total + 1 / len(total)) / (total.sum() + 1)).astype(np.float32)
    with (root / "prior.npy").open("xb") as f:
        np.save(f, prior)
    print("Marginal", rows, total.sum(), digest(root / "prior.npy"))


class Update(amplitude.Update):
    def __init__(self, arm, table, extra):
        super().__init__(arm, table, extra)
        self.prior = torch.as_tensor(np.load(ROOT / "prior.npy", allow_pickle=False), device="cuda")
        self.free = torch.nn.Parameter(self.net.mass[: ion_decoder.FINE, 1024:].detach().contiguous())
        self.optimizer.add_param_group({"params": [self.free]})
        self.totals = torch.zeros(6, device="cuda")
        self.weight = table.weight
        self.local = torch.empty_like(table.local[0, 0])

    def select(self, epoch, batch):
        self.local.copy_(self.table.local[epoch, batch])
        return super().select(epoch, batch)

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        t, ids = self.table, self.ids
        mask = t.rank < t.size[ids, None]
        local = (self.local[:, None] + t.rank).masked_fill(~mask, 0)
        alternative = train.isomer_fit.project(t.bits, self.addr[:width].long())
        measured = frame.Measured(self.net)
        groups = t.owners.groups[ids]
        index, weights = t.owners.observations(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = train.objective(
                measured,
                index,
                weights,
                t.owners.fingerprints(ids),
                groups,
                self.live,
                alternative,
                local,
                mask,
                t.scale[ids],
                self.weight[ids],
                kernel=train.base.KERNEL,
            )
            aux = ion_decoder.decoder_loss(measured.keys, self.free, self.prior, index, weights, self.live)
        ((losses[0] + aux) / self.denom).backward()
        self.optimizer.step()
        self.totals[:5].add_(losses.detach())
        self.totals[5].add_(aux.detach())


def audit(stats, reference_stats):
    require(
        all(stats[k] == v for k, v in reference_stats.items() if not k.endswith("_s")),
        "production trajectory drift",
    )


def load(pin):
    doc = read_receipt(FIT / "receipt.json", pin)
    path = FIT / "duplex.pt"
    require(
        doc["contract"] == contract()
        and doc["model"]["steps"] == 3336
        and doc["model"]["parameters"] == PARAMETERS
        and not path.is_symlink()
        and path.stat().st_size == doc["bytes"]
        and not path.stat().st_mode & 0o222
        and digest(path) == doc["weights"],
        "changed production weights",
    )
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return round_grade_issue.restore({ARM: state}, (ARM,), amplitude.make, "cuda")[ARM]


def run(profile, sources, scope):
    proof = contract()
    require(
        not FIT.exists() and isomer_fit.contract_digest(proof) == sources, "changed contract or occupied fit"
    )
    ROOT.mkdir(exist_ok=True)
    original = read_receipt(old.ROOT / "receipt.json", old.PIN)
    require(original["contract"] == proof["control"], "different production support")
    started = perf_counter()
    reference.base.configure()
    table = train.Table()
    audit(table.stats, original["schedule"])
    actual = table.stats
    torch.cuda.empty_cache()
    model, stats = catalogue_fit.optimize(
        sys.modules[__name__], ARM, table, None, 2 if profile else reference.base.EPOCHS
    )
    require(stats["parameters"] == PARAMETERS and stats["steps"] == (278 if profile else 3336), "partial fit")
    del table
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        doc = dict(contract=proof, sources=sources, schedule=actual, model=stats)
        if not profile:
            previous = json.loads((ROOT / "profile.json").read_bytes())
            require(
                previous["contract"] == proof and previous["model"]["loss"] == stats["loss"][:2],
                "different profile",
            )
            path = stage / "duplex.pt"
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
            path.chmod(0o400)
            doc.update(bytes=path.stat().st_size, weights=digest(path))
        require(proof == contract(), "changed implementation")
        doc.update(
            seconds=perf_counter() - started,
            process=usage.process(),
            scope=scope.report(),
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
        output = ROOT / "profile.json" if profile else stage / "receipt.json"
        with output.open("x") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
        print(output.name, digest(output), doc["seconds"], doc["scope"], flush=True)
        if not profile:
            stage.rename(FIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "profile", "fit"))
    parser.add_argument("--sources")
    args = parser.parse_args()
    if args.mode == "plan":
        with usage.Scope() as scope:
            compute_prior()
        print(scope.report(), usage.process())
        print(isomer_fit.contract_digest(contract()))
    else:
        with usage.Scope() as scope:
            run(args.mode == "profile", args.sources, scope)
