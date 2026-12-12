"""Corrected conditional catalogue losses with 41224 owner, label, balance and decoder custody."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import crossfit_mass, pair_objective, refit
from scripts.discovery import (
    catalogue_fit,
    ion_decoder,
    isomer_fit,
    round_grade_issue,
)
from scripts.discovery import (
    deployment_inverse_train as train,
)
from scripts.discovery import (
    refit_model as base,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery import (
    retrieval_free as free,
)
from scripts.discovery import (
    retrieval_race as experiment,
)
from scripts.discovery import (
    retrieval_race_deploy_bank as bank,
)
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = bank.ROOT
FIT = ROOT / "fit"
BANK = "ca23f84bd50db4d3d5f2fb64130030cbfe29c80af5cee0f81d53a334e4a27848"
FREE = "97f3a560df26ba15b09278af882428b112a69a7eab8eb900a2bad582ec00d787"
ARMS = ("rank", "adaptive")


def contract():
    support = read_receipt(bank.BANK / "receipt.json", BANK)
    reference = read_receipt(free.FIT / "receipt.json", FREE)
    require(
        support["contract"] == bank.contract() and reference["contract"] == free.contract(), "support drift"
    )
    return dict(
        schema="casmi.retrieval.production-race.v1",
        bank=BANK,
        free=FREE,
        trainer=digest(__file__),
        code={
            m.__name__: digest(m.__file__)
            for m in (
                experiment,
                train,
                bank.stream,
                catalogue_fit,
                ion_decoder,
                crossfit_mass,
                pair_objective,
                refit,
                base,
            )
        },
        arms=list(ARMS),
        **bank.source.POLICY,
    )


class Table:
    def __init__(self):
        draws, stats = bank.load(BANK)
        self.bits, upload = bank.stream.upload(draws["logical"])
        print("uploaded", upload, flush=True)
        proposal = bank.base.load(bank.stream.BANK)
        self.owners = train.Positive(proposal, stats["widths"])
        self.prior = self.owners.prior()
        ids, live = data.grouped_batches(proposal.groups, base.EPOCHS, chunk=isomer_fit.CHUNK)
        self.stats = dict(
            rows=data.sha(ids),
            live=data.sha(live),
            weight=data.sha(proposal.weight),
            prior=data.sha(self.prior.cpu().numpy()),
        )
        control = read_receipt(free.FIT / "receipt.json", FREE)["schedule"]
        require(
            all(control[k] == v for k, v in self.stats.items())
            and data.sha(proposal.owners) == stats["owners"],
            "changed schedule",
        )
        self.stats.update(upload)
        self.rows = torch.as_tensor(ids, device="cuda")
        self.live = torch.as_tensor(live, device="cuda")
        self.weight = torch.tensor(proposal.weight, device="cuda")
        self.lr = torch.as_tensor(
            base.learning_rates(base.EPOCHS * len(live)).reshape(ids.shape[:2]), device="cuda"
        )
        epoch = torch.arange(len(ids), device="cuda")[:, None, None]
        self.candidates = torch.tensor(draws["index"], device="cuda")[:, self.rows, epoch]
        self.adjust = torch.tensor(draws["offset"], device="cuda")[:, self.rows, epoch]
        self.neg = self.candidates[0]
        require(self.neg.shape == (*ids.shape, bank.K), "wrong dimensions")


def conditional_choice(scores, adjust, valid, w):
    z = (scores.float() + adjust).masked_fill(~valid, -torch.inf)
    z = torch.where(valid[:, :1], z, 0.0)
    return ((z.logsumexp(1) - z[:, 0]) * w * valid[:, 0]).sum()


class Update(experiment.Update):
    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        table, ids = self.table, self.ids
        owners = table.owners
        index, weights = owners.observations(ids)
        bits = owners.fingerprints(ids)
        groups = owners.groups[ids]
        alternatives = isomer_fit.project(table.bits, self.addr.reshape(-1).long())
        w = table.weight[ids] * self.live
        with torch.autocast("cuda", dtype=torch.bfloat16):
            query, logits = self.net.spectrum(index, weights, kernel=base.KERNEL)
            per = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(1)
            bce = (per * w).sum()
            positive = self.net.candidate(bits)
            scores = (query @ positive.T).float()
            retrieval, conditional = refit.ranking_loss(scores, groups, self.live)
            retrieval = (retrieval * w).sum()
            conditional = (conditional.masked_fill(~self.live, 0.0) * w).sum()
            paired = (pair_objective.paired_loss(scores, groups, self.live) * w).sum()
            fixed, learned = self.net._structure_parts(alternatives)
            own = crossfit_mass._PrivateScore.apply(query.bfloat16(), fixed.bfloat16(), learned.bfloat16())
            catalogue = conditional_choice(own, self.offset, self.addr < len(table.bits) - 1, w)
            loss = 64 * bce + retrieval + catalogue + paired
            reconstruction = ion_decoder.decoder_loss(
                positive[:, refit.BITS :], self.free, self.prior, index, weights, self.live
            )
            stats = torch.stack((loss, bce, retrieval, conditional, catalogue, reconstruction))
        ((loss + reconstruction) / self.denom).backward()
        self.optimizer.step()
        self.totals.add_(stats.detach())


def load(arm, pin):
    doc = read_receipt(FIT / "receipt.json", pin)
    require(doc["contract"] == contract() and arm in ARMS, "wrong model")
    m = doc["models"][arm]
    path = FIT / f"{arm}.pt"
    require(
        m["steps"] == 3336
        and m["parameters"] == free.PARAMETERS
        and m["widths"] == [bank.K]
        and not path.is_symlink()
        and not path.stat().st_mode & 0o222
        and path.stat().st_size == m["bytes"]
        and digest(path) == m["weights"],
        "invalid checkpoint",
    )
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return round_grade_issue.restore({arm: state}, (arm,), experiment.make, "cuda")[arm]


def run(profile, sources, scope):
    proof = contract()
    require(not FIT.exists() and isomer_fit.contract_digest(proof) == sources, "wrong sources")
    started = perf_counter()
    base.configure()
    table = Table()
    extra = torch.as_tensor(np.load(free.ROOT / "prior.npy", allow_pickle=False), device="cuda")
    doc = dict(contract=proof, sources=sources, schedule=table.stats, models={})
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        for arm in ARMS:
            torch.cuda.empty_cache()
            model, stats = catalogue_fit.optimize(
                sys.modules[__name__], arm, table, extra, 2 if profile else base.EPOCHS
            )
            require(
                stats["parameters"] == free.PARAMETERS
                and stats["steps"] == (278 if profile else 3336)
                and stats["widths"] == [bank.K]
                and data.sha(model.prior.cpu().numpy()) == table.stats["prior"],
                "partial fit",
            )
            if not profile:
                previous = json.loads((ROOT / "profile.json").read_bytes())
                require(
                    previous["contract"] == proof and previous["models"][arm]["loss"] == stats["loss"][:2],
                    "different profile",
                )
                path = stage / f"{arm}.pt"
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
                path.chmod(0o400)
                stats.update(bytes=path.stat().st_size, weights=digest(path))
            del model
            doc["models"][arm] = stats
            print(arm, stats["loss"][-1], perf_counter() - started, flush=True)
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
        print(output.name, digest(output), doc["seconds"], doc["scope"], doc["reserved"], flush=True)
        if not profile:
            stage.rename(FIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "profile", "fit"))
    parser.add_argument("--sources")
    args = parser.parse_args()
    if args.mode == "plan":
        print(isomer_fit.contract_digest(contract()))
    else:
        with usage.Scope() as scope:
            run(args.mode == "profile", args.sources, scope)
