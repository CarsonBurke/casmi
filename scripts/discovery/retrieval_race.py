"""Train matched Duplex readers on conditional choices from an independent race."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import crossfit_mass, pair_objective, refit
from scripts.discovery import (
    catalogue_fit,
    crossfit_mass_train,
    fit_projection,
    fit_structure_train,
    fit_worker,
    ion_decoder,
    isomer_fit,
    panel_nested,
    rel_bank,
    rel_bank_io,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import retrieval_race_bank as bank
from scripts.discovery.refit_model_data import require

ARMS = ("naive", "rank", "adaptive")
ROOT = bank.ROOT
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.retrieval_race"
BANK = "3cb797eac0b3bde11ab707682c5866f2ceb5b02f6a0ae85bd8046952e8acf18e"


def contract():
    proof = bank.pin_bank(BANK)["contract"]
    return dict(
        schema="casmi.retrieval.race-fit.v1",
        bank=BANK,
        search=proof["base"]["search"],
        parents=proof["base"]["parents"],
        arms=list(ARMS),
        base=ion_decoder.contract(),
        trainer=data.digest(DRIVER),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                bank,
                crossfit_mass,
                crossfit_mass_train,
                fit_structure_train,
                catalogue_fit,
                rel_bank_io,
                ion_decoder,
            )
        },
        allow_promotion=False,
        allow_evaluation=False,
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER, "parents": bank.prior.parents()}


def make(arm):
    require(arm in ARMS, "unknown race")
    return ion_decoder.make("free")


class Table:
    def __init__(self, inputs, proposal):
        full, _ = rel_bank.open_bank()
        require(np.array_equal(inputs.spectra.owners, full.owners), "owner map")
        started = perf_counter()
        self.bits, read = fit_structure_train._upload(full.bits, proposal["slots"])
        print("Cache", len(self.bits), read, perf_counter() - started, flush=True)
        self.owners = data.Device(inputs)
        self.prior = self.owners.prior()
        ids, live = data.grouped_batches(inputs.groups, base.EPOCHS, chunk=isomer_fit.CHUNK)
        require(
            data.sha(ids) == crossfit_mass_train.ROWS and data.sha(live) == crossfit_mass_train.LIVE,
            "changed grouping",
        )
        self.stats = dict(
            rows=data.sha(ids),
            live=data.sha(live),
            slots=len(self.bits) - 1,
            prior=data.sha(self.prior.cpu().numpy()),
            read_s=read,
            bank=BANK,
        )
        self.rows = torch.as_tensor(ids, device="cuda")
        self.live = torch.as_tensor(live, device="cuda")
        self.lr = torch.as_tensor(
            base.learning_rates(base.EPOCHS * len(live)).reshape(ids.shape[:2]), device="cuda"
        )

        def schedule(x):
            array = torch.tensor(x, device="cuda")
            epoch = torch.arange(len(ids), device="cuda")[:, None, None]
            return array[:, self.rows, epoch]

        self.candidates = schedule(proposal["index"])
        self.adjust = schedule(proposal["offset"])
        self.neg = self.candidates[0]
        require(self.neg.shape == (*ids.shape, bank.K), "incorrect proposal axes")


def choice(scores, adjust, valid, live):
    """A missing target contributes exactly zero energy and zero gradient."""
    active = live & valid[:, 0]
    z = (scores.float() + adjust).masked_fill(~valid, -torch.inf)
    z = torch.where(active[:, None], z, 0.0)
    return ((z.logsumexp(1) - z[:, 0]) * active).sum()


class Update(ion_decoder.Update):
    def __init__(self, arm, table, extra):
        super().__init__("free", table, extra)
        design = int(arm == "adaptive")
        self.candidates = table.candidates[design]
        self.adjust = table.adjust[design]
        self.offset = torch.zeros_like(self.adjust[0, 0])
        self.correct = arm != "naive"

    def select(self, epoch, batch):
        self.ids.copy_(self.table.rows[epoch, batch])
        self.live.copy_(self.table.live[batch])
        self.addr.copy_(self.candidates[epoch, batch])
        if self.correct:
            self.offset.copy_(self.adjust[epoch, batch])
        self.rate.copy_(self.table.lr[epoch, batch])
        return bank.K

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        table, owners, ids = self.table, self.table.owners, self.ids
        index, weights = owners.observations(ids)
        bits = owners.fingerprints(ids)
        groups = owners.groups[ids]
        negative = isomer_fit.project(table.bits, self.addr.reshape(-1).long())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            query, logits = self.net.spectrum(index, weights, kernel=base.KERNEL)
            per = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(1)
            bce = (per * self.live).sum()
            positive = self.net.candidate(bits)
            scores = (query @ positive.T).float()
            retrieval, conditional = refit.ranking_loss(scores, groups, self.live)
            paired = pair_objective.paired_loss(scores, groups, self.live)
            fixed, learned = self.net._structure_parts(negative)
            own = crossfit_mass._PrivateScore.apply(query.bfloat16(), fixed.bfloat16(), learned.bfloat16())
            catalogue = choice(own, self.offset, self.addr < len(table.bits) - 1, self.live)
            loss = 64 * bce + retrieval.sum() + catalogue + paired.sum()
            reconstruction = ion_decoder.decoder_loss(
                positive[:, refit.BITS :], self.free, self.prior, index, weights, self.live
            )
            stats = torch.stack(
                (
                    loss,
                    bce,
                    retrieval.sum(),
                    conditional.masked_fill(~self.live, 0.0).sum(),
                    catalogue,
                    reconstruction,
                )
            )
        ((loss + reconstruction) / self.denom).backward()
        self.optimizer.step()
        self.totals.add_(stats.detach())


def validate_fit(doc):
    cfg = contract()
    require(
        doc["contract"] == cfg
        and doc["trainer"] == cfg["trainer"]
        and doc["binding"] == fit_projection._binding()
        and doc["schedule"]["bank"] == BANK
        and doc["schedule"]["slots"] == 9059045
        and doc["schedule"]["rows"] == crossfit_mass_train.ROWS
        and doc["schedule"]["live"] == crossfit_mass_train.LIVE
        and all(
            doc[k]["parameters"] == 202415104
            and doc[k]["steps"] == 1680
            and np.shape(doc[k]["loss"]) == (24, 6)
            and np.isfinite(doc[k]["loss"]).all()
            and doc[k]["widths"] == [bank.K]
            for k in ARMS
        ),
        "incomplete race fit",
    )


def run(sources, *, profile):
    spec = contract()
    require(isomer_fit.contract_digest(spec) == sources, "source drift")
    started = perf_counter()
    base.configure()
    inputs = fit_projection.load()
    extra = ion_decoder.upload(inputs.spectra, "cuda")
    table = Table(inputs, bank.load(BANK))
    report = dict(
        contract=spec,
        trainer=spec["trainer"],
        binding=inputs.binding,
        schedule=table.stats,
        upload_s=perf_counter() - started,
    )
    del inputs
    weights = {}
    torch.cuda.empty_cache()
    for arm in ARMS:
        torch.cuda.reset_peak_memory_stats()
        model, stats = catalogue_fit.optimize(
            sys.modules[__name__], arm, table, extra, 2 if profile else base.EPOCHS
        )
        require(data.sha(model.prior.cpu().numpy()) == table.stats["prior"], "changed bit prior")
        if not profile:
            weights[arm] = {k: t.cpu() for k, t in model.state_dict().items()}
        report[arm] = dict(
            stats,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        del model
    report["elapsed_s"] = perf_counter() - started
    require(contract() == spec, "changed training source")
    return weights, report


def prepare(plan, root):
    return catalogue_fit.prepare(sys.modules[__name__], plan, root)


def fit(plan, root, pin, sources):
    require(sources == isomer_fit.contract_digest(contract()), "source mismatch")
    stats = {}

    def produce(steps):
        data.check_stream(steps, plan.fit_rows(data.TEACHER))
        return fit_worker.serializer(MODULE, sources, stats)

    model = plan.fit(data.TEACHER, expected_plan_sha256=pin, train=produce, **declaration(root))
    report = dict(
        teacher=data.TEACHER,
        pin=pin,
        parent=model.reference(),
        weights=data.digest(model.artifact),
        allow_promotion=False,
        **stats,
    )
    validate_fit(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "profile", "fit", "worker"))
    parser.add_argument("--pin")
    parser.add_argument("--sources")
    parser.add_argument("--out-fd", type=int)
    args = parser.parse_args()
    root = ROOT / "fit"
    if args.command == "worker":
        require(args.out_fd is not None, "missing controller")
        fit_worker.publish(args.out_fd, *run(args.sources, profile=False))
        return
    with usage.Scope() as scope:
        if args.command == "plan":
            print("Pins", *prepare(panel_nested.Plan(), root), usage.process(), scope.report())
            return
        if args.command == "profile":
            _, report = run(args.sources, profile=True)
        else:
            report = fit(panel_nested.Plan(), root, args.pin, args.sources)
    report.update(process=usage.process(), scope=scope.report())
    if args.command == "profile":
        print(json.dumps(report, allow_nan=False))
    else:
        path = root / "fit.json"
        with path.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
        print("Race fit", data.digest(path), report["elapsed_s"], report["scope"])


if __name__ == "__main__":
    main()
