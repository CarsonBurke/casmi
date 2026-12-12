"""Publish independent inverse fits on an authenticated production-only donor union."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from casmi import usage
from casmi.inverse import isomer, pair_objective, refit
from scripts.discovery import (
    adaptive_fit,
    crossfit_mass_train,
    deployment_menu_input,
    fit_projection,
    isomer_fit,
    panel_ancestry,
    rel_oof_train,
    rotation_inputs,
    round_grade_issue,
)
from scripts.discovery import deployment_inverse_bank as bank
from scripts.discovery import deployment_inverse_stream as stream
from scripts.discovery import deployment_inverse_train as train
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = bank.ROOT.parent / "fit"
ARMS = train.ARMS


def contract():
    require(
        ARMS == ("mixed", "balanced")
        and base.EPOCHS == 24
        and base.KERNEL == "dense"
        and data.BATCH == 1024
        and isomer_fit.CHUNK == 32,
        "unexpected training recipe",
    )
    return dict(
        **deployment_menu_input.POLICY,
        schema="casmi.deployment.structure-fit.v1",
        arms=list(ARMS),
        recipe=dict(
            architecture="structure",
            passes=base.EPOCHS,
            batch=data.BATCH,
            chunk=isomer_fit.CHUNK,
            kernel=base.KERNEL,
        ),
        donor=stream.BANK,
        physical=bank.receipt(stream.BANK)["binding"],
        assignments=bank.LABELS,
        base=fit_projection.RECEIPT_SHA,
        trainer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                bank,
                stream,
                train,
                deployment_menu_input,
                adaptive_fit,
                adaptive_fit.capacity,
                adaptive_fit.capacity.tower,
                refit,
                isomer,
                pair_objective,
                base,
                data,
                rel_oof_train,
                crossfit_mass_train,
                isomer_fit,
                rotation_inputs,
                round_grade_issue,
            )
        },
    )


def validate(receipt, proof, metadata):
    s = receipt["schedule"]
    require(
        receipt["contract"] == proof
        and receipt["sources"] == isomer_fit.contract_digest(proof)
        and tuple(receipt["models"]) == ARMS
        and s["bank"] == stream.BANK
        and s["slots"] == metadata["slots"]
        and s["blocks"] == metadata["stats"]["source_tiles"]
        and s["real_owners"] == bank.N * base.EPOCHS
        and s["without_sharing"] == metadata["stats"]["draws"]
        and s["weight"] == metadata["files"]["weight"]
        and all(
            len(s[name]) == 64
            for name in ("rows", "live", "negatives", "local", "prior", "bucket_sha", "scale")
        ),
        "changed deployed schedule",
    )
    for model in receipt["models"].values():
        require(
            model["steps"] == base.EPOCHS * ((bank.N + data.BATCH - 1) // data.BATCH)
            and model["parameters"] == 99_640_320
            and len(model["loss"]) == len(model["seconds"]) == base.EPOCHS
            and len(model["weights"]) == 64
            and model["bytes"] > 0,
            "partial training or changed architecture",
        )


def verify(pin):
    require(
        not ROOT.is_symlink()
        and ROOT.resolve() == ROOT.absolute()
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", *(f"{arm}.pt" for arm in ARMS)},
        "wrong production model roster",
    )
    doc = json.loads(fit_projection._read(ROOT / "receipt.json", pin, 65536))
    validate(doc, contract(), bank.receipt(stream.BANK))
    for arm, entry in doc["models"].items():
        path = ROOT / f"{arm}.pt"
        before = panel_ancestry._identity(path)
        require(
            before[2] == entry["bytes"]
            and data.digest(path) == entry["weights"]
            and before == panel_ancestry._identity(path),
            "changed production parameters",
        )
    return doc


def load(pin):
    before = {arm: panel_ancestry._identity(ROOT / f"{arm}.pt") for arm in ARMS}
    verify(pin)
    states = {
        arm: torch.load(ROOT / f"{arm}.pt", map_location="cpu", weights_only=True, mmap=True) for arm in ARMS
    }
    models = round_grade_issue.restore(states, ARMS, lambda _: adaptive_fit.make("structure"), "cuda")
    require(
        all(panel_ancestry._identity(ROOT / f"{arm}.pt") == before[arm] for arm in ARMS),
        "changed load",
    )
    return models


def run(profile, expected, scope):
    proof = contract()
    require(
        not ROOT.exists() and not ROOT.is_symlink() and isomer_fit.contract_digest(proof) == expected,
        "wrong fit or release exists",
    )
    start = perf_counter()
    base.configure()
    table = train.Table()
    torch.cuda.empty_cache()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        results = {}
        for arm in ARMS:
            model, stats = train.optimize(arm, table, 2 if profile else base.EPOCHS)
            if not profile:
                path = stage / f"{arm}.pt"
                state = {k: v.cpu() for k, v in model.state_dict().items()}
                torch.save(state, path)
                del state
                path.chmod(0o400)
                stats.update(weights=data.digest(path), bytes=path.stat().st_size)
            results[arm] = stats
            del model
            torch.cuda.empty_cache()
        require(proof == contract(), "changed release code")
        timing = dict(
            elapsed=perf_counter() - start,
            process=usage.process(),
            scope=scope.report(),
            allocation=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
        print("Measured", timing, flush=True)
        if profile:
            print("Profile", results)
            return
        doc = dict(contract=proof, sources=expected, schedule=table.stats, models=results, **timing)
        validate(doc, proof, bank.receipt(stream.BANK))
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print("Production signature", data.digest(ROOT / "receipt.json"), flush=True)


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
