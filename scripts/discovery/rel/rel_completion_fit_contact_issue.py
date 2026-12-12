"""GPU-only nested family training and blind score issue for held FIT recipient halves."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_contact_model as law
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_fit_contact_inputs as inputs
from scripts.discovery.refit_model_data import require

INPUT = "cf1443805221d0f95f991e72bb697180361a67ceb615931b0f15ff34c1f01e66"
ROOT = inputs.source.ROOT / "contact-law"


def binding():
    return dict(
        code=grammar.digest(__file__),
        model=grammar.digest(law.__file__),
        input=INPUT,
        producer=inputs.binding(),
        physical_fit_only=True,
        laws=list(law.LAWS),
        controls=["joint", "transfer"],
        allow_promotion=False,
    )


def timing():
    torch.cuda.synchronize()
    return perf_counter()


def tensors(batch, rows, names):
    return (torch.from_numpy(batch[k][rows]).to("cuda", non_blocking=True) for k in names)


def train(batch, rows):
    t = timing()
    obs, target, contact, indexed = tensors(batch, rows, ("values", "target", "contact", "indexed"))
    visible = law.features(obs[:, : law.K])[1]
    hidden = law.menu(obs, target)
    x, masked, live = law.features(hidden)
    reached = contact.any(1)
    chosen = torch.nonzero(reached).flatten()
    donor = x.index_select(0, chosen)
    positives = contact.index_select(0, chosen)
    eligible = indexed.index_select(0, chosen)
    active = live.index_select(0, chosen)
    del x, hidden, obs
    ready = timing()
    state = torch.cat((torch.zeros_like(indexed), torch.ones_like(indexed)))
    miss, report = law.train(torch.cat((visible, masked)), state, law.case_control(indexed))
    w = law.mixture(indexed)
    intercept = (w * reached).sum(1) / w.sum(1)
    usable, desc = law.train(masked, reached, w)
    solved = timing()
    parent, summary = law.train(donor, positives, law.mixture(eligible), active)
    done = timing()
    return (miss, usable, parent, intercept), dict(
        summary=report,
        reached=desc,
        parent=summary,
        preparation_s=ready - t,
        intercept_s=solved - ready,
        donor_s=done - solved,
        counts=dict(train=len(rows), reached=len(chosen)),
    )


def predict(visible, target, trained):
    """Two ordered measurements. Only the omission intervention uses target addresses."""
    miss, usable, parent, intercept = trained
    query = law.features(visible[:, : law.K])[1]
    hidden = law.menu(visible, target)
    x, modified, live = law.features(hidden)
    values = torch.cat((query, modified))
    state = torch.stack((law.predict(miss, values), law.predict(usable, values)))
    donor = law.predict(parent, x, live)
    controls = hidden[:, :, :2].permute(2, 0, 1).masked_fill(~live[None], -torch.inf)
    scores = torch.cat((controls, donor))
    require(
        bool(torch.isfinite(state).all() & (torch.isfinite(scores) == live).all()), "incomplete held prices"
    )
    return dict(state=state.cpu().numpy(), parent=scores.cpu().numpy(), rate=intercept.cpu().numpy())


def split(batch, hold):
    side = batch["side"]
    fit, test = np.flatnonzero(side != hold), np.flatnonzero(side == hold)
    require(
        not np.intersect1d(batch["family"][fit], batch["family"][test]).size
        and len(fit) + len(test) == len(side)
        and len(fit) > 0
        and len(test) > 0,
        "crossed family custody",
    )
    return fit, test


def open_receipt(tag, pin):
    doc = json.loads(checked(ROOT / tag / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(), "foreign trained law")
    return doc


def run(profile_pin=None):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    tag = "remaining" if profile_pin else "profile"
    ROOT.mkdir(exist_ok=True)
    require(not (ROOT / tag).exists(), "refusing to rescore an existing split")
    if profile_pin:
        profile = open_receipt("profile", profile_pin)
        require([r["role"] for r in profile["halves"]] == [[1, 0]], "wrong profile half")
    start = perf_counter()
    with TemporaryDirectory(dir=ROOT) as folder:
        root = Path(folder) / "release"
        root.mkdir()
        logs = []
        with usage.Scope() as scope:
            for fold in range(1, 5) if profile_pin else (1,):
                batch = inputs.load(INPUT, fold)
                for hold in (0, 1):
                    if (fold == 1 and hold == 0) == bool(profile_pin):
                        continue
                    fit, test = split(batch, hold)
                    t = timing()
                    model, desc = train(batch, fit)
                    ready = timing()
                    obs, target = tensors(batch, test, ("values", "target"))
                    out = predict(obs, target, model)
                    end = timing()
                    path = root / f"{fold}-{hold}.npz"
                    np.savez(path, **out)
                    entry = dict(
                        role=[fold, hold],
                        results=desc,
                        held=len(test),
                        sha=grammar.digest(path),
                        trained_s=ready - t,
                        predicted_s=end - ready,
                    )
                    print(
                        "Issued",
                        fold,
                        hold,
                        ready - t,
                        end - ready,
                        "s",
                        desc["donor_s"],
                        "donor",
                        flush=True,
                    )
                    logs.append(entry)
                    del obs, target, out, model
                del batch
        timing()
        cost = dict(
            elapsed_s=perf_counter() - start,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        doc = dict(
            binding=binding(),
            halves=logs,
            previous=profile_pin,
            gpu=cost,
            scope=scope.report(),
            usage=usage.process(),
        )
        grammar.stamp(root / "receipt.json", doc)
        root.rename(ROOT / tag)
    print(cost, doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-pin")
    run(parser.parse_args().profile_pin)
