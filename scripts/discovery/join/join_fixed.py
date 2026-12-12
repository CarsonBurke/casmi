"""Measure four independent inverses on exactly the same generated structures."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import (
    adaptive_issue,
    join_issue,
    join_prices,
    join_proposals,
    panel_nested,
    refit_model,
)
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_projection as projection
from scripts.discovery import unified_writer as writer
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_join_fixed_20261212")
ORIGINAL = "8e769294ececcdc78cdd900f9d658931abf90671be728d902399f80f0c227686"
NAMES = ("structure", *join_issue.NAMES)
NEW = ("decoy", "transfer")


def binding(fit):
    return dict(
        fit=fit,
        order=list(NEW),
        menu=writer.MENU,
        issuers=[
            grammar.digest(m.__file__)
            for m in (
                join_issue,
                adaptive_issue,
                projection,
                projection.spectra,
                writer,
                join_prices,
                join_proposals,
            )
        ],
        source=grammar.digest(__file__),
        allow_promotion=False,
    )


def indices(menu, bank):
    ix = np.searchsorted(bank.owners, menu["owners"])
    require(
        (ix < len(bank.owners)).all()
        and np.array_equal(bank.owners[ix], menu["owners"])
        and np.array_equal(bank.formula[bank.group[ix]], menu["formula"]),
        "different catalogue owners or inventory",
    )
    return ix


def probes(net, query, bits):
    shifts = torch.arange(7, -1, -1, device=query.device).byte()
    return torch.einsum("nd,nd->n", query, projection.embed(net, bits, shifts)).cpu().numpy()


@torch.inference_mode()
def score(fit):
    before = perf_counter()
    prior, meta = writer.support()
    plan = panel_nested.Plan()
    models = join_issue.load(plan, fit)
    del models["both"]
    measured = projection.spectra.observed(plan, prior["owners"])
    bank, layout = join_issue.open_bank()
    ix = indices(prior, bank)
    bits = torch.from_numpy(bank.bits[layout.starts[ix]]).cuda()
    path = checked(writer.ROOT / "bits.u8", meta["bits"])
    packed = torch.from_numpy(np.memmap(path, "u1", mode="c", shape=(meta["unique"], 1152))).cuda()
    torch.cuda.synchronize()
    ready = perf_counter()
    prices, checks = [], []
    for name in NEW:
        net = models[name]
        query, _ = net.spectrum(*measured, kernel=refit_model.KERNEL)
        checks.append(probes(net, query, bits))
        prices.append(writer.costs(net, query, packed, prior["ptr"], prior["slots"]).cpu().numpy())
    measured_s = perf_counter() - ready
    out = np.stack(prices)
    check = np.stack(checks)
    require(np.isfinite(out).all() and np.isfinite(check).all(), "invalid numeric results")
    ROOT.mkdir(exist_ok=False)
    for path, array in (("fixed.f32", out), ("check.f32", check)):
        with (ROOT / path).open("xb") as f:
            f.write(array)
    return dict(
        binding=binding(fit),
        prices=grammar.sha(out),
        probes=grammar.sha(check),
        load_s=ready - before,
        score_s=measured_s,
    )


def matching_tape(module, fit, pin, layout, ix, names):
    values, proof = module.tape(pin, fit)
    require(
        proof["fit"] == fit
        and proof["allow_promotion"] is False
        and proof["arms"] == list(module.NAMES)
        and proof["catalogue"] == projection.catalogue_replay.RECEIPT_SHA,
        "wrong catalogue support",
    )
    return {
        k: np.concatenate(
            [values[proof["arms"].index(k), layout.scores[i] : layout.scores[i + 1]] for i in ix]
        )
        for k in names
    }


def recover(name, pin, fit, database):
    doc = read_receipt(join_proposals.ROOT / name / "prices.json", pin)
    require(doc["fit"] == fit and doc["database"] == database, "different model or catalogue release")
    return join_prices.fixed(name, pin)


def align(db, fixed, ptr, count, check):
    require(
        tuple(db) == tuple(fixed) == NAMES
        and (np.diff(ptr) > 0).all()
        and ptr[0] == 0
        and check.shape == (len(NEW), len(ptr) - 1),
        "invalid treatment or list axes",
    )
    for name in NAMES:
        require(
            db[name].shape == (ptr[-1],)
            and fixed[name].shape == (count,)
            and np.isfinite(db[name]).all()
            and np.isfinite(fixed[name]).all(),
            "incomplete prices",
        )
    expected = np.stack([db[k][ptr[:-1]] for k in NEW])
    require(np.allclose(check, expected, rtol=1e-5, atol=2e-5), "catalogue score drift")
    return {k: dict(db_ptr=ptr, db_prices=db[k], fixed_prices=fixed[k]) for k in NAMES}


def issued(pin):
    links = read_receipt(ROOT / "links.json", pin)
    fit, database = links["fit"], links["database"]
    doc = read_receipt(ROOT / "scores.json", links["scores"])
    require(doc["binding"] == binding(fit), "changed objective or source")
    prior, _ = writer.support()
    bank, layout = join_issue.open_bank()
    ix = indices(prior, bank)
    ptr = np.r_[0, np.diff(layout.scores)[ix].cumsum()]
    old_fit, old_db = join_issue.ADAPTIVE_FIT, join_issue.ADAPTIVE_ISSUE
    db = matching_tape(adaptive_issue, old_fit, old_db, layout, ix, ("structure",))
    db.update(matching_tape(join_issue, fit, database, layout, ix, join_issue.NAMES))
    fresh = np.fromfile(checked(ROOT / "fixed.f32", doc["prices"]), dtype="<f4").reshape(len(NEW), -1)
    check = np.fromfile(checked(ROOT / "check.f32", doc["probes"]), dtype="<f4").reshape(len(NEW), -1)
    fixed = {
        "structure": recover("structure", ORIGINAL, old_fit, old_db),
        **dict(zip(NEW, fresh, strict=True)),
        "both": recover("both", links["both"], fit, database),
    }
    return align(db, fixed, ptr, len(prior["slots"]), check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("score", "link"))
    parser.add_argument("--fit", required=True)
    for name in ("scores", "database", "both"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    if args.mode == "link":
        links = {name: getattr(args, name) for name in ("fit", "scores", "database", "both")}
        require(all(x and len(x) == 64 for x in links.values()), "missing receipt")
        grammar.stamp(ROOT / "links.json", links)
        return
    refit_model.configure()
    with usage.Scope() as scope:
        report = score(args.fit)
    report.update(
        usage=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    print(report)
    grammar.stamp(ROOT / "scores.json", report)


if __name__ == "__main__":
    main()
