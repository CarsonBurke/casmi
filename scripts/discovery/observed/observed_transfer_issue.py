"""Verify the frozen family fit and seal all raw scores before attaching any answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_residual as model
from casmi.inverse import relational, residual_kernel
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_transfer as core
from scripts.discovery import observed_transfer_inputs as inputs
from scripts.discovery import refit_model, rel_issue, transfer_fit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

FIT = "68664e894da21229aa3a7d6ced33d394cc4d43e75e16f49399e398b914cce123"
INPUTS = {
    "history": "5c6d524664cc8a901bad47cdfe9f851162f698ba8b586bcf6916111946b26dd8",
    "test": "4bc9f539ad58684d4bb4b9c422bc76db79e1ae1116c4204961f0bcd057ec3966",
    "prospective": "9899191f3faf571e39d385028ea8b5427b9eea40d2f6bcbf47a139ea51471e94",
}
ROOT = inputs.ROOT / "scores"
OUTPUTS = {"delta": np.float32, "preserve": np.float64, "cross": np.float64}


def binding():
    require(tuple(INPUTS) == inputs.ROLES, "missing raw input")
    return dict(
        schema="casmi.discovery.observed-transfer.scores.v1",
        inputs=INPUTS,
        roles={role: inputs.binding(role) for role in INPUTS},
        fit=FIT,
        arms=list(core.ARMS),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (core, model, relational, residual_kernel, transfer_fit)
        },
        issue=data.digest(__file__),
        allow_promotion=False,
    )


def sample(arrays, menus, step):
    """Systematic sample of raw owners. Preserve every inventory in each sampled row."""
    ix = slice(None, None, step)
    block = {k: SimpleNamespace(**{f: getattr(m, f)[ix] for f in inputs.FIELDS}) for k, m in menus.items()}
    return arrays["ions"][ix], block


@torch.inference_mode()
def direct(models, arrays, menus, out, *, step):
    """Independent, uncompressed original posterior on full menus, including padding."""
    bank, cells, params = models
    ids = np.flatnonzero(menus["native"].sid[:, 0] >= 0)[::step]
    ions = torch.as_tensor(arrays["ions"][ids], device=cells.device)
    active = model.ion_cells(ions, ions[..., 0] > 0)[:, cells]
    errors = []
    for label, m in menus.items():
        live = m.sid[ids] >= 0
        ordinal = np.searchsorted(arrays["physical"], m.sid[ids])
        sites = torch.as_tensor(arrays["sites"][ordinal], device=cells.device)
        public = torch.as_tensor(arrays["public"][ordinal], device=cells.device)
        native = torch.as_tensor(m.native[ids], device=cells.device)
        valid = torch.as_tensor(live, device=cells.device)
        codes = model.unique_codes(relational.rooted(sites))
        context = bank.summarize(codes, active)
        for i, arm in enumerate(core.ARMS):
            logits, _ = model.posterior(
                model.design(arm, native, context, public), valid, ions, **params[arm]
            )
            expected = logits.cpu().numpy()[live]
            actual = (m.native[ids] + out[label].delta[i, ids])[live]
            require(np.allclose(actual, expected, atol=2e-5, rtol=1e-6), "inconsistent posterior")
            errors.append(float(np.max(np.abs(actual - expected))))
    return max(errors)


def reports(menus, out):
    result = {}
    for name, m in menus.items():
        live = m.sid >= 0
        ok = live[:, 0]
        result[name] = dict(owners=len(m.sid), nonempty=int(ok.sum()), retained=int(live.sum()), arms={})
        for treatment in ("preserve", "cross"):
            for arm, prices in zip(core.ARMS, getattr(out[name], treatment), strict=True):
                order = np.argsort(-np.where(live, prices, -np.inf), axis=1, kind="stable")
                idx = order[ok, 0]
                changed = m.groups[ok, 0] != m.groups[np.flatnonzero(ok), idx]
                result[name]["arms"][f"{arm}_{treatment}"] = dict(
                    first_changed=int(np.count_nonzero(idx)),
                    formula_changed=int(changed.sum()),
                    common25=int(np.count_nonzero((order[:, :25] < 25) & live[:, :25])),
                )
    return result


def issue(models, role, directory):
    start = perf_counter()
    arrays, menus = inputs.load(role, INPUTS[role])
    profile = directory is None
    step = 4 if profile else 1
    ions, source = sample(arrays, menus, step)

    def lookup(sid):
        known = arrays["physical"]
        if profile:
            take = np.searchsorted(known, sid)
            require(np.array_equal(sid, known[take]), "invalid profile ordinal")
            return arrays["sites"][take], arrays["public"][take]
        require(np.array_equal(sid, known), "wrong physical projection")
        return arrays["sites"], arrays["public"]

    ready = perf_counter()
    out = core.score(models, ions, source, lookup)
    end = perf_counter()
    report = dict(
        read_s=ready - start,
        compute_s=end - ready,
        owners=data.sha(arrays["ids"]),
        orders=reports(source, out),
    )
    if profile:
        report["direct_error"] = direct(models, dict(arrays, ions=ions), source, out, step=7)
    else:
        payload = {k: np.stack([getattr(pred, k) for pred in out.values()]) for k in OUTPUTS}
        path = directory / f"{role}.npz"
        np.savez(path, **payload)
        report.update(sha256=data.digest(path), bytes=path.stat().st_size)
    print(role, report["read_s"], report["compute_s"], report.get("direct_error"), flush=True)
    return report


def load(pin):
    """Validate the entire closure before returning any role."""
    require(
        ROOT.resolve() == Path.cwd() / ROOT
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", *(f"{k}.npz" for k in INPUTS)},
        "wrong raw closure",
    )
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 1 << 17))
    require(
        doc["binding"] == binding() and tuple(doc["reports"]) == inputs.ROLES, "changed transfer authority"
    )
    result = {}
    for role, r in doc["reports"].items():
        path = ROOT / f"{role}.npz"
        require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_nlink == 1
            and path.stat().st_size == r["bytes"]
            and data.digest(path) == r["sha256"],
            "changed raw scores",
        )
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: f[k] for k in OUTPUTS}
        shape = (len(rank.POLICIES), len(core.ARMS), r["orders"]["native"]["owners"], rank.DEPTH)
        require(
            all(
                x.shape == shape and x.dtype == OUTPUTS[k] and np.isfinite(x).all() for k, x in arrays.items()
            ),
            "bad raw score dimensions",
        )
        result[role] = {
            p: core.Prediction(core.ARMS, **{k: x[i] for k, x in arrays.items()})
            for i, p in enumerate(rank.POLICIES)
        }
    return result, doc


def run(profile, scope):
    proof = binding()
    refit_model.configure()
    models = transfer_fit.load(FIT)
    if profile:
        report = issue(models, "history", None)
        print(
            "profile",
            report["direct_error"],
            torch.cuda.max_memory_reserved() / 2**30,
            usage.process(),
            flush=True,
        )
        return
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "scores"
        stage.mkdir()
        result = {role: issue(models, role, stage) for role in INPUTS}
        require(proof == binding(), "changed transfer while pricing")
        doc = dict(
            binding=proof,
            reports=result,
            usage=usage.process(),
            scope=scope.report(),
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2))
        stage.rename(ROOT)
    print("issued", data.digest(ROOT / "receipt.json"), doc["reserved_gib"], doc["usage"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", action="store_true")
    with usage.Scope() as allocation:
        run(p.parse_args().profile, allocation)
    print(allocation.report())
