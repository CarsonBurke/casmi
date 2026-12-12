"""One pass per independent inverse, with matched active-bit likelihood diagnostics."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import refit
from scripts.discovery import (
    adaptive_issue,
    challenge_issue,
    challenge_live,
    challenge_live_measure,
    common_e,
    panel_nested,
    refit_model,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

ROOT = challenge_live_measure.ROOT
FIT = "6ed8dcf35b437f6de67bf2b769c0bb437f5b52a4c98c7f8f612595ab7057f4c9"
LOADER = "a0982cd29ae16c0c04cc90f4ca2f09c5251ab17b80177ad4662a002c827ee94f"
SUPPLEMENT = "fc00ba902173ab4155da0d810f6eef7abea6fa50b4f4a3c87b8962dc376e25fe"
REFERENCE = "e1edf2ee3b104a2d3d853fbcc2f8ff14d28aa91b4d53c263388648f68a9bd33e"
ARMS = (*adaptive_issue.NAMES, "tower")
MODES = dict(adaptive_issue.PROJECTIONS, tower="original")
AXES = (*challenge_live.AXES, "evidence", "evidence_m2", "posterior", "posterior_m2")
M2 = 2048
CLAMP = 9.21


def binding():
    require(
        common_e.sha(adaptive_issue.__file__) == LOADER
        and common_e.sha(challenge_issue.__file__) == challenge_live.LOADER,
        "changed checkpoint readers",
    )
    return dict(
        issuer=common_e.sha(__file__),
        fit=FIT,
        loader=LOADER,
        control=REFERENCE,
        control_fit=challenge_live.FIT,
        features=challenge_live.observations.FEATURES,
        supplement=SUPPLEMENT,
        tail=challenge_live.inputs.TAIL,
        retained=common_e.SLOTS,
        arms=list(ARMS),
        modes=MODES,
        axes=list(AXES),
        clamp=CLAMP,
        allow_promotion=False,
    )


def control():
    root = challenge_live.ROOT / "issue"
    doc = json.loads(checked(root / "receipt.json", REFERENCE).read_bytes())
    require(
        doc["issuer"] == common_e.sha(challenge_live.__file__)
        and doc["arms"] == list(challenge_live.ARMS)
        and doc["axes"] == list(challenge_live.AXES)
        and doc["fit"] == challenge_live.FIT
        and doc["allow_promotion"] is False,
        "changed tower score reference",
    )
    return np.load(checked(root / "energies.npy", doc["sha256"]), allow_pickle=False)[
        doc["arms"].index("tower")
    ]


def encode(models, sources, modes):
    device = next(iter(models.values())).mass.device
    result = {}
    for name, s in sources.items():
        source = data.Inputs(s, np.empty((0, 0), np.uint8), np.empty(0, np.int64), {})
        obs = data.Device(source, device=device)
        ids, val = obs.observations(torch.arange(len(s.owners), device=device))
        for key, model in models.items():
            if modes[key] != name:
                continue
            require(
                not model.training
                and adaptive_issue.kernel.can_share(model)
                and model.mass.shape[0] == s.width,
                "unfrozen or incompatible projection",
            )
            query, logits = model.spectrum(ids, val.float(), kernel=refit_model.KERNEL)
            # Restore unnormalized evidence before applying that network's own
            # fitted offset. Native scores always use untouched query outputs.
            residual = logits - model.prior
            require(
                torch.allclose(40 * F.normalize(residual), query[:, : refit.BITS], atol=1e-5, rtol=1e-5),
                "query does not reproduce normalized bit projection",
            )
            odds = logits.clamp(-CLAMP, CLAMP)
            result[key] = (query, residual, odds)
        del obs
    require(set(result) == set(models), "missing measurement projection")
    return result


def bit_statistics(odds):
    """Full Bernoulli normalizers and count coefficients, one per query."""
    m2 = odds[:, :M2]
    return torch.stack((F.softplus(odds).sum(1), F.softplus(m2).sum(1), m2.mean(1)), dim=1)


@torch.inference_mode()
def scores(models, physical, extra, restore, *, modes=MODES, chunk=4096):
    physical.validate()
    n = len(physical.owner)
    require(
        chunk > 0
        and np.array_equal(physical.owners, extra.owners)
        and len(physical.owners) <= data.BATCH
        and restore.dtype.kind in "iu"
        and np.array_equal(np.sort(restore), np.arange(n)),
        "changed measurement or slot permutation",
    )
    sources = {"original": physical, "recurrence": extra}
    enc = encode(models, sources, modes)
    dev = next(iter(models.values())).mass.device
    packed = torch.as_tensor(physical.bits, device=dev)
    shifts = torch.arange(7, -1, -1, device=dev).byte()
    idx = np.argsort(physical.drawing, kind="stable")
    owner = torch.as_tensor(physical.owner[idx], device=dev)
    draw = torch.as_tensor(physical.drawing[idx], device=dev)
    offsets = np.searchsorted(physical.drawing[idx], np.arange(0, len(packed) + chunk, chunk))
    out = torch.empty((len(models), len(AXES), n), dtype=torch.float32, device=dev)
    stats = torch.stack([bit_statistics(enc[name][2]) for name in models])
    tests = []
    for i, block in enumerate(packed.split(chunk)):
        lo, hi = offsets[i : i + 2]
        bits = refit.unpack(block, shifts).float()
        prefix = F.normalize(bits, dim=1)
        local = draw[lo:hi] - i * chunk
        rows = owner[lo:hi]
        active = bits[local]
        for j, (name, model) in enumerate(models.items()):
            q, raw, odds = enc[name]
            code = torch.cat((prefix, F.normalize(model.structure(bits).float(), dim=1)), dim=1)
            product = q[rows] * code[local]
            prices = out[j, :, lo:hi]
            prices[0] = product.sum(1)
            prices[1] = product[:, : refit.BITS].sum(1)
            prices[2] = product[:, refit.BITS :].sum(1)
            del product
            for k, direction in ((3, raw), (5, odds)):
                product = direction[rows] * active
                prices[k] = product.sum(1)
                prices[k + 1] = product[:, :M2].sum(1)
                del product
            if i == 0:
                tests.append(torch.eq(code, model.candidate(bits)).all())
                for k, width in enumerate((refit.BITS, M2)):
                    ref = F.binary_cross_entropy_with_logits(
                        odds[rows, :width], active[:, :width], reduction="none"
                    ).sum(1)
                    reconstructed = stats[j, rows, k] - prices[5 + k]
                    tests.append(torch.isclose(ref, reconstructed, atol=2e-4, rtol=1e-5).all())
            del code
        del bits, prefix, active
    require(torch.stack(tests).all().item(), "changed molecular tower or bit likelihood")
    out = np.ascontiguousarray(out.cpu().numpy()[:, :, np.argsort(idx)[restore]])
    stats = stats.cpu().numpy()
    require(
        np.isfinite(stats).all()
        and np.isfinite(out).all()
        and np.allclose(out[:, 1] + out[:, 2], out[:, 0], atol=2e-5, rtol=1e-6),
        "invalid or inconsistent components",
    )
    return out, stats


def main():
    require(not (ROOT / "issue").exists(), "existing issue")
    with usage.Scope() as scope:
        t = perf_counter()
        refit_model.configure()
        proof = binding()
        target = control()
        physical, restore = challenge_live.read()
        extra = challenge_live_measure.load(physical, SUPPLEMENT)
        plan = panel_nested.Plan()
        control_model = challenge_issue.load(plan, challenge_live.FIT)["tower"]
        models = adaptive_issue.load(plan, FIT)
        models["tower"] = control_model
        require(tuple(models) == ARMS, "wrong fitted order")
        auth = perf_counter() - t
        prices, stats = scores(models, physical, extra, restore)
        require(np.array_equal(target, prices[-1, :3]), "failed tower cross-projection parity")
        require(proof == binding(), "issuer changed")
    with TemporaryDirectory(dir=ROOT, prefix=".issuing-") as tmp:
        stage = Path(tmp)
        output = stage / "energies.npz"
        np.savez(output, prices=prices, stats=stats)
        doc = dict(
            binding=proof,
            sha256=common_e.sha(output),
            seconds=perf_counter() - t,
            auth=auth,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT / "issue")
    print(common_e.sha(ROOT / "issue/receipt.json"), doc)


if __name__ == "__main__":
    main()
