"""Single-model projections on the original held development observations.

The native dot product and its two coordinate blocks are kept separately.
Only the model-independent normalized molecular bit prefix can be shared.
No scoring code reads answer fields, role labels or legacy prices.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import challenge_issue, common_e, panel_nested, refit_model
from scripts.discovery import inverse_live_issue as observations
from scripts.discovery import inverse_live_rotate as inputs
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_challenge_live_20261212")
FIT = "1b260aa505b0630f218e01bdbcb45473cba10c54a0bbe124fab16e75beb0fe6a"
LOADER = "c3d38706feddeb7df758b4aef26d0f6499dbdc7391af2508d963ee559c63893c"
PHYSICAL = "3579471059ca3c4866b61bccf977b271f6dcb9e245f47d80750e02c683e0acbb"
AXES = ("native", "fingerprint", "vector")
ARMS = ("risk", "exchange", "acquisition", "tower", "joint")
N = 123177


def read():
    require(common_e.sha(inputs.__file__) == PHYSICAL, "changed input loader")
    with np.load(inputs.load_tail(), allow_pickle=False) as z:
        projection, restore = inputs.merge(observations.load()["pooled"], z)
    require(
        len(projection.bits) == 122320 and len(restore) == N and len(projection.owners) == 845,
        "changed physical projection",
    )
    return projection, restore


@torch.inference_mode()
def scores(models, p, restore, *, chunk=4096):
    """Project each unique feature vector once per model and gather only observed pairs."""
    p.validate()
    n = len(p.owner)
    require(
        chunk > 0
        and models
        and len(p.owners) <= data.BATCH
        and restore.shape == (n,)
        and restore.dtype.kind in "iu"
        and np.array_equal(np.sort(restore), np.arange(n)),
        "wrong physical axes",
    )
    require(
        all(not m.training and challenge_issue.kernel.can_share(m) for m in models.values()),
        "noncatalogue or unfrozen model",
    )
    device = next(iter(models.values())).mass.device
    source = data.Inputs(p, np.empty((0, 0), np.uint8), np.empty(0, np.int64), {})
    obs = data.Device(source, device=device)
    ids, val = obs.observations(torch.arange(len(p.owners), device=device))
    queries = [m.spectrum(ids, val.float(), kernel=refit_model.KERNEL)[0] for m in models.values()]
    packed = torch.as_tensor(p.bits, device=device)
    idx = np.argsort(p.drawing, kind="stable")
    owner = torch.as_tensor(p.owner[idx], device=device)
    draw = torch.as_tensor(p.drawing[idx], device=device)
    offsets = np.searchsorted(p.drawing[idx], np.arange(0, len(packed) + chunk, chunk))
    out = torch.empty((len(models), len(AXES), n), dtype=torch.float32, device=device)
    for i, block in enumerate(packed.split(chunk)):
        lo, hi = offsets[i : i + 2]
        bits = refit.unpack(block, obs.shifts).float()
        code = bits.new_empty((len(bits), queries[0].shape[-1]))
        F.normalize(bits, dim=1, out=code[:, : refit.BITS])
        local = draw[lo:hi] - i * chunk
        for j, (model, q) in enumerate(zip(models.values(), queries, strict=True)):
            F.normalize(model.structure(bits).float(), dim=1, out=code[:, refit.BITS :])
            if i == 0:
                require(torch.equal(code, model.candidate(bits)), "changed candidate tower")
            product = q[owner[lo:hi]] * code[local]
            out[j, 0, lo:hi] = product.sum(1)
            out[j, 1, lo:hi] = product[:, : refit.BITS].sum(1)
            out[j, 2, lo:hi] = product[:, refit.BITS :].sum(1)
            del product
    result = out.cpu().numpy()[:, :, np.argsort(idx)[restore]]
    require(
        np.isfinite(result).all()
        and np.allclose(result[:, 0], result[:, 1] + result[:, 2], atol=2e-5, rtol=1e-6),
        "nonfinite or inconsistent energies",
    )
    return np.ascontiguousarray(result)


def publish(parent, models, p, restore, start, scope, *, fit, loader):
    auth = perf_counter() - start
    values = scores(models, p, restore)
    elapsed = perf_counter() - start
    require(values.shape == (len(models), len(AXES), N), "wrong projection axis")
    with TemporaryDirectory(dir=parent, prefix=".issuing-") as temp:
        root = Path(temp)
        data_path = root / "energies.npy"
        np.save(data_path, values, allow_pickle=False)
        result = dict(
            fit=fit,
            loader=loader,
            issuer=common_e.sha(__file__),
            features=observations.FEATURES,
            tail=inputs.TAIL,
            retained=common_e.SLOTS,
            arms=list(models),
            axes=AXES,
            sha256=common_e.sha(data_path),
            max_error=float(np.max(np.abs(values[:, 0] - values[:, 1] - values[:, 2]))),
            seconds=elapsed,
            auth=auth,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            usage=usage.process(),
            scope=scope.report(),
            allow_promotion=False,
        )
        (root / "receipt.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        root.rename(parent / "issue")
    print(common_e.sha(parent / "issue/receipt.json"), result, flush=True)


def main():
    require(
        common_e.sha(challenge_issue.__file__) == LOADER and not (ROOT / "issue").exists(),
        "wrong loader or existing issue",
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    with usage.Scope() as scope:
        start = perf_counter()
        refit_model.configure()
        p, restore = read()
        models = challenge_issue.load(panel_nested.Plan(), FIT)
        require(tuple(models) == ARMS, "wrong registry")
        publish(ROOT, models, p, restore, start, scope, fit=FIT, loader=LOADER)


if __name__ == "__main__":
    main()
