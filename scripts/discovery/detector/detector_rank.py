"""Cache observed amplitude ordering within each frozen 128-draw quadrature."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_literal_issue as local
from scripts.discovery import atom_poly as model
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_detector_rank_20261212")
archive = local.data.archive


def binding(role):
    return dict(
        role=role,
        code=digest(__file__),
        quadrature=digest(model.base.quadrature.__file__),
        points=model.POINTS,
        source=local.INPUT if role in local.data.PANELS else model.base.scans.PINS[role],
    )


def load(role):
    if role in local.data.PANELS:
        root = local.data.ROOT
        doc = read_receipt(root / "inputs.json", local.INPUT)
        return archive.load(root / f"{role}.npz", doc["files"][role])
    return model.base.scans.load(role)


def build(role):
    proof = binding(role)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        raw = load(role)
        n = len(raw.scan)
        path = ROOT / f"{role}.npy"
        step = 4096
        starts = np.arange(n + 1, dtype=np.int32)
        with path.open("xb") as f:
            np.lib.format.write_array_header_1_0(
                f, dict(shape=(n, model.POINTS), fortran_order=False, descr="<i4")
            )
            for i in range(0, n, step):
                g = starts[i : i + step + 1]
                z = model.base.quadrature.addresses(
                    g, raw.peak_off, raw.mz, raw.intensity, raw.pmz, raw.charge, views=1, points=model.POINTS
                )[:, 0, :, 0]
                require(
                    z.dtype == np.int32
                    and (z >= raw.peak_off[g[:-1], None]).all()
                    and (z < raw.peak_off[g[1:], None]).all(),
                    "cross-scan draw",
                )
                order = raw.intensity[z].argsort(1, kind="stable")
                np.take_along_axis(z, order, 1).tofile(f)
        path.chmod(0o444)
        require(proof == binding(role), "changed code")
        archive.publish(
            ROOT / f"{role}.json",
            scope,
            binding=proof,
            owners=sha(raw.owners),
            payload=digest(path),
            n=n,
            allow_evaluation=False,
        )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for role in ("fit", "history", "prospective", "h1", "np500"):
        build(role)
