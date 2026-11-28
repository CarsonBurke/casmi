"""Score the five registered held tapes with a probe-selected full v6 checkpoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.specworld import lattice_geometry, physics_lattice
from casmi.specworld.training import training_device
from scripts.forward_v3.score import LL
from scripts.fwd_gap.fit_eval import GUARD
from scripts.path_ion_fit.inputs import open_staged
from scripts.specworld import (
    lattice_batches,
    lattice_capacity,
    lattice_probe,
    prepare_physics_v6,
    train_physics_v6,
)
from scripts.specworld.evaluate_physics_v6 import score_release
from scripts.specworld.lattice_batches import LatticeTape
from scripts.specworld.physics_data import REBIND
from scripts.specworld.train_physics_v6 import (
    PinnedIngress,
    checked_endpoint,
    model_for,
    read_tape,
    reader_for,
)


def regroup(panel, values):
    """Sum finite physical scan likelihoods for the same drawing and signed context."""
    if (values.shape != (2, len(panel.cell_index)) or not np.isfinite(values).all()
            or not np.array_equal(panel.rows["cell_index"].to_numpy(), np.arange(len(panel.rows)))):
        raise ValueError("lattice likelihoods do not address the held physical drawings")
    cells = panel.cell_index
    counts = np.bincount(cells, minlength=len(panel.rows))
    if len(counts) != len(panel.rows) or (counts <= 0).any():
        raise ValueError("a signed drawing is missing its physical scan likelihood")
    return panel.rows.select("panel", "bag_id", "qid", "row", "ik14").with_columns(
        pl.Series(LL, np.bincount(cells, values[0], minlength=len(panel.rows))),
        pl.Series("mean_explained", np.bincount(cells, values[1], minlength=len(panel.rows)) / counts),
        pl.Series("scan_count", counts.astype(np.uint32)),
    )


def score_panel(panel, tape, readers, ingress, capacities, workers, device):
    tape.full_order(len(panel))
    for i, shape in enumerate(tape.actual):
        lo, hi = panel.inst_off[i:i + 2]
        a, b = tape.scan_off[i:i + 2]
        if shape.instances != hi - lo or not np.array_equal(np.unique(tape.scan_ids[a:b]), np.unique(panel.i_spec[lo:hi])):
            raise ValueError("lattice projection changed a held physical tile's acquisitions")
    values = read_tape(tape, readers, workers, device=device, ingress=ingress)
    return regroup(panel, values), {
        "projection": tape.digest, "isotope_edges": tape.counts["edges"]["total"],
        "edge_overflow": 0, "hit_overflow": 0,
        "nodes": tape.counts["nodes"]["total"], "prefixes": tape.counts["prefixes"]["total"],
        "capacity": capacities,
    }


def run_score(run, geometry, data, out, workers):
    saved, _ = checked_endpoint(run, data / GUARD)
    device = training_device()
    conf = saved["config"]
    model = model_for(conf).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    bindings = {x[0].name: x[2] for x in prepare_physics_v6.held_sources(data)}
    tapes = {name: LatticeTape(geometry / name, binding) for name, binding in bindings.items()}
    capacities = lattice_capacity.rebucket_replay(tapes)
    any_tape = next(iter(tapes.values()))
    readers = reader_for(model, any_tape, device)
    ingress = PinnedIngress(any_tape)

    def perform(name, stage, _peaks):
        panel, tape = open_staged(stage), tapes[name]
        if (panel.adducts != tape.adducts or tuple(conf["adducts"]) != tape.adducts
                or not all(sh.carriers == conf["carriers"] for sh in tape.shapes)):
            raise ValueError(f"{name}: lattice replay changed the signed adduct vocabulary")
        return score_panel(panel, tape, readers, ingress, capacities[name], workers, device)

    code = tuple(Path(m.__file__) for m in (physics_lattice, lattice_geometry, lattice_batches, lattice_capacity, lattice_probe,
                                           prepare_physics_v6, train_physics_v6)) + (Path(__file__),)
    score_release(run, data, out, perform, code)


def main():
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("lattice CUDA replay requires mlq and gpuscope")
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = p.parse_args()
    run_score(args.run, args.geometry, args.data, args.out, args.workers)


if __name__ == "__main__":
    main()
