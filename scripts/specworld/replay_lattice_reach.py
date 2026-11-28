"""Score the five registered outer lanes with the plateau-selected reachable lattice."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from casmi import receipt
from casmi.forward.model import ForwardConfig
from casmi.specworld import lattice_reachability
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import training_device
from scripts.fwd_gap.fit_eval import GUARD
from scripts.path_ion_fit.inputs import open_staged
from scripts.specworld import lattice_reach_tape, prepare_lattice_reach, train_lattice_reach
from scripts.specworld.evaluate_physics_v6 import score_release
from scripts.specworld.lattice_batches import LatticeTape
from scripts.specworld.lattice_capacity import rebucket_replay
from scripts.specworld.lattice_replay import regroup
from scripts.specworld.physics_data import REBIND
from scripts.specworld.prepare_physics_v6 import held_sources
from scripts.specworld.train_physics_v6 import PinnedIngress, read_tape, reader_for


def score(args):
    saved = train_lattice_reach.checked_reachable_endpoint(args.run, args.data / GUARD)
    conf = saved["config"]
    device = training_device()
    model = lattice_reachability.ReachableLatticePhysics(
        ForwardConfig(**conf["model"]), n_carriers=conf["carriers"],
    ).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    base = {path.name: LatticeTape(args.geometry / path.name, binding)
            for path, _, binding in held_sources(args.data)}
    capacities = rebucket_replay(base)
    tapes = {name: lattice_reach_tape.ReachTape(tape, args.cut / name) for name, tape in base.items()}
    if any(tape.adducts != tuple(conf["adducts"]) for tape in tapes.values()):
        raise ValueError("held fill has a different adduct vocabulary")
    first = next(iter(tapes.values()))
    readers = reader_for(model, first, device)
    ingress = PinnedIngress(first)

    def perform(name, stage, _):
        panel, tape = open_staged(stage), tapes[name]
        tape.base.full_order(len(panel))
        values = read_tape(tape, readers, args.workers, device=device, ingress=ingress)
        return regroup(panel, values), {
            "geometry": tape.base.digest, "cut": tape.digest, "capacity": capacities[name],
            "edge_overflow": 0, "hit_overflow": 0,
            "isotope_edges": tape.base.counts["edges"]["total"],
        }

    sources = tuple(Path(module.__file__) for module in (
        lattice_reachability, lattice_reach_tape, prepare_lattice_reach, train_lattice_reach,
    )) + (Path(__file__),)
    score_release(args.run, args.data, args.out, perform, sources)


def main():
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("reachable lattice replay requires mlq and gpuscope")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "geometry", "cut", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = p.parse_args()
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, check_unsealed(v))
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    score(args)


if __name__ == "__main__":
    main()
