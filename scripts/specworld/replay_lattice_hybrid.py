"""Score the v8 frozen-v5 hybrid on the registered held lanes and fixed H1 slate."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
from torch import nn

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import training_device
from scripts.forward_v3.score import LL
from scripts.fwd_gap.fit_eval import GUARD
from scripts.path_ion_fit.inputs import open_staged
from scripts.specworld import lattice_hybrid_tape, train_lattice_hybrid
from scripts.specworld.evaluate_physics_v6 import score_release
from scripts.specworld.lattice_batches import LatticeTape
from scripts.specworld.lattice_capacity import rebucket_replay
from scripts.specworld.lattice_replay import regroup
from scripts.specworld.physics_data import REBIND
from scripts.specworld.prepare_physics_v6 import held_sources
from scripts.specworld.replay_reach_h1 import fixed_inputs
from scripts.specworld.score_union_physics_v5 import H1_ROOT, H1_STOCK
from scripts.specworld.train_physics_v6 import PinnedIngress, read_tape, reader_for

IDENTITY = ("bag_id", "qid", "row", "ik14")


class ResidualReadout(nn.Module):
    """Return the additive term without rounding through the frozen score."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        result = self.model(batch)
        return {"spec_ll": result["residual_ll"], "signal_tic": result["signal_tic"]}

def frozen_archive(data, lane):
    directory = check_unsealed(data / H1_STOCK / "eval")
    path = check_unsealed(directory / "report.json")
    report = json.loads(path.read_text())
    if report["checkpoint"]["sha256"] != lattice_hybrid_tape.V5_SHA:
        raise ValueError("archived drawing scores do not use the frozen v5 checkpoint")
    return require_digest(check_unsealed(directory / f"{lane}.parquet"), report["outputs"][f"{lane}.parquet"])


def parity(current, control):
    a = np.asarray(current, dtype=np.float64)
    b = np.asarray(control, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("hybrid comparison lost a frozen v5 score")
    delta = np.abs(a - b)
    return {"max_abs": float(delta.max()), "p95_abs": float(np.quantile(delta, .95)),
            "median_abs": float(np.median(delta)), "rows": len(delta)}


def score_held(args, model, config, device):
    base = {path.name: LatticeTape(args.geometry / path.name, binding)
            for path, _, binding in held_sources(args.data)}
    capacities = rebucket_replay(base)
    tapes = {name: lattice_hybrid_tape.HybridTape(tape, args.cut / name, args.native / name)
             for name, tape in base.items()}
    if any(tape.adducts != tuple(config["adducts"]) for tape in tapes.values()):
        raise ValueError("hybrid changed the held acquisition vocabulary")
    first = next(iter(tapes.values()))
    readers = reader_for(ResidualReadout(model).eval(), first, device)
    ingress = PinnedIngress(first)

    def perform(name, stage, _):
        panel, tape = open_staged(stage), tapes[name]
        tape.base.full_order(len(panel))
        values = read_tape(tape, readers, args.workers, device=device, ingress=ingress)
        frozen = regroup(panel, np.stack((tape.native_arrays["v5_ll"], values[1])))
        ref = pl.read_parquet(frozen_archive(args.data, name), columns=[*IDENTITY, "scan_count", "physics"])
        pairs = frozen.join(ref, on=IDENTITY, validate="1:1")
        if (len(pairs) != len(frozen) or len(frozen) != len(ref)
                or not pairs["scan_count"].equals(pairs["scan_count_right"], check_dtypes=False)):
            raise ValueError(f"{name}: changed exact v5 drawing or scan scope")
        residual = regroup(panel, values)
        released = residual.join(ref.drop("scan_count"), on=IDENTITY, validate="1:1", maintain_order="left")
        released = released.with_columns((pl.col(LL) + pl.col("physics")).alias(LL)).drop("physics")
        return released, {
            "geometry": tape.base.digest, "cut": tape.digest, "native": tape.native_digest,
            "capacity": capacities[name], "isotope_edges": tape.base.counts["edges"]["total"],
            "edge_overflow": 0, "hit_overflow": 0, "baseline_parity": parity(pairs[LL], pairs["physics"]),
            "mean_uncovered_tic": float(values[1].mean(dtype=np.float64)),
        }

    code = (Path(__file__), Path(train_lattice_hybrid.__file__), Path(lattice_hybrid_tape.__file__))
    score_release(args.run, args.data, args.out, perform, code)


def score_h1(args, model, config, device):
    _, _, base, offers, cells, v5 = fixed_inputs(args.data, args.geometry)
    if tuple(config["adducts"]) != base.adducts:
        raise ValueError("hybrid K512 vocabulary differs from frozen held input")
    rebucket_replay({"h1-k512": base})
    tape = lattice_hybrid_tape.HybridTape(base, args.cut, args.native)
    ll, tic = read_tape(tape, reader_for(ResidualReadout(model).eval(), tape, device), args.workers, device=device)
    scores = np.bincount(cells, ll, minlength=len(offers))
    baseline = np.bincount(cells, tape.native_arrays["v5_ll"], minlength=len(offers))
    control = pl.read_parquet(v5)
    if not offers.equals(control.select(offers.columns)) or len(ll) != len(cells):
        raise ValueError("hybrid changed a signed H1 drawing or acquisition")
    args.out.mkdir(parents=True)
    output = args.out / "scores.parquet"
    offers.with_columns(pl.Series("score", control["right_physics_v5"].to_numpy() + scores)).write_parquet(output)
    report = {"scores": receipt.file_digest(output), "projection": tape.digest, "native": tape.native_digest,
              "checkpoint": receipt.file_digest(args.run / "ema_fixed.pt"),
              "baseline_parity": parity(baseline, control["right_physics_v5"]),
              "mean_uncovered_tic": float(tic.mean(dtype=np.float64))}
    receipt.write(args.out / "manifest.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=("held", "h1-k512"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    for name in ("run", "geometry", "cut", "native", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, check_unsealed(value))
    proof = args.data / H1_ROOT / "physics-v5/device-rebind.json" if args.lane == "h1-k512" else REBIND
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(check_unsealed(proof)))
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("hybrid CUDA replay requires mlq and gpuscope")
    saved = train_lattice_hybrid.qualified(args.run, args.data / GUARD)
    config = saved["config"]
    device = training_device()
    model = train_lattice_hybrid.make_model(config).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    (score_h1 if args.lane == "h1-k512" else score_held)(args, model, config, device)


if __name__ == "__main__":
    main()
