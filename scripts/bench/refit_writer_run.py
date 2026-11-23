"""Resume one guarded writer phase, with a weight-only handoff at each archived endpoint."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from casmi import receipt
from casmi.aligned import wtrain
from casmi.aligned.pack import WriterPack
from casmi.aligned.writer import Writer, config_of
from casmi.cache import locked
from casmi.checkpoint import save_atomic
from casmi.training import EMA
from scripts.bench.refit_writer import PHASES, SEED
from scripts.bench.refit_writer_synth import parents, verify


def kept_endpoint(path: Path, out: Path, step: int, cohort: str) -> dict:
    """Export only endpoint EMA weights. A new phase has a fresh optimizer and cursor zero."""
    state = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    if state["step"] != step or state["holdout"] != cohort or state["cursor"] != step:
        raise ValueError("the guarded writer endpoint does not match its registered update or cursor")
    from casmi.denovo.tokens import Vocab

    vocab = Vocab(tuple(state["vocab"]))
    config = config_of(state["config"])
    model = Writer(config, vocab)
    model.load_state_dict(state["model"], strict=True)
    ema = EMA(list(model.parameters()), 0.0)
    ema.load_state_dict(state["ema"])
    with ema.applied():
        save_atomic({"step": step, "holdout": cohort, "model": model.state_dict(), "config": state["config"],
                     "vocab": state["vocab"]}, out)
    return receipt.file_digest(out)


def recipe(phase, synth: Path, init: Path | None) -> wtrain.Recipe:
    fields = {"synth": str(synth), "seed": SEED, "np_share": phase.np_share, "workers": phase.workers,
              "eval_every": 1000, "keep_every": phase.updates}
    if phase.name == "ws0":
        if init is not None:
            raise ValueError("the fresh writer trunk prohibits inherited weights")
        fields |= {"steps": 30_000, "warmup": 500, "ema_steps": 2000}
    else:
        if init is None:
            raise ValueError("a guarded later phase needs its own completed predecessor")
        fields |= {"steps": 3000, "warmup": 100, "lr": 0.0002, "muon_lr": 0.0035, "ema_steps": 300,
                   "init": str(init)}
    return wtrain.Recipe(**fields)


def input_state(prepared: Path, forward: Path, forward_run: Path, synth: Path) -> tuple[dict, dict]:
    plan, _, parents_binding = parents(prepared, forward, forward_run)
    path = synth / "manifest.json"
    ions = json.loads(path.read_text())
    if ions["binding"] != parents_binding:
        raise ValueError("the writer ion projection was staged for another guarded run")
    for name, expected in ions["outputs"].items():
        verify(synth / name, expected)
    for pack in ("wpack", "wpack2"):
        names = {f"{s}.npy": prepared / "acquisition" / f"{s}.npy" for s in
                 ("rows", "cond_ce", "cond_energies", "cond_adduct", "cond_pmz", "adduct_line")}
        names |= {name: synth / name for name in ions["outputs"]}
        names["eligible.npy"] = prepared / f"{pack}_eligible.npy"
        for name, exact in names.items():
            if (synth / pack / name).resolve() != exact.resolve(strict=True):
                raise ValueError(f"{pack} ion view points outside its source-bound arrays: {name}")
    root = Path(wtrain.__file__).resolve().parents[1]
    source = {name: receipt.file_digest(root / name) for name in
              ("aligned/wtrain.py", "aligned/writer.py", "aligned/wdata.py", "aligned/pack.py", "aligned/score.py",
               "denovo/model.py", "transformer.py", "training.py", "optim.py", "checkpoint.py", "cuda_graph.py")}
    source["writer_run"] = receipt.file_digest(Path(__file__))
    return plan, {"synth": receipt.file_digest(path), **parents_binding, "writer_source": source}


def run_phase(prepared: Path, forward: Path, forward_run: Path, synth: Path, root: Path, index: int,
              minutes: float) -> dict:
    phase = PHASES[index]
    out = root / phase.name
    with locked(root / ".writer-run.lock"):
        plan, binding = input_state(prepared, forward, forward_run, synth)
        init = None
        if index:
            previous = root / PHASES[index - 1].name
            seal = json.loads((previous / "complete.json").read_text())
            if seal["inputs"] != binding or seal["step"] != PHASES[index - 1].updates:
                raise ValueError("the preceding writer phase has another clean lineage")
            init = verify(previous / "handoff.pt", seal["handoff"])
        effective = recipe(phase, synth / phase.pack, init)
        line = {"inputs": binding, "recipe": asdict(effective), "endpoint": phase.updates,
                "init": receipt.file_digest(init) if init else None}
        out.mkdir(parents=True, exist_ok=True)
        claim = out / "lineage.json"
        if not claim.exists() and any(out.iterdir()):
            raise ValueError("the intended writer directory is already in use by another run")
        receipt.require(claim, line)
        last, status = out / "last.pt", out / "status.json"
        best = out / "best.pt"
        if not last.exists():
            if status.exists() or (best.exists() and init is None):
                raise ValueError("a guarded writer run is missing its durable resume state")
            if best.exists():
                initial = torch.load(best, mmap=True, map_location="cpu", weights_only=False)
                if initial["step"] != 0 or initial["holdout"] != plan["cohort_sha256"]:
                    raise ValueError("the writer zero-progress selection does not belong to this clean phase")
        def progress() -> tuple[int, bool]:
            state = torch.load(last, mmap=True, map_location="cpu", weights_only=False)
            if state["holdout"] != plan["cohort_sha256"] or state["recipe"] != asdict(effective):
                raise ValueError("the writer resume state belongs to a different guarded phase")
            return state["step"], bool(state["culled"])

        step, culled = progress() if last.exists() else (0, False)
        if step < phase.updates:
            if culled:
                return {"phase": phase.name, "step": step, "culled": True, "completed": False}
            torch.manual_seed(SEED)
            wtrain.run(argparse.Namespace(pack=prepared / phase.pack, out=out, steps=0, until=phase.updates,
                                          minutes=minutes, config=None, recipe=json.dumps(asdict(effective))))
            step, culled = progress()
            if step != phase.updates:
                return {"phase": phase.name, "step": step, "culled": culled, "completed": False}
        pack = WriterPack(prepared / phase.pack)
        cohort = plan["cohort_sha256"]
        selected = torch.load(best, mmap=True, map_location="cpu", weights_only=False)
        if (pack.holdout["sha256"] != cohort or selected["holdout"] != cohort
                or not int(index == 0) <= selected["step"] <= step):
            raise ValueError("the writer best checkpoint does not bind the clean selection population")
        end = out / f"step{step}.pt"
        report = {"phase": phase.name, "inputs": binding, "step": step, "completed": True,
                  "guarded_best": receipt.file_digest(best), "selected_step": selected["step"],
                  "handoff": kept_endpoint(end, out / "handoff.pt", step, cohort)}
        receipt.write(out / "complete.json", report)
        return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--forward", type=Path, required=True)
    ap.add_argument("--forward-run", type=Path, required=True)
    ap.add_argument("--ions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", choices=[p.name for p in PHASES], required=True)
    ap.add_argument("--minutes", type=float, default=11.0)
    args = ap.parse_args()
    if not 0 < args.minutes <= 12:
        ap.error("writer training must leave a durable-checkpoint margin in a 15-minute lease")
    index = next(i for i, p in enumerate(PHASES) if p.name == args.phase)
    paths = tuple(p.resolve() for p in (args.prepared, args.forward, args.forward_run, args.ions, args.out))
    print(json.dumps(run_phase(*paths, index=index, minutes=args.minutes), indent=2))


if __name__ == "__main__":
    main()
