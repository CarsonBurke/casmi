"""Issue held-family scores for every returned structure, then seal before attaching answers."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import refit_model, rel_issue, rel_reader_data, rel_reader_fit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = rel_reader_fit.ROOT / "issue"
ARMS = (*rel_reader_fit.ARMS, "sites", "scans")
BATCH = 256


@dataclass(frozen=True, eq=False, slots=True)
class Tape:
    menu: str
    sha256: str
    arms: tuple[str, ...]
    logits: np.ndarray
    miss: np.ndarray


def binding(fit):
    n, _, valid = rel_issue.POPULATION["receiver"]
    return dict(
        schema="casmi.discovery.rel-reader-issue.v1",
        fit=fit,
        projection=rel_issue.STRUCTURE,
        tape=rel_issue.RELEASE,
        arms=list(ARMS),
        upstream=rel_reader_data.binding("receiver"),
        shape=[len(ARMS), n, rel_issue.DEPTH],
        valid=valid,
        batch=BATCH,
        issuer=data.digest(__file__),
        trainer=data.digest(rel_reader_fit.__file__),
        allow_promotion=False,
    )


def check(logits, miss, available):
    require(
        logits.dtype == miss.dtype == np.float32
        and logits.shape == (len(ARMS), *available.shape)
        and miss.shape == logits.shape[:2]
        and np.isfinite(miss).all()
        and np.isfinite(logits[:, available]).all()
        and np.isneginf(logits[:, ~available]).all(),
        "invalid decision scores",
    )


@torch.inference_mode()
def predict(models, table):
    require(
        tuple(models) == rel_reader_fit.ARMS and all(not m.training for m in models.values()),
        "invalid reader",
    )
    z = torch.empty((len(ARMS), len(table), rel_issue.DEPTH), device="cuda")
    miss = torch.empty(z.shape[:2], device=z.device)
    left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    left.record()
    for a in range(0, len(table), BATCH):
        section = slice(a, a + BATCH)
        x = table.batch(section)
        for j, name in enumerate(ARMS):
            model = models[name] if name in models else models["joint"]
            mode = "none" if name in models else name
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z[j, section], miss[j, section] = model.read(*x, intervention=mode)
    right.record()
    logits, outside = z.cpu().numpy(), miss.cpu().numpy()
    check(logits, outside, table.live.cpu().numpy())
    return logits, outside, left.elapsed_time(right) / 1e3


def publish(fit, scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "reader scores already issued")
    refit_model.configure()
    proof = binding(fit)
    start = perf_counter()
    models = rel_reader_fit.load(fit)
    table = rel_reader_data.Table("receiver")
    prep = perf_counter() - start
    logits, miss, seconds = predict(models, table)
    require(proof == binding(fit), "changed input policy")
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp) / "tape"
        stage.mkdir()
        logits.tofile(stage / "logits")
        miss.tofile(stage / "miss")
        doc = dict(
            binding=proof,
            inputs=table.proof,
            logits=data.sha(logits),
            miss=data.sha(miss),
            compute_s=seconds,
            preparation_s=prep,
            elapsed_s=perf_counter() - start,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "scores.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print("Issued", data.digest(ROOT / "scores.json"), json.dumps(doc, allow_nan=False))


def load(pin, fit):
    require(
        ROOT.resolve() == Path.cwd() / ROOT
        and {p.name for p in ROOT.iterdir()} == {"logits", "miss", "scores.json"}
        and all(not p.is_symlink() and p.stat().st_nlink == 1 and p.is_file() for p in ROOT.iterdir()),
        "untrusted tape",
    )
    raw = (ROOT / "scores.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed score receipt")
    doc = json.loads(raw)
    proof = binding(fit)
    require(doc["binding"] == proof, "wrong tape provenance")
    rel_reader_fit.verify(fit)
    menu = rel_issue.load_receiver()
    require(
        doc["inputs"]["owners"] == data.sha(menu.owners)
        and doc["inputs"]["menu"] == menu.sha256
        and doc["inputs"]["n"] == len(menu.owners)
        and all(doc["inputs"][k] == v for k, v in proof["upstream"].items())
        and int(menu.valid.sum()) == proof["valid"],
        "wrong owner or menu axis",
    )

    def array(name, shape):
        path = ROOT / name
        require(path.stat().st_size == int(np.prod(shape)) * 4, "wrong tape length")
        blob = path.read_bytes()
        require(hashlib.sha256(blob).hexdigest() == doc[name], "altered tape")
        return np.frombuffer(blob, "<f4").reshape(shape)

    logits = array("logits", proof["shape"])
    miss = array("miss", proof["shape"][:2])
    check(logits, miss, menu.valid)
    return Tape(menu.sha256, pin, ARMS, logits, miss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    with usage.Scope() as scope:
        publish(parser.parse_args().fit, scope)
