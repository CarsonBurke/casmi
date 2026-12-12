"""Repeat a signed contrast intervention at one attention block with the other block free."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import response_judge_forward as control
from scripts.v34 import activations as probes
from scripts.v34 import activations_patch as study
from scripts.v34 import activations_read as replay
from scripts.v34 import fit_response as fit

PATCH = "2e719f91e7a6ce47ef4458e78186e5244afee493716007cb5ba0dd2d6163c973"
OUT = replay.OUT.with_name("cascade.json")


class AtBlock:
    """Expose one hook location while executing the entire unchanged network."""

    def __init__(self, reader, index):
        self.exchange = (reader.exchange[index],)
        self.reader = reader

    def __call__(self, *args):
        return self.reader(*args)


def cascade(reader, donor, inputs):
    """Capture both endpoints once, then intervene in each mediator separately."""
    a, base = study.capture(reader, inputs)
    b, changed = study.capture(donor, inputs)
    require(len(base) == len(changed) == 2, "expected two attention blocks")
    out = []
    for i in range(2):
        models = (AtBlock(reader, i), AtBlock(donor, i))
        layers = []
        for code in range(1, 7):
            qk = changed[i] if code & 2 else base[i]
            v = changed[i] if code & 4 else base[i]
            layers.append(study.patch(models[code & 1], inputs, [qk], [v]))
        out.append(torch.stack([a, *layers, b]))
    return torch.stack(out)


@torch.inference_mode()
def run():
    prior = json.loads(checked(replay.OUT, study.PRIOR).read_bytes())
    patch = json.loads(checked(study.OUT, PATCH).read_bytes())
    checked(Path(study.__file__), patch["source"])
    for src in (probes, replay):
        checked(Path(src.__file__), prior["sources"][Path(src.__file__).name])
    reader, off, q, blocks, held, near, raw = replay.load()
    donor = probes.ablate(reader, probes.GROUPS["nonphysical"], 0.5)
    sections = []
    ids = np.flatnonzero(near)
    for start in range(0, len(ids), replay.BLOCK):
        inputs = study.gather(blocks, off, q, ids[start : start + replay.BLOCK])
        sections.append(cascade(reader, donor, inputs).view(2, 8, -1, 2).numpy())
    grids = np.concatenate(sections, axis=2).astype(float)
    tape, _, masks, _, sig = control.load()
    require(sig == prior["signatures"], "different signed inputs")
    np.testing.assert_array_equal(near[held], masks["near"])
    np.testing.assert_array_equal(np.sign(grids[0, 0, held[near]]), np.sign(tape["full"][masks["near"]]))
    output = dict(prior=PATCH, source=fit.digest(__file__), groups={})
    for group, mask in (("near", held[near]), ("fit_near", ~held[near])):
        output["groups"][group] = {}
        for name, t in zip(("first", "second"), grids, strict=True):
            table = t[:, mask]
            values = {"cpu": table[0], "folda": raw[near][mask]}
            for code in range(1, 8):
                key = "_".join(k for i, k in enumerate(study.ROUTES) if code & (1 << i))
                values[key] = table[code]
            rows = replay.report_group(values)
            for source, ref in (("cpu", "cpu"), ("local_routing_values", "half_nonphysical")):
                for metric in ("single", "both", "exchange", "repeated"):
                    require(
                        rows[source][metric] == prior["groups"][group][ref][metric], "different endpoints"
                    )
            output["groups"][group][name] = dict(effects=study.explain(table), rows=rows)
    return output


if __name__ == "__main__":
    require(not OUT.exists(), "already issued")
    torch.set_num_threads(grant())
    with Scope() as scope:
        output = run()
    output.update(scope=scope.report(), usage=process())
    with OUT.open("x") as file:
        json.dump(output, file, allow_nan=False, indent=2)
    print(fit.digest(OUT), output["usage"], output["scope"])
