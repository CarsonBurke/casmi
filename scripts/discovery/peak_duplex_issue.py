"""Two learned conditional readers share a single replay of 40469 on Duplex candidates."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from casmi import usage
from casmi.inverse import peak_reprice
from scripts.discovery import (
    directed_peak_inputs,
    directed_peak_issue,
    peak_graph_marks,
    peak_multiplicity_issue,
)
from scripts.discovery import peak_duplex_inputs as layout
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = layout.ROOT
writer = layout.writer
physics = writer.physics
GEOMETRY = "b2e5b3e57a08621386796d3d132efcaf20aa28cb1366b8f5f79444b1af224361"
FITS = dict(
    directed="09762ce5a695ab896be8f6bf40c3bd24e0aeb9658537ea57a353d9b0e4621d24",
    counts="3882abcc92e56b31e0f0df058abf2afa96a1334988ca636bbfff327f04f82459",
)
PAIRS = tuple(
    (a + policy, b + policy)
    for policy in ("db", "external")
    for a, b in (("directed_", ""), ("counts_", ""), ("directed_", "counts_"))
)


def read(pack, net, directed, counts):
    v = pack.virtual
    ids = iter(pack.rows)
    ions = torch.as_tensor(v.source.values, device="cuda").index_select(
        0, torch.as_tensor(v.owner, device="cuda")
    )
    invalid = torch.zeros((), device="cuda", dtype=torch.bool)
    states = []

    def step(b):
        rows = next(ids)
        physical = net(*b.arguments("combined"))
        marks = net.marks.half().float()
        src, _, _, second = b.physical
        state = states.pop()
        assignments, bad = directed_peak_inputs.project(state, src[0], second.batch, len(rows))
        n = assignments[..., 0].float() / 16
        sites = assignments[..., 1:].bfloat16() / 127
        invalid.logical_or_(bad | ((marks > 0) != (n > 0).any(-1)).any())
        x = ions.index_select(0, rows)
        live = (x[..., 0] > 0).any(1)
        # A blank row never receives evidence. Keep all transient denominators finite.
        x[:, 0, 0].masked_fill_(~live, 1.0)
        a, _ = directed(x, sites, n, marks)
        c, _ = counts(x, None, n, marks)
        return torch.stack((physical, a.masked_fill(~live[:, None], 0), c.masked_fill(~live[:, None], 0)))

    def capture(_module, _args, output):
        states.append(output)

    with net.graph.register_forward_hook(capture):
        result = pack.evaluate(step, native_bf16=True)
    require(not states and not invalid.item() and next(ids, None) is None, "misaligned contact stream")
    return result


def prices(p, delta):
    rows = {}
    for key in ("db", "external"):
        z = getattr(p, key)
        rows[key] = z
        for tag, values in zip(FITS, delta, strict=True):
            rows[tag + "_" + key] = peak_reprice.reprice(z, p.group, values)
    return rows


@torch.no_grad()
def run():
    path = ROOT / "geometry.json"
    require(digest(path) == GEOMETRY, "different geometry")
    tasks, joint, effects = layout.upstream()
    require(json.loads(path.read_bytes())["tiles"] == tasks, "different tasks")
    raw = io.load(writer.ROOT / "writer_effects.npz", effects["payload"])
    physics.reader.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    reference, settings = physics.reader.state()
    require(settings == effects["settings"], "different scalar")
    net = peak_graph_marks.Reader("scalar")
    net.load_state_dict(reference.state_dict())
    net.eval().cuda()
    directed = directed_peak_issue.reader(FITS["directed"])
    counts = peak_multiplicity_issue.reader(FITS["counts"])
    reports = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        for role in io.ROLES:
            db, x, p = writer.sealed(role, layout.PIN)
            record, fields = physics.scans.columns(role)
            scan = fields["features"].read()[0]
            require(sha(db.owners) == record["roster"] and sha(db.values) == record["values"], "changed scan")
            batches = []

            def fetch(key, role=role):
                return pool.submit(inputs.unpack, ROOT / role, key, tasks[role][key])

            keys = ("db", *inputs.STAGES)
            pending = fetch(keys[0])
            for i, key in enumerate(keys):
                v, pair, marks, g = pending.result()
                if i + 1 < len(keys):
                    pending = fetch(keys[i + 1])
                expected = db.absolute if i == 0 else getattr(raw, role + "_" + key)
                require(np.array_equal(v.source.values, db.values), "wrong original measurements")
                packed = physics.device.Pack(v, pair, scan, marks, g)
                out = read(packed, net, directed, counts)
                err = np.max(abs(out[0] - expected))
                require(err == 0, f"wrong scalar witness {role}/{key} {err}")
                batches.append(out[1:])
                print(role, key, err, torch.cuda.max_memory_reserved() / 2**30, flush=True)
                del packed, v, pair, marks, g
            delta = np.concatenate(batches, axis=2)
            rows = prices(p, delta)
            reports[role] = dict(
                payload=io.save(ROOT / role / "readers.npz", delta=delta, **rows),
                group=sha(p.group),
                owners=sha(db.owners),
                index=sha(x.index),
                sid=sha(db.sid),
            )
    return dict(
        reports=reports,
        program=digest(__file__),
        pricing=digest(peak_reprice.__file__),
        pairs=PAIRS,
        geometry=GEOMETRY,
        base=layout.PIN,
        fits=FITS,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        record = run()
    io.publish(ROOT / "issue.json", scope, **record)
