"""Isolated parity read using H1 replay contexts and the exact live eight-row v13 issue."""

import hashlib
import json
import runpy
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

verify = runpy.run_path(str(Path(__file__).with_name("v13_portable_ion_verify.py")))
ROOT = verify["ROOT"]
checked = verify["checked"]
PIN = "812f1702e1e6e02ec3aa97dc936fcba992841f2e0ca77b1372121a4f09391f38"


def install(name, pin):
    folder = ROOT / name
    spec = json.loads(checked(folder / "release.json", pin).read_bytes())
    for file, sha in spec["files"].items():
        checked(folder / "ion" / file, sha)
    weights = checked(folder / "triad.pt", spec["weights"]["sha256"])
    sys.path.insert(0, str(folder))
    return weights


def profile(weights, device):
    import torch
    from ion import geometry, runtime
    from ion.atom_quadrature import addresses

    raw, query, live, per, idx, *_ = verify["inputs"]()
    start = perf_counter()
    d1, real = [runtime.prefix(t, t["score"].to_numpy()) for t in (per, live)]
    np.testing.assert_array_equal(d1.qids, real.qids)
    keep, m = runtime.measurements(raw, query, d1.qids)
    np.testing.assert_array_equal(keep, np.arange(8))
    position = addresses(m.owner_offsets, m.peak_off, m.mz, m.intensity, m.pmz, m.charge)
    if position.shape != (8, 8, 128, 2) or position.min() < 0:
        raise ValueError("quadrature")
    names = {}

    def mapping(head):
        return np.array([names.setdefault(s, len(names)) for s in head.smiles], np.int64)[head.positions]

    slots = np.concatenate([mapping(head) for head in (real, d1)])
    pre = perf_counter()
    table = geometry.build(list(names), slots, device=device)
    lengths = table.lengths(torch.as_tensor(slots.flatten(), device=device)).cpu().numpy()
    if lengths.min() <= 0 or lengths.max() > 128:
        raise ValueError("unavailable drawings")
    ready = perf_counter()
    x = runtime.restore(weights, device)
    if device == "cuda":
        torch.cuda.synchronize()
    engine = perf_counter()
    doc = dict(
        drawings=len(names),
        minimum=int(lengths.min()),
        maximum=int(lengths.max()),
        graph_paths=len(table.physical[1][0].mass),
        scans=len(m.scan),
        peaks=len(m.mz),
        setup=pre - start,
        geometry=ready - pre,
        restore=engine - ready,
    )
    print(doc, flush=True)
    if device == "cuda":
        doc["performance"] = benchmark(x, table, m, slots, real, d1, idx, weights)
    return doc


def compare(signed, live, price):
    a, b = (np.argsort(-(price + 0.25 * z[1]), axis=1, kind="stable") for z in (signed, live))
    gap = (live - signed).astype(float)
    return dict(
        maximum=np.abs(gap).max(axis=(1, 2)).tolist(),
        rms=np.sqrt(np.square(gap).mean(axis=(1, 2))).tolist(),
        shifted_positions=int((a != b).sum()),
        changed_heads=int((a[:, 0] != b[:, 0]).sum()),
    )


def legacy(model, table, physical, positions, anchor):
    """Unmodified signed seven-arm issuer with its native weak-control reader."""
    import ast
    from types import SimpleNamespace as Namespace

    import torch
    from ion import atom_ion, atom_quadrature, contest, endpoint, triad
    from ion.scans import require

    source = Path("scripts/discovery")
    env = dict(
        np=np,
        torch=torch,
        triad=triad,
        quadrature=atom_quadrature,
        require=require,
        shared=Namespace(),
        layout=Namespace(
            base=Namespace(BUCKETS=(24, 32, 48, 64, 96, 112)),
            WIDTH=15,
            council=Namespace(reader=endpoint),
            add_prior=contest.add_prior,
        ),
        names=lambda _: tuple(range(7)),
        contest=Namespace(NAMES=tuple(range(7))),
    )
    for file, pin, keys in (
        ("atom_weak", "5398cc33a70435997920cf4c8fda1c908ad0924db6b1e1af23ff11d9c4f3cc4f", {"Reader"}),
        ("atom_ion_issue", "635bde3a3d994c196a093080573cd58b3cfad5f2d1f2befd4f3d9ddee41af46d", {"encode"}),
        (
            "atom_council_issue",
            "8372f55a132238f66336c7ea6cef63ffb92d8da205d0291771d933376a9b8a17",
            {"validate_positions"},
        ),
        (
            "atom_challenge_issue",
            "e6b5c120ee21e6bcd57b92344babc59f6bdb9ddaf4d8617d42ed2c8dd79ce667",
            {"responses", "panel_identity", "predict"},
        ),
    ):
        p = checked(source / (file + ".py"), pin)
        tree = ast.parse(p.read_bytes())
        tree.body = [n for n in tree.body if getattr(n, "name", None) in keys]
        exec(compile(tree, str(p), "exec"), env)
    env["shared"].validate_positions = env["validate_positions"]
    env["sha"] = lambda x: hashlib.sha256(x.tobytes()).hexdigest()
    reader = env["Reader"](atom_ion.AtomIon())
    reader.load_state_dict(model.state_dict())
    reader.eval().requires_grad_(False).cuda()
    address = torch.as_tensor(positions.ravel(), device="cuda")
    native = Namespace(
        lengths=lambda i: table.lengths(address[i]), gather=lambda i, length: table.gather(address[i], length)
    )
    ids = np.arange(positions.size, dtype=np.int64).reshape(positions.shape)
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            views = env["encode"](reader, physical)
        return env["predict"](None, reader, Namespace(valid=ids >= 0), views, native, ids, anchor)[[0, 2]]


def benchmark(x, table, m, slots, real, d1, idx, weights):
    import torch
    from ion import runtime

    root = ROOT.parent / "discovery_atom_weak_20261212"
    proof = json.loads(checked(root / "issue.json", verify["WEAK"]).read_bytes())
    with np.load(checked(root / "prices.npz", proof["sha256"])) as tape:
        signed = tape["h1"][[0, 2]][:, idx]
    perf = {}

    def run(label, head, pos, dtype):
        torch.cuda.synchronize()
        start = perf_counter()
        z = runtime.predict(x, table, m, pos, head.anchor, dtype=dtype)
        perf[label] = perf_counter() - start
        print(label, perf[label], flush=True)
        return z

    old = run("cold_bf16", d1, slots[8:], torch.bfloat16)
    use = run("live_bf16", real, slots[:8], torch.bfloat16)
    half = run("live_fp16", real, slots[:8], torch.float16)
    perf["allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    perf["reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    verify_live = legacy(x, table, m, slots[:8], real.anchor)
    perf["reference_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    perf["d1"] = compare(signed, old, d1.anchor)
    perf["live"] = compare(verify_live, use, real.anchor)
    perf["precision"] = compare(use, half, real.anchor)
    perf["updates"] = [
        int(np.count_nonzero(real.delta(np.zeros(real.rows.max() + 1), value[1]))) for value in (use, half)
    ]
    print(perf, flush=True)
    return perf


def publish(name, pin, device):
    usage = verify["initialize"]()
    with usage.Scope() as scope:
        weights = install(name, pin)
        report = profile(weights, device)
    path = ROOT / name / (device + ".json")
    with path.open("x") as f:
        json.dump(
            dict(
                pin=pin,
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope=scope.report(),
                process=usage.process(),
                report=report,
                allow_promotion=False,
                allow_evaluation=False,
            ),
            f,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    print(path, hashlib.sha256(path.read_bytes()).hexdigest(), scope.report(), usage.process())


if __name__ == "__main__":
    publish(
        sys.argv[2] if len(sys.argv) > 2 else "candidate",
        sys.argv[3] if len(sys.argv) > 3 else PIN,
        sys.argv[1],
    )
