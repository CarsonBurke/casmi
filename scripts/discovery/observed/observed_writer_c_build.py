"""Build C proposal certificates and transient packed tiles from authenticated raw measurements."""

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import observed_writer_c_graph as graph
from scripts.discovery import observed_writer_control as control
from scripts.discovery.observed_bundle import require
from scripts.discovery.refit_model_data import digest


def build(root, role, pin):
    from scripts.discovery import observed_writer_c_issue as io

    report = io.read(root, "prepare", role, pin)
    req = io.load(root / "requests.npz", report["requests"])
    lex = io.plan.bank.fragments(io.BANK / "completion", io.PIN)
    if role == "test":
        cfg = io.read(root, "caps", role, "ea4d7695958b9a7494c94aba020031375ad6e89fa3f51f22eb65282cded2575f")
        require(cfg["upstream"] == pin, "changed test caps")
        plan = io.load(root / "plan.npz", report["plan"])
        require(digest(root / "caps.npy") == cfg["caps"], "changed test cap prices")
        values = np.load(root / "caps.npy", allow_pickle=False, mmap_mode="r")
        start = 0
        inventory = control.reader.Table.read(
            control.ASSET,
            control.PIN,
            control.observed_search.catalogue(),
            control.reader.exclusions([]),
            control.mount.CATALOGUE / "graph",
            control.GRAPH,
        )
        proof = None
    else:
        from scripts.discovery import analog_memory_portable_caps as caps
        from scripts.discovery import observed_writer_c_proof

        plan, values = caps.load(io.CAPS)
        start = plan.begin[io.query.DEV.index(role)]
        inventory = control.inventory(role)
        proof = observed_writer_c_proof.verify
    print("inputs ready", role, start, len(req.group), flush=True)
    with (root / "bits.u8").open("xb") as f:
        ledger = graph.build(
            lex,
            req,
            plan,
            values,
            inventory,
            grant(),
            lambda data, _: f.write(data),
            start=start,
            proof=proof,
        )
    n = len(ledger.off) - 1
    require((root / "bits.u8").stat().st_size == n * 1152, "incomplete tile output")
    return dict(
        graph=digest(graph.__file__),
        producer=digest(__file__),
        bits=digest(root / "bits.u8"),
        physical=n,
        duplicate=int(ledger.duplicate.sum()),
        positions=len(ledger.slots),
        ledger=io.save(root / "ledger.npz", **vars(ledger)),
    )
