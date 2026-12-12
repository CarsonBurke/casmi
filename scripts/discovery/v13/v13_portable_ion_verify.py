"""Check the portable reader in isolation with sealed H1 offers and original peak rows."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("data/tmp/discovery_v13_portable_ion_20261212").resolve()
DATA = ROOT.parent
FROZEN = Path("data/kaggle/casmi-v13-v8contract/src").resolve()
LIVE = DATA / "v13_v8contract_ship_20261205/h1_8q_2shard/v8_work/out"
TEST = DATA / "lead/h1e2e"
MODEL = "0a50731705d09fbd432946ac7b5d06501d9fedaf910e5afd876dff14ce77acef"
WEAK = "cf3d954bf6c70e0b2edb98868b8754ae11ac655dd591d5c9fd09fb93e6692a0e"


def checked(path, pin):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin:
            raise ValueError(str(path))
    return path


def initialize():
    if not sys.flags.isolated or "casmi" in sys.modules:
        raise ValueError("use python -I")
    os.environ.update(CASMI_SRC=str(FROZEN), CASMI_CACHE_ROOT=str(Path("data/cache").resolve()))
    sys.path[:0] = [str(ROOT), str(FROZEN)]
    doc = json.loads(checked(ROOT / "model.json", MODEL).read_bytes())
    checked(ROOT / "triad.pt", doc["weights"]["sha256"])
    for name, pin in doc["files"].items():
        checked(ROOT / "ion" / name, pin)
    from casmi import usage

    if not Path(usage.__file__).is_relative_to(FROZEN):
        raise ValueError("shadowed")
    return usage


def inputs():
    raw = checked(
        TEST / "mount/test.parquet", "0614e9997c01f7d35ccda995f8255b550316bb983291460d2942da957747956b"
    )
    query = checked(
        TEST / "run/tree/data/test/queries.parquet",
        "6512693c38417cb3e590fe95f306ffe808530b2240adfa42e26b6a1c5f8321f4",
    )
    live = pl.read_parquet(
        checked(LIVE / "answers.parquet", "431ccbc99fa912808559e0afb533ad97f72436d85288a92e76a9b4abaf3067de")
    )
    wanted = np.sort(live["qid"].unique().to_numpy())
    if len(wanted) != 8 or len(live) != 4166:
        raise ValueError("live roster")
    path = DATA / "discovery_atom_literal_two_20261212"
    spec = json.loads(
        checked(
            path / "h1_v13.json", "7f7cc48d0fc2bf85dcbdde58fc9adc73d70c1480fc5f7495ab592d379fbde6ba"
        ).read_bytes()
    )
    with np.load(checked(path / "h1_v13.npz", spec["sha256"])) as f:
        scores, top, qids = f["score"], f["top"], f["qid"]
    original = pl.read_parquet(
        checked(
            DATA / "kaggle_v8_20261128/v7fix-slotfill-append/h1/scores/base-slots.parquet",
            "e4e32f028bd19a8b0417e1c447d8e8fe5bbfae02a6413403e17e140e95b5fa11",
        ),
        columns=["qid", "ik14", "smiles"],
    ).with_columns(score=scores)
    idx = np.flatnonzero(np.isin(qids, wanted))
    np.testing.assert_array_equal(qids[idx], wanted)
    per = original.filter(pl.col("qid").is_in(wanted))
    return raw, query, live, per, idx, top, original, qids


def check():
    from ion import runtime as r
    from ion.atom_quadrature import addresses

    raw, query, live, per, idx, top, original, qids = inputs()
    r.restore(ROOT / "triad.pt", "cpu")
    ids, observed = r.measurements(raw, query, qids)
    np.testing.assert_array_equal(ids, np.arange(154))
    with np.load(
        checked(
            DATA / "discovery_atom_literal_20261212/h1.npz",
            "3cfd36559172aba872b996f2e18161566b5051eeab6153c56b766af2711c1e86",
        )
    ) as reference:
        for field in (
            "owners",
            "scan",
            "owner_offsets",
            "peak_off",
            "mz",
            "intensity",
            "pmz",
            "adduct",
            "charge",
            "ce",
        ):
            np.testing.assert_array_equal(getattr(observed, field), reference[field], err_msg=field)
    addresses8 = addresses(
        observed.owner_offsets,
        observed.peak_off,
        observed.mz,
        observed.intensity,
        observed.pmz,
        observed.charge,
    )
    assert addresses8.shape == (154, 8, 128, 2) and addresses8.min() >= 0
    a, b = [r.prefix(t, t["score"].to_numpy()) for t in (per, live)]
    np.testing.assert_array_equal(a.qids, qids[idx])
    np.testing.assert_array_equal(b.qids, a.qids)
    expected = original["smiles"].gather(top[idx].ravel()).to_numpy().reshape(-1, 15)
    np.testing.assert_array_equal(np.array(a.smiles)[a.positions], expected)
    np.testing.assert_array_equal(a.anchor, original["score"].to_numpy()[top[idx]])
    current = np.array(b.smiles)[b.positions]
    aliases = len(b.rows) - b.anchor.size
    updates = np.tile(np.arange(15) * 100.0, (len(b.qids), 1))
    delta = b.delta(live["score"].to_numpy(), updates)
    from casmi.v8_unify.replay import issue_top25_from_scores

    assigned, _ = issue_top25_from_scores(live, live["score"].to_numpy() + delta, k=15)
    np.testing.assert_array_equal(np.array(assigned["smiles"].to_list()), current[:, ::-1])
    return dict(
        owners=len(observed),
        scans=len(observed.scan),
        peaks=len(observed.mz),
        quadrature=list(addresses8.shape),
        aliases=aliases,
        rows=len(live),
        live_identical=int((expected == current).sum()),
        live_overlap=sum(len(set(x) & set(y)) for x, y in zip(expected, current, strict=True)),
    )


if __name__ == "__main__":
    usage = initialize()
    with usage.Scope() as scope:
        result = check()
    doc = dict(
        model=MODEL,
        report=result,
        scope=scope.report(),
        process=usage.process(),
        allow_promotion=False,
        allow_evaluation=False,
    )
    with (ROOT / "host.json").open("x") as dst:
        json.dump(doc, dst, allow_nan=False, sort_keys=True, indent=2)
    print(doc)
