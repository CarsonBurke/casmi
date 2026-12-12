"""Issue FIT or two exposed monomer cohorts. No identity targets or rank values."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import atom_measurement_store as store
from scripts.discovery import observed_issue_release, observed_search, panel_spectra, refit_spectra_features
from scripts.discovery.atom_measurement_store import digest, require

MENU = "076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba"
PRODUCTS = "83ab54096a3b0cf9ee0e703b08e9097496d91fd17f62986dc1db0147e5dd5fca"
W1 = "ace69f8325d6d0025a529e6c731e2b63ce90f63701b2c559b65c821ff4227157"


def signed(path, pin):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "different roster receipt")
    return json.loads(raw)


def fit():
    from scripts.discovery import fit_routes, fit_routes_menu

    who = fit_routes.owners()
    manifest = signed(fit_routes_menu.ROOT / "receipt.json", MENU)["binding"]
    require(
        hashlib.sha256(who).hexdigest() == manifest["owners"] and manifest["role"] == "fit",
        "changed FIT owners",
    )

    def blocks():
        for rows, b in fit_routes.blocks(np.arange(len(who), dtype=np.int32)):
            yield rows, b, b.scan, np.diff(b.owner_offsets)

    return (
        who,
        blocks(),
        dict(menu=MENU, physical=panel_spectra.RECEIPT_SHA, pairs=fit_routes.fit_projection.PAIRS_SHA),
    )


def observed(role):
    pin = observed_issue_release.PINS[role][0]
    raw = observed_search.load(role, pin)
    owners = hashlib.sha256(raw.ids).hexdigest()
    products = signed(Path("data/tmp/discovery_regate_innovation_20261212/prices.json"), PRODUCTS)
    require(products["proof"]["owners"][role] == owners, "different products roster")
    sources = dict(
        search=pin, products=PRODUCTS, raw=raw.binding["raw"], unsupported=int(raw.unsupported.sum())
    )
    if role == "history":
        record = signed(Path("data/tmp/discovery_retrieval_v13_20261212/pack/receipt.json"), W1)
        require(record["binding"]["ids"] == owners, "different v13 roster")
        sources["w1"] = W1
    b = raw.batch
    # Preserve actual parquet row ordinal, accounting for unsupported carriers
    # and any interleaved acquisition order. Batch.scan is compact here.
    frame = pl.read_parquet(raw.raw, columns=["molecule_id", "adduct", "precursor_mz"]).with_row_index("scan")
    good = frame.filter(
        pl.col("adduct").is_in(b._vocab) & pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0)
    )
    pos = pl.DataFrame({"molecule_id": raw.ids}).with_row_index("owner")
    rows = good.join(pos, on="molecule_id", how="left", validate="m:1").sort("owner", "scan")
    require(
        digest(raw.raw) == sources["raw"]
        and len(rows) == len(b)
        and np.array_equal(rows["owner"].to_numpy(), np.repeat(np.arange(len(raw.ids)), raw.observed))
        and np.array_equal(rows["precursor_mz"].to_numpy(), b.precursor_mz)
        and np.array_equal(rows["adduct"].to_numpy(), np.asarray(b._vocab)[b.adduct_id]),
        "raw scan order",
    )
    return raw.ids, [(slice(0, len(raw.ids)), b, rows["scan"].to_numpy(), raw.observed)], sources


def audit(b):
    require(
        (b.mz > 0).all()
        and np.isfinite(b.mz).all()
        and (b.intensity > 0).all()
        and np.isfinite(b.intensity).all(),
        "unsupported measured peak",
    )
    size = np.diff(b.peak_off)
    require((size > 0).all(), "empty measurement")
    base = np.maximum.reduceat(b.intensity, b.peak_off[:-1])
    return dict(
        low=int((b.intensity < np.repeat(base * 0.01, size)).sum()),
        above=int((b.mz > np.repeat(b.precursor_mz + 2, size)).sum()),
        missing=int((~(b.ce > 0).any(axis=1)).sum()),
        multi=int(((b.ce > 0).sum(axis=1) > 1).sum()),
        clipped=int((size == 512).sum()),
        large=int((size > 512).sum()),
        base_one=int(np.isclose(base, 1).sum()),
    )


def write(stage, role, owners, batches, sources):
    started = process_time()
    n = s = p = 0
    stats = {}
    with ExitStack() as stack:
        handles = {k: stack.enter_context((stage / k).open("xb")) for k in ("owners", *store.TYPES)}
        hashes = {k: hashlib.sha256() for k in handles}

        def put(k, a):
            data = np.ascontiguousarray(a, dtype=store.TYPES.get(k)).view(np.uint8)
            hashes[k].update(data)
            require(handles[k].write(data) == data.nbytes, "short physical write")

        put("owners", owners)
        put("owner_offsets", [0])
        put("peak_off", [0])
        for j, (rows, b, scans, counts) in enumerate(batches):
            require(
                rows.start == n
                and rows.stop == n + len(counts)
                and counts.sum() == len(b) == len(scans)
                and np.array_equal(counts[counts > 0], np.diff(b.owner_offsets))
                and scans.min() >= 0
                and max(s + len(b), p + len(b.mz), scans.max()) < 2**31,
                "wrong batch axis",
            )
            if j == 0:
                vocabulary = b._vocab
                require(
                    hashlib.sha256("\n".join(vocabulary).encode()).hexdigest() == panel_spectra.ADDUCTS_SHA,
                    "different carriers",
                )
                charge = refit_spectra_features._adducts(vocabulary)[:, 0].astype(np.int32)
            require(vocabulary == b._vocab, "changed carriers")
            put("scan", scans)
            put("owner_offsets", s + np.cumsum(counts, dtype=np.int64))
            put("peak_off", p + b.peak_off[1:])
            put("pmz", b.precursor_mz)
            put("adduct", b.adduct_id)
            put("charge", charge[b.adduct_id])
            for k in ("ce", "mz", "intensity"):
                put(k, getattr(b, k))
            for k, v in audit(b).items():
                stats[k] = stats.get(k, 0) + v
            n, s, p = rows.stop, s + len(b), p + len(b.mz)
            if j == 7:
                print("Profile", n, s, p, process_time() - started, usage.process(), flush=True)
        require(
            n == len(owners) and (role != "fit" or (n, s, p) == (70902, 424020, 69648363)), "incomplete panel"
        )
    for k in handles:
        (stage / k).chmod(0o400)
    return dict(
        schema=store.SCHEMA,
        role=role,
        shape=[int(n), s, p],
        owner_dtype=owners.dtype.str,
        files={k: h.hexdigest() for k, h in hashes.items()},
        sources=sources,
        stats=stats,
        vocab=list(vocabulary),
        allow_promotion=False,
        allow_training=role == "fit",
        loader=digest(Path(store.__file__)),
        issuer=digest(Path(__file__)),
    )


def issue(role, scope):
    target = store.ROOT / role
    require(not target.exists(), "occupied release")
    with TemporaryDirectory(dir=store.ROOT) as tmp:
        stage = Path(tmp)
        record = write(stage, role, *(fit() if role == "fit" else observed(role)))
        record.update(usage=usage.process(), scope=scope.report())
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
        receipt.chmod(0o400)
        pin = digest(receipt)
        stage.rename(target)
    x = store.load(role, pin)
    if role == "fit":
        from scripts.discovery import fit_projection, scan_rows

        pairs = scan_rows.physical(fit_projection.fit_rows())
        require(
            np.array_equal(pairs[:, 0], x.scan)
            and np.array_equal(pairs[:, 1], np.repeat(x.owners, np.diff(x.owner_offsets))),
            "changed scan identities",
        )
    lengths = np.diff(x.owner_offsets)
    print(role, pin, record["shape"], record["stats"], "empty", int((lengths == 0).sum()), flush=True)
    for name, v in (
        ("scans", lengths),
        ("peaks", np.diff(x.peak_off)),
        ("total", np.diff(x.peak_off[x.owner_offsets])),
    ):
        print(name, np.percentile(v, [0, 50, 90, 95, 99, 100]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["fit", "observed"])
    args = parser.parse_args()
    store.ROOT.mkdir(exist_ok=True, parents=True)
    with usage.Scope() as scope:
        for role in ("fit",) if args.cohort == "fit" else ("history", "prospective"):
            issue(role, scope)
    print(scope.report(), usage.process(), flush=True)
