"""Private, family-disjoint raw acquisition draw and immutable inference export."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from casmi import usage
from scripts.discovery import prospective
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_families as families
from scripts.discovery import prospective_frame as frame
from scripts.discovery.prospective_frame import require, sha

ROLES = "f40e0d360ddeaf17f6ecf0f017a7f3c740fbaed268cfd75dbda131badaef4031"
QUOTAS = (None, 700, 400, 300)
JUDGE = frame.ROOT / "answers"


def roles():
    receipt = json.loads(custody.bound(families.ROOT / "roles.json", ROLES))
    require(
        receipt["frame"] == prospective.FRAME
        and receipt["custody"] == sha(custody.__file__)
        and receipt["producer"] == sha(families.__file__)
        and receipt["families"] == sha(custody.cohort.__file__),
        "changed roster protocol",
    )
    with np.load(BytesIO(custody.bound(families.ROOT / "roster.npz", receipt["roster"]))) as records:
        return dict(records)


def _order(rows, tag):
    return np.argsort(
        np.array(
            [hashlib.blake2b(tag + int(x).to_bytes(8, "little"), digest_size=16).digest() for x in rows],
            dtype="V16",
        ),
        kind="stable",
    )


def choose(ids, origin, owner, family, quotas=QUOTAS):
    """One random owner-source bag per usable family. Never truncate a bag."""
    require(
        len(ids) == len(origin) == len(owner) and len(owner) > 0 and (ids[1:] > ids[:-1]).all(),
        "bad source projection",
    )
    require(
        (origin >= 0).all()
        and (origin < len(quotas)).all()
        and (owner >= 0).all()
        and (owner < len(family)).all(),
        "source index overflow",
    )
    label = owner.astype(np.int64) * len(quotas) + origin
    values, first, back = np.unique(label, return_index=True, return_inverse=True)
    group = family[owner[first]]
    require((group >= 0).all(), "unknown family")
    selected = []
    reserved = set()
    for i, limit in enumerate(quotas):
        ix = np.flatnonzero(origin[first] == i)
        ordered = ix[_order(ids[first[ix]], b"prospective raw draw v1")]
        _, positions = np.unique(group[ordered], return_index=True)
        unique = ordered[np.sort(positions)]
        pick = [j for j in unique if int(group[j]) not in reserved][:limit]
        require(limit is None or len(pick) == limit, "insufficient family capacity")
        selected.extend(pick)
        reserved.update(group[pick].tolist())
    selected = np.asarray(selected, dtype=np.int64)
    require(len(selected) == len(reserved) and len(selected) > 0, "duplicate family")
    selected = selected[_order(ids[first[selected]], b"opaque bag order v1")]
    mapping = np.full(len(values), -1, np.int32)
    mapping[selected] = np.arange(len(selected))
    assigned = mapping[back]
    keep = np.flatnonzero(assigned >= 0)
    chosen = keep[np.argsort(assigned[keep], kind="stable")]
    require(
        np.array_equal(np.bincount(assigned[chosen]), np.bincount(back)[selected]), "raw acquisition dropped"
    )
    return first[selected], chosen, assigned[chosen]


def acquire(ids):
    """Project exact measured arrays for the selected ordinals. Keep memory per group bounded."""
    require(len(np.unique(ids)) == len(ids), "repeated scan")
    source = pq.ParquetFile(frame.RAW)
    order = np.argsort(ids)
    sorted_ids = ids[order]
    tables = []
    base = 0
    for i in range(source.num_row_groups):
        end = base + source.metadata.row_group(i).num_rows
        a, b = sorted_ids.searchsorted([base, end])
        if a < b:
            offset = base
            for batch in source.iter_batches(
                batch_size=2048, row_groups=[i], columns=list(frame.OBSERVED), use_threads=False
            ):
                # Arrow may keep an entire compressed chunk pinned after a slice.
                hi = offset + len(batch)
                p, q = sorted_ids.searchsorted([offset, hi])
                if p < q:
                    tables.append(batch.take(pa.array((sorted_ids[p:q] - offset).astype(np.int32))))
                offset = hi
            require(offset == end, "partial physical row group")
        base = end
    require(sorted_ids[-1] < base, "raw row outside source")
    ordered = pa.Table.from_batches(tables).take(pa.array(np.argsort(order)))
    require(len(ordered) == len(ids), "missing raw row")
    return ordered


def opaque(prefix, rows, salt):
    return [
        hashlib.blake2b(prefix + int(z).to_bytes(8, "little"), key=salt, digest_size=16).hexdigest()
        for z in rows
    ]


def public_table(table, qids, group, sids, schema):
    require(
        len(sids) == len(set(sids)) == len(table) == len(group) and len(qids) == len(set(qids)),
        "bad public axes",
    )
    require(
        np.array_equal(np.unique(group), np.arange(len(qids))) and (group[1:] >= group[:-1]).all(),
        "bad query order",
    )
    require(schema.names == ["molecule_id", "spectrum_id", *frame.OBSERVED], "bad deployment columns")
    fields = {
        "molecule_id": pa.array(np.array(qids)[group].tolist(), pa.large_string()),
        "spectrum_id": pa.array(sids, pa.large_string()),
    }
    return pa.table(
        [fields[name] if name in fields else table.column(name) for name in schema.names],
        schema=schema.remove_metadata(),
    )


def export(scope):
    require(not JUDGE.exists() and not prospective.ROOT.exists(), "existing raw panel")
    producer = sha(__file__)
    rows, origin = custody.frame()
    status = roles()
    index = status["acquisition_index"]
    ids = rows[index]
    owner = status["owner"]
    first, chosen, group = choose(ids, origin[index], owner, status["family"])
    physical = ids[chosen]
    selected = owner[first]
    require(status["eligible"][selected].all(), "unapproved owner")
    salt = hashlib.sha256(b"raw projection v1" + physical.tobytes()).digest()
    qids = opaque(b"owner", ids[first], salt)
    sids = opaque(b"scan", physical, salt)
    print("Acquisitions", len(selected), len(physical), usage.process(), flush=True)
    table = acquire(physical)
    observed = public_table(table, qids, group, sids, pq.ParquetFile(frame.TEST).schema_arrow)
    names = custody.metadata()[selected]
    truth = names.select("mol_id", "metric_key", "formula", "mass", "n_heavy").with_columns(
        pl.Series("molecule_id", qids),
        pl.Series("family", status["family"][selected]),
        pl.Series("source", np.array(custody.NAMES)[origin[index[first]]]),
        pl.Series("np_score", status["np_score"][selected]),
        pl.Series("historical", status["historical"][selected]),
        pl.Series("historical_family", status["historical_family"][selected]),
        pl.Series("n_scans", np.bincount(group)),
    )
    require(truth["metric_key"].n_unique() == truth["family"].n_unique() == len(truth), "duplicate target")
    with TemporaryDirectory(dir=frame.ROOT) as tmp:
        public = Path(tmp) / "public"
        private = Path(tmp) / "private"
        public.mkdir()
        private.mkdir()
        pq.write_table(observed, public / "test.parquet", compression="zstd")
        truth.write_parquet(private / "owners.parquet")
        pl.DataFrame(dict(row=physical, group=group, spectrum_id=sids)).write_parquet(
            private / "rows.parquet"
        )
        header = dict(
            schema="casmi.raw.panel.v1",
            frame=prospective.FRAME,
            producer=producer,
            sha256=sha(public / "test.parquet"),
            owners=len(qids),
            scans=len(sids),
            allow_promotion=False,
        )
        (public / "receipt.json").write_text(json.dumps(header, allow_nan=False, indent=2) + "\n")
        pin = sha(public / "receipt.json")
        proof = dict(
            schema="casmi.raw.answers.v1",
            panel=pin,
            roles=ROLES,
            quotas=QUOTAS,
            owners=sha(private / "owners.parquet"),
            rows=sha(private / "rows.parquet"),
            process=usage.process(),
            scope=scope.report(),
            allow_promotion=False,
        )
        (private / "answers.json").write_text(json.dumps(proof, allow_nan=False, indent=2) + "\n")
        require(
            producer == sha(__file__) and pq.read_table(public / "test.parquet").equals(observed),
            "publication mismatch",
        )
        prospective.verify(public, pin)
        private.rename(JUDGE)
        public.rename(prospective.ROOT)
    print("Published", pin, sha(JUDGE / "answers.json"), header, flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        export(scope)
    print(usage.process(), scope.report())
