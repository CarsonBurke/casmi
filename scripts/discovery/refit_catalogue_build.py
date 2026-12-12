"""Physical catalogue coverage and input-only feature projection on TRAIN fold 0."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import polars as pl
from numba import njit

from casmi import chem, usage
from casmi.e2s.isomers import formula_keys
from casmi.structure.digests import DigestStore
from casmi.structure.skeleton import check_skeleton
from scripts.discovery import panel_nested, panel_targets, refit_structure

ISO = Path("data/e2s/isomers")
CAT = Path("data/kaggle/casmi-inverse-catalogue-v1")
MANIFEST = "d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4"
META = "4fce4598eb36d6a50d0ff0c5a337b0037cee927c6bac362c213f5e3c767b7503"
PINS = {
    "formula_key": "5091c6f83561a8d0c055ab82ae934c2868a2f44fe9ec3c1ead54c8a54c5dc71d",
    "formula_group": "7ef44a5a6a8ebc5680fd794bed22a8eb0f51d18aac7fe4c930dbecb8762b765c",
    "group_formula": "5c7d699c0fce59f4822199d808a610e75eac439edadd096dd9aaaf6aa87a1e9a",
    "group_off": "0c2483c4cb15b61a5f3b50ba96d9138a063e10f3f657908773434f8cbef2f6b3",
    "group_rep": "3638b3e733bd6a202c7044066d5d4835911c49c6aa93085ad581be2209a431f6",
    "db_to_row": "d8165bbde6c8e4fec3192108d0a8112d2424fe2c047dd5a7fb46dc375f61839f",
    "skel": "286f135579d97c9acee6f7735cc25bbc9d5138616d467bd4bdb77b7bef0b9c02",
    "fp": "6aed715071f6d530a5237b1b670bac85a8a8ac0c914845388d5b1f0572b9ad0d",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _read(name):
    path = ISO / f"{name}.npy"
    if name in PINS:
        require(sha(path) == PINS[name], f"changed isomer array {name}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _groups(vectors):
    key, index, table, off, rep = map(
        _read, ["formula_key", "formula_group", "group_formula", "group_off", "group_rep"]
    )
    k = formula_keys(vectors)
    i = np.minimum(np.searchsorted(key, k), len(key) - 1)
    group = index[i]
    require((k == key[i]).all() and np.array_equal(vectors, table[group]), "missing catalogue formula")
    actual, compact = np.unique(group, return_inverse=True)
    raw = off[actual + 1] - off[actual]
    sizes = rep[actual].astype(np.int64)
    require((sizes > 0).all() and (sizes <= raw).all(), "malformed representative prefix")
    return dict(
        group=compact.astype(np.int64),
        formula=table[actual],
        rep_start=off[actual].astype(np.int64),
        off=np.r_[np.int64(0), np.cumsum(sizes)],
    )


def support():
    """Only formula and owner grouping can influence catalogue slots."""
    p = panel_nested.Plan()
    require(p.sha256 == refit_structure.PLAN, "changed TRAIN role plan")
    owners = np.unique(p.rows(0)[:, 1])
    data = refit_structure.load()
    q = np.searchsorted(data.owners, owners)
    require(len(owners) == 18038 and np.array_equal(data.owners[q], owners), "changed receiver")
    out = _groups(data.formula[q])
    require(len(out["formula"]) == 8352 and out["off"][-1] == 20785817, "changed grid")
    return dict(owners=owners, **out)


def addresses(layout, a, b):
    off = layout["off"]
    require(0 <= a < b <= off[-1], "bad candidate slice")
    slot = np.arange(a, b, dtype=np.int64)
    groups = np.searchsorted(off, slot, side="right") - 1
    return slot + layout["rep_start"][groups] - off[groups]


def _possible(layout, truth, skels):
    """Every representative sharing a skeleton with any target of this formula."""
    order = np.argsort(layout["group"])
    split = np.searchsorted(layout["group"][order], np.arange(len(layout["off"])))
    result = []
    for j, start in enumerate(layout["rep_start"]):
        targets = order[split[j] : split[j + 1]]
        lo, hi = layout["off"][j : j + 2]
        candidate = skels[start : start + hi - lo]
        current = np.flatnonzero(np.isin(candidate, truth[targets], kind="sort"))
        result.append(current + lo)
    return np.concatenate(result)


def _keys(rows):
    keyrows, keys, off, heap = map(_read, ("key_rows", "key", "smiles_off", "smiles_heap"))
    i = np.minimum(np.searchsorted(keyrows, rows), len(keyrows) - 1)
    known = keyrows[i] == rows
    output = np.zeros(len(rows), "S14")
    output[known] = keys[i[known]]
    requested = rows
    names = pl.Series("smiles", [heap[off[r] : off[r + 1]].tobytes().decode() for r in requested], pl.String)
    held = chem.MetricKeys().held(names)
    found = names.to_frame().join(held, on="smiles", how="left", maintain_order="left", validate="m:1")["key"]
    valid = found.is_not_null().to_numpy()
    exact = np.zeros(len(rows), "S14")
    exact[valid] = found.drop_nulls().to_numpy().astype("S14")
    require(np.array_equal(exact[known & valid], output[known & valid]), "disagreeing canonical witnesses")
    output[~known] = exact[~known]
    return output, int(known.sum()), int((~known & ~valid).sum())


def _lookup(layout, possible, words, truth, skels, labels):
    """Join only after fixing the candidate support. Unresolved keys never count as confirmed absences."""
    require(
        len(possible) == len(words) and np.array_equal(np.unique(possible), possible), "invalid candidates"
    )
    code = {}
    unresolved = set()
    g = np.searchsorted(layout["off"], possible, side="right") - 1
    row = layout["rep_start"][g] + possible - layout["off"][g]
    for slot, group, sk, key in zip(possible, g, skels[row], words, strict=True):
        if not key:
            unresolved.add((group, sk))
        else:
            id_ = (group, key)
            require(id_ not in code, "two metric-key representatives")
            code[id_] = slot
    ix = np.array([code.get((i, k), -1) for i, k in zip(layout["group"], labels, strict=True)], np.int64)
    maybe = np.array([(i, sk) in unresolved for i, sk in zip(layout["group"], truth, strict=True)])
    return ix, maybe


def witness(layout):
    targets = panel_targets.load()
    q = targets.indices(layout["owners"])
    store = DigestStore()
    store.check()
    check_skeleton(json.loads((ISO / "meta.json").read_bytes())["skeleton"], "isomers")
    skels = _read("skel")
    t = targets.rows[q]
    require((t >= 0).all() and (t < len(store)).all(), "invalid signed graph addresses")
    truth = store.skeleton[t]
    slots = _possible(layout, truth, skels)
    g = np.searchsorted(layout["off"], slots, side="right") - 1
    rows = layout["rep_start"][g] + slots - layout["off"][g]
    require(np.array_equal(skels[rows], store.skeleton[rows]), "candidate skeleton disagreement")
    keys, sparse, cold = _keys(rows)
    ix, maybe = _lookup(layout, slots, keys, truth, skels, targets.keys[q])
    hit = ix >= 0
    require(np.array_equal(skels[rows[np.searchsorted(slots, ix[hit])]], truth[hit]), "hit skeleton changed")
    prefix = t < len(skels)
    same_formula = prefix & (t >= layout["rep_start"][layout["group"]])
    ident = _read("ident")
    exact = same_formula.copy()
    exact[prefix] &= (
        ident[t[prefix]]
        < layout["rep_start"][layout["group"][prefix]] + np.diff(layout["off"])[layout["group"][prefix]]
    )
    direct = (
        ident[t[exact]].astype(np.int64)
        - layout["rep_start"][layout["group"][exact]]
        + layout["off"][layout["group"][exact]]
    )
    stats = dict(
        witnesses=len(rows),
        isomer_keys=sparse,
        cold=cold,
        empty=int((keys == b"").sum()),
        found=int((ix >= 0).sum()),
        unresolved=int(maybe.sum()),
        unresolved_without_hit=int((maybe & (ix < 0)).sum()),
        db_prefix=int(prefix.sum()),
        exact=int(exact.sum()),
        direct_mismatch=int((direct != ix[exact]).sum()),
    )
    return ix, stats


@njit(cache=True, nogil=True)
def _wide(local, dest, off, idx, out):
    for p in range(len(dest)):
        j = local[p]
        lo, hi = off[j], off[j + 1]
        if lo < 0 or hi <= lo or hi > len(idx) or idx[lo] >= 4096:
            return False
        last = -1
        row = dest[p]
        for a in range(lo, hi):
            t = int(idx[a])
            if t <= last or t >= 7168:
                return False
            last = t
            out[row, 256 + (t >> 3)] |= 128 >> (t & 7)
    return True


class Projection:
    def __init__(self, profile=False):
        m = CAT / "casmi-inverse-catalogue.json"
        require(sha(m) == MANIFEST and sha(ISO / "meta.json") == META, "untrusted catalogue")
        self.manifest = json.loads(m.read_bytes())
        meta = json.loads((ISO / "meta.json").read_bytes())
        require(
            meta["database"]["sha256"] == self.manifest["catalogue_sha256"]
            and meta["database"]["rows"] == self.manifest["rows"] == 91048415,
            "DB catalogue generation",
        )
        self.shards = np.r_[0, np.cumsum([s["rows"] for s in self.manifest["shards"]])]
        self.checked = set()
        self.inverse = _read("db_to_row")
        self.db = _read("db_row")
        self.ids = _read("ident")
        self.fp = np.load(ISO / "fp.npy", mmap_mode="r", allow_pickle=False) if profile else _read("fp")
        require(self.fp.dtype == np.uint64 and self.fp.shape == (90821723, 32), "Morgan layout")
        require(
            len(self.db) == len(self.ids) == len(self.fp) and len(self.inverse) == self.shards[-1],
            "DB layout",
        )

    def column(self, shard, name):
        rel = self.manifest["shards"][shard]["path"] + "/" + name + ".npy"
        path = CAT / rel
        if rel not in self.checked:
            proof = self.manifest["files"][rel]
            require(path.stat().st_size == proof["bytes"] and sha(path) == proof["sha256"], "changed shard")
            self.checked.add(rel)
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def project(self, rows, *, verify=False):
        require(
            (np.diff(rows) > 0).all() and rows[0] >= 0 and rows[-1] < len(self.fp), "invalid isomer positions"
        )
        dest = self.db[rows].astype(np.int64)
        require(
            np.array_equal(self.inverse[dest], rows) and np.array_equal(self.ids[rows], rows),
            "unaligned identity address",
        )
        out = np.zeros((len(rows), 1152), np.uint8)
        out[:, :256] = self.fp[rows].view(np.uint8)
        require(out[:, :256].any(1).all(), "empty representative")
        order = np.argsort(dest)
        db = dest[order]
        cuts = np.searchsorted(db, self.shards)
        for shard in np.flatnonzero(np.diff(cuts)):
            a, b = cuts[shard : shard + 2]
            local = db[a:b] - self.shards[shard]
            off = self.column(shard, "fp_off")
            idx = self.column(shard, "fp_idx")
            require(
                off.dtype == np.int64
                and idx.dtype == np.uint16
                and len(off) == self.shards[shard + 1] - self.shards[shard] + 1,
                "inverse CSR dimensions",
            )
            require(_wide(local, order[a:b], off, idx, out), "invalid inverse fingerprint")
            if verify:
                take = order[a:b]
                for start in range(0, len(take), 1024):
                    sl = slice(start, start + 1024)
                    r = local[sl]
                    counts = off[r + 1] - off[r]
                    pos = np.arange(counts.sum()) + np.repeat(off[r] - (counts.cumsum() - counts), counts)
                    dense = np.zeros((len(r), 7168), np.uint8)
                    dense[np.repeat(np.arange(len(r)), counts), idx[pos]] = 1
                    require(
                        np.array_equal(out[take[sl], 256:], np.packbits(dense, axis=1)), "inverse bit parity"
                    )
        return out


def profile():
    layout = support()
    proj = Projection(profile=True)
    total = layout["off"][-1]
    for start in (total // 16, total // 2, 7 * total // 8):
        a, b = process_time(), perf_counter()
        rows = addresses(layout, start, start + 32768)
        bits = proj.project(rows, verify=True)
        print(
            dict(
                checked=len(proj.checked),
                rows=len(rows),
                cpu=process_time() - a,
                wall=perf_counter() - b,
                bytes=bits.nbytes,
                population=int(np.bitwise_count(bits.view(np.uint64)).sum()),
            ),
            flush=True,
        )
    print("profile_verified_bytes", sum(proj.manifest["files"][k]["bytes"] for k in proj.checked))


ROOT = Path("data/tmp/discovery_refit_catalogue_20261211")


def _record(path, obj):
    raw = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _stream(path, layout):
    proj = Projection()
    n = int(layout["off"][-1])
    expected = hashlib.sha256()
    step = 65536
    with path.open("xb", buffering=0) as out:
        for a in range(0, n, step):
            rows = addresses(layout, a, min(n, a + step))
            bits = proj.project(rows)
            expected.update(bits)
            require(out.write(bits) == bits.nbytes, "short feature write")
            del bits
            for table in (proj.fp, proj.db, proj.inverse, proj.ids):
                table._mmap.madvise(mmap.MADV_DONTNEED)
            if a % (step * 32) == 0:
                print(f"wrote {a + len(rows)}/{n}, {len(proj.checked)} source columns", flush=True)
        os.fsync(out.fileno())
    path.chmod(0o400)
    require(
        path.stat().st_size == n * 1152 and sha(path) == expected.hexdigest(), "changed emitted feature bytes"
    )
    st = path.stat()
    return dict(
        sha256=expected.hexdigest(),
        bytes=st.st_size,
        dev=st.st_dev,
        ino=st.st_ino,
        mtime=st.st_mtime_ns,
        ctime=st.st_ctime_ns,
        source_columns=sorted(proj.checked),
        source_bytes=sum(proj.manifest["files"][k]["bytes"] for k in proj.checked),
    )


def publish():
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing catalogue release")
    producer = sha(Path(__file__))
    layout = support()
    with TemporaryDirectory(dir=ROOT.parent, prefix=".refit-catalogue-") as tmp:
        root = Path(tmp)
        np.savez(root / "layout.npz", **layout)
        header = dict(
            schema="casmi.discovery.refit-catalogue.v1",
            producer=producer,
            plan=refit_structure.PLAN,
            structure=refit_structure.RECEIPT_SHA,
            fold=0,
            dimensions=[20785817, 1152],
            channels=list(refit_structure.CHANNELS),
            assignments=sha(root / "layout.npz"),
            catalogue=MANIFEST,
            isomer_meta=META,
            source_sha256=PINS,
            allow_evaluation=False,
            allow_promotion=False,
        )
        ix, stats = witness(layout)
        require(
            stats["unresolved"] == stats["cold"] == stats["empty"] == stats["direct_mismatch"] == 0
            and stats["found"] == 17592,
            "incomplete released witness coverage",
        )
        print(stats, flush=True)
        bits = _stream(root / "bits.u8", layout)
        pin = _record(root / "receipt.json", dict(header=header, bits=bits))
        ix.astype("<i8").tofile(root / "answers.i64le")
        answer_pin = _record(
            root / "answers.json",
            dict(
                schema="casmi.discovery.refit-catalogue-answers.v1",
                catalogue=pin,
                targets=panel_targets.RECEIPT_SHA,
                addresses=sha(root / "answers.i64le"),
                stats=stats,
                allow_promotion=False,
                allow_evaluation=False,
            ),
        )
        require(producer == sha(Path(__file__)), "issuer changed during build")
        root.rename(ROOT)
        print(
            "receipt",
            pin,
            "answers",
            answer_pin,
            "bits",
            bits["sha256"],
            "source_bytes",
            bits["source_bytes"],
        )


if __name__ == "__main__":
    import sys

    with usage.Scope() as scope:
        {"profile": profile, "witness": lambda: print(witness(support())[1]), "publish": publish}[
            sys.argv[1]
        ]()
    print(usage.process(), scope.report())
