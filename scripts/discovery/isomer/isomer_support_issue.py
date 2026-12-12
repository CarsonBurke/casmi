"""Issue one formula-shared, without-replacement catalogue sample for fixed TRAIN teacher (0,)."""

from __future__ import annotations

import hashlib
import json
import mmap
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi.structure.digests import DigestStore
from casmi.structure.skeleton import check_skeleton
from scripts.discovery import panel_nested, panel_targets_issue, refit_structure
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.refit_catalogue_build import require

K = 32
PROTOCOL = b"casmi.isomer-support.uniform.v1/"
SOURCES = {
    "refit_catalogue_build.py": "c4258eb170d25ac2b26818de387e8c98a8cce500dd5c5e88576f5779ff0d61bd",
    "panel_targets_issue.py": "0a07e60d799d739e2e1ab303947ab0c137df051006b1455713d93b859e907c2f",
    "refit_structure.py": "7f57789f39f04aeda61a9e82bd333f8465770506596cc78a30aa13a1d90b602b",
    "refit_model_data.py": "bfd424e4c5b1343b0ed92547ed9a9268807c011ad9838f50c91507f6bab4469a",
}


def _sha(data):
    return hashlib.sha256(np.ascontiguousarray(data)).hexdigest()


def _inputs():
    for name, pin in SOURCES.items():
        require(catalogue.sha(Path(__file__).with_name(name)) == pin, "changed projection code")
    plan = panel_nested.Plan()
    require(plan.sha256 == refit_structure.PLAN, "changed nested teacher plan")
    pairs = plan.fit_rows((0,))
    structure = refit_structure.load().for_fit(pairs, teacher=(0,))
    owners = structure.owners
    require(len(owners) == 70902 and len(pairs) == 424020, "wrong fit complement")
    # Restrict at the physical source before materializing keys. No receiver label pack.
    names, keys = panel_targets_issue._source(SimpleNamespace(owners=owners, pairs=pairs))
    rows = panel_targets_issue._cached(names, keys)
    labels = keys.to_numpy().astype("S14")
    require(len(np.unique(labels)) == len(owners), "duplicate fitting target")
    # This is refit_model_data.formula_ids, without importing its GPU runtime.
    formula, group = np.unique(structure.formula, axis=0, return_inverse=True)
    group = group.reshape(-1).astype("<i4")
    require(
        len(formula) == 18957 and np.array_equal(formula[group], structure.formula), "changed formula axis"
    )
    binding = dict(
        pairs=_sha(pairs), owners=_sha(owners), keys=_sha(labels), groups=_sha(group.astype(np.int64))
    )
    return dict(owners=owners, formula=formula, group=group), rows, labels, binding


def _catalogue(formula):
    key, index, table, off, rep = map(
        catalogue._read, ("formula_key", "formula_group", "group_formula", "group_off", "group_rep")
    )
    k = catalogue.formula_keys(formula)
    i = np.minimum(np.searchsorted(key, k), len(key) - 1)
    exact = key[i] == k
    ids = index[i[exact]]
    require(np.array_equal(formula[exact], table[ids]), "formula collision")
    starts = np.zeros(len(k), np.int64)
    sizes = np.zeros_like(starts)
    starts[exact] = off[ids]
    sizes[exact] = rep[ids]
    require(
        np.all(sizes[exact] > 0) and np.all(sizes[exact] <= off[ids + 1] - off[ids]),
        "invalid representative prefix",
    )
    return starts, sizes


def _exclude(layout, target_rows, labels):
    meta = catalogue.ISO / "meta.json"
    require(catalogue.sha(meta) == catalogue.META, "changed isomer generation")
    check_skeleton(json.loads(meta.read_bytes())["skeleton"], "isomers")
    store = DigestStore()
    store.check()
    skels = catalogue._read("skel")
    require((target_rows >= 0).all() and (target_rows < len(store)).all(), "bad fitting graph row")
    truth = store.skeleton[target_rows]
    slots = catalogue._possible(layout, truth, skels)
    group = np.searchsorted(layout["off"], slots, side="right") - 1
    rows = layout["rep_start"][group] + slots - layout["off"][group]
    require(np.array_equal(skels[rows], store.skeleton[rows]), "skeleton ambiguity")
    keys, sparse, cold = catalogue._keys(rows)
    ix, maybe = catalogue._lookup(layout, slots, keys, truth, skels, labels)
    hit = ix >= 0
    require(np.array_equal(skels[rows[np.searchsorted(slots, ix[hit])]], truth[hit]), "wrong exact witness")
    unknown = slots[keys == b""]
    excluded = np.sort(np.r_[ix[hit], unknown])
    require(np.all(np.diff(excluded) > 0), "duplicated exclusion")
    stat = dict(
        possible=len(slots),
        sparse=sparse,
        cold=cold,
        hits=int(hit.sum()),
        unknown=len(unknown),
        unresolved_owners=int((maybe & ~hit).sum()),
        excluded_sha256=_sha(excluded),
    )
    return excluded, stat


def _draw(vector, size, excluded):
    """Draw ranks in the eligible prefix, then skip all forbidden indices exactly."""
    n = int(size) - len(excluded)
    require(
        n >= 0
        and (
            not len(excluded) or (excluded[0] >= 0 and excluded[-1] < size and np.all(np.diff(excluded) > 0))
        ),
        "invalid excluded positions",
    )
    if n <= K:
        ranks = np.arange(n, dtype=np.int64)
    else:
        digest = hashlib.sha256(PROTOCOL + np.asarray(vector, dtype="<i2").tobytes()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "little")))
        ranks = np.sort(rng.choice(n, size=K, replace=False))
    holes = excluded - np.arange(len(excluded))
    return ranks + np.searchsorted(holes, ranks, side="right")


def sample(formula, start, native, excluded):
    raw = np.r_[np.int64(0), np.cumsum(native)]
    ix = np.searchsorted(excluded, raw)
    require(ix[0] == 0 and ix[-1] == len(excluded), "foreign excluded position")
    population = native - np.diff(ix)
    off = np.r_[np.int64(0), np.cumsum(np.minimum(population, K))]
    addresses = np.empty(off[-1], np.int64)
    for j, v in enumerate(formula):
        holes = excluded[ix[j] : ix[j + 1]] - raw[j]
        addresses[off[j] : off[j + 1]] = start[j] + _draw(v, native[j], holes)
    count = np.diff(off)
    log_weight = np.log(np.maximum(population, 1) / np.maximum(count, 1)).astype(np.float32)
    return dict(
        native=native,
        population=population,
        off=off,
        address=addresses,
        log_weight=log_weight,
        rep_start=start,
    )


def prepare():
    inputs, rows, keys, binding = _inputs()
    start, native = _catalogue(inputs["formula"])
    raw = dict(rep_start=start, off=np.r_[np.int64(0), np.cumsum(native)], group=inputs["group"])
    excluded, stat = _exclude(raw, rows, keys)
    arrays = inputs | sample(inputs["formula"], start, native, excluded)
    groups = arrays["group"]
    k = np.diff(arrays["off"])
    stat.update(
        native_total=int(native.sum()),
        no_formula=int((native == 0).sum()),
        empty=int((k == 0).sum()),
        full=int((k == K).sum()),
        full_owners=int((k[groups] == K).sum()),
        empty_owners=int((k[groups] == 0).sum()),
        draws=len(arrays["address"]),
        largest=int(native.max()),
        largest_positives=int(np.bincount(groups).max()),
        sample_sha256=_sha(arrays["address"]),
    )
    return arrays, binding, stat


SAMPLE_SHA = "a6490664ae7421e94913829a0f0bf076eb098be37e4c0cea5a5c931d0e6c1fe0"
EXCLUDED_SHA = "27dcf8c94088c3e9fd6535615a0c1c82164e2234705a0ee704da18fee32a861e"
BINDING = dict(
    pairs="771bec5f7adcc778e8993927d83c292f179035d3591bcb8dd3830d540313690e",
    owners="0bd1eb7dd519f3b0eeacea32faeb80523fd4bdb3b6e4d55576b09f1655f1185c",
    keys="0dd2901f81f32ed05d4494b7865090f3db5a78ee72cea7a8f08517d657f9338a",
    groups="192e8218889512e685a54fb9801a5cac7d35305ec4871a2bc21121d6719bbe7f",
)
PENDING = Path("data/tmp/isomer_support_20261211_pending")


def stage():
    arrays, binding, stat = prepare()
    require(
        binding == BINDING
        and stat["sample_sha256"] == SAMPLE_SHA
        and stat["excluded_sha256"] == EXCLUDED_SHA
        and stat["unknown"] == 0
        and stat["hits"] == 69112,
        "changed training projection",
    )
    PENDING.mkdir(exist_ok=False)
    path = PENDING / "layout.npz"
    np.savez(path, **arrays)
    print("layout", catalogue.sha(path), path.stat().st_size, flush=True)
    return arrays


def profile(arrays):
    from time import perf_counter, process_time

    proj = catalogue.Projection(profile=True)
    rows = arrays["address"]
    dest = proj.db[rows]
    middle = len(proj.shards) // 2
    span = max(1, len(proj.shards) // 64)
    take = (dest >= proj.shards[middle]) & (dest < proj.shards[middle + span])
    sample = np.sort(rows[take])
    require(len(sample) > 256, "insufficient shard sample")
    a, b = process_time(), perf_counter()
    bits = proj.project(sample, verify=True)
    print(
        dict(
            rows=len(sample),
            profile_bytes=sum(proj.manifest["files"][k]["bytes"] for k in proj.checked),
            active_bits=int(np.bitwise_count(bits).sum()),
            cpu=process_time() - a,
            wall=perf_counter() - b,
        )
    )


LAYOUT_SHA = "f6f11e80d2b8f773f076365f0a65b26055f32e3596cd1825df629728bb900b95"
ROOT = PENDING.with_name("isomer_support_20261211")


def publish():
    import os
    from io import BytesIO

    require(not ROOT.exists() and not ROOT.is_symlink(), "existing isomer input")
    if not PENDING.exists():
        stage()
    raw = (PENDING / "layout.npz").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == LAYOUT_SHA, "changed fit layout")
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        rows = archive["address"]
    require(_sha(rows) == SAMPLE_SHA and len(rows) == 588272, "wrong training sample")
    projection = catalogue.Projection()
    for source in (projection.fp, projection.db, projection.ids, projection.inverse):
        source._mmap.madvise(mmap.MADV_RANDOM)
    order = np.argsort(rows)
    bits = projection.project(rows[order])
    source_bytes = sum(projection.manifest["files"][k]["bytes"] for k in projection.checked)
    del projection
    inverse = np.argsort(order)
    state = hashlib.sha256()
    path = PENDING / "bits.u8"
    with path.open("xb", buffering=0) as f:
        for start in range(0, len(rows), 16384):
            block = bits[inverse[start : start + 16384]]
            state.update(block)
            require(f.write(block) == block.nbytes, "short write")
        os.fsync(f.fileno())
    path.chmod(0o400)
    require(
        path.stat().st_size == len(rows) * 1152 and catalogue.sha(path) == state.hexdigest(),
        "bit stream changed",
    )
    info = dict(
        schema="casmi.train.isomer-support.v1",
        teacher=[0],
        plan=refit_structure.PLAN,
        structures=refit_structure.RECEIPT_SHA,
        binding=BINDING,
        source=SOURCES,
        catalogue=catalogue.MANIFEST,
        isomers=catalogue.META,
        source_bytes=source_bytes,
        layout=LAYOUT_SHA,
        excluded=EXCLUDED_SHA,
        sample=SAMPLE_SHA,
        bits=state.hexdigest(),
        packed_width=1152,
        alternatives=K,
        protocol=PROTOCOL.decode(),
        allow_evaluation=False,
        allow_promotion=False,
    )
    proof = (json.dumps(info, indent=2, sort_keys=True) + "\n").encode()
    with (PENDING / "receipt.json").open("xb") as out:
        out.write(proof)
    require(
        {p.name for p in PENDING.iterdir()} == {"receipt.json", "layout.npz", "bits.u8"}, "unexpected files"
    )
    PENDING.rename(ROOT)
    return dict(
        receipt=hashlib.sha256(proof).hexdigest(),
        bits=state.hexdigest(),
        source_bytes=source_bytes,
        bytes=sum(p.stat().st_size for p in ROOT.iterdir()),
    )


if __name__ == "__main__":
    from casmi import usage

    with usage.Scope() as scope:
        result = publish()
    print(json.dumps(dict(**result, process=usage.process(), usage=scope.report())))
