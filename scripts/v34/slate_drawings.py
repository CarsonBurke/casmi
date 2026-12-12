"""Audit the drawing behind each retained Direct observation. No outcome columns or fits."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import random_access, release_random
from casmi.chem import ELEMENT_INDEX, ELEMENTS, MetricKeys, hill, morgan_cache, pack_morgan, parse_formula
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import mol_cache
from casmi.receipt import file_digest
from casmi.structure.certify import certificate, csr
from casmi.structure.graph import clipped, graph_cache
from casmi.usage import Scope, process
from scripts.discovery import choice, choice_inputs
from scripts.discovery import choice_observations as inverse
from scripts.v34 import calibration_geometry, slate_inputs

ROOT = Path("data/tmp")
DB = Path("data/e2s/isomers")
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
PRIMARY = "13562279ace9e6666f2afa445b57a385feb6e2dc5a47bbf8593527153c3af322"


def representatives(tab, primary, written):
    """Select by score then raw key. A shared key belongs to its search drawing."""
    slots = tab.select("slot", "uid", "mk")
    require(not slots.select("uid", "mk").is_duplicated().any(), "duplicate retained key")
    require(np.array_equal(tab["slot"].to_numpy(), np.arange(len(tab))), "bad slot order")
    candidates = (
        primary.filter(pl.col("is_alt_precursor_hyp") == 0)
        .join(slots, on=["uid", "mk"], how="inner", validate="m:1")
        .sort(["slot", "score", "metric_key"], descending=[False, True, False])
    )
    require(
        candidates["score"].is_finite().all() and not candidates["score"].null_count(), "bad search score"
    )
    require(not candidates.select("slot", "metric_key").is_duplicated().any(), "duplicate raw key")
    best = candidates.unique("slot", keep="first", maintain_order=True).select(
        "slot",
        "route",
        "is_c3",
        raw_key="metric_key",
        search="smiles",
        search_formula="formula",
        winning_score="score",
    )
    rows = (
        tab.join(best, on="slot", how="left", validate="1:1", maintain_order="left")
        .join(written, on="wrow", how="left", validate="m:1", maintain_order="left")
        .with_columns(
            physical=pl.coalesce("search", "written"),
            physical_formula=pl.coalesce("search_formula", "writer_formula"),
            inverse=pl.coalesce("smiles", "written"),
            inverse_formula=pl.coalesce("formula", "writer_formula"),
        )
    )
    require(
        rows["metric_key"].equals(rows["raw_key"]) and rows["score"].equals(rows["winning_score"]),
        "wrong winner",
    )
    require(rows["wrow"].is_null().equals(rows["written"].is_null()), "writer row missing")
    require((rows["wmk"].is_null() | (rows["wmk"] == rows["mk"])).all(), "writer key mismatch")
    for name in ("physical", "inverse"):
        require(not rows[name].null_count() and (rows[name] != "").all(), f"missing {name}")
    return rows, candidates.filter(pl.col("slot").is_duplicated())


def source():
    base = choice_inputs.base
    ids, d, keys, tab, writer = choice_inputs.inputs()
    require(np.array_equal(tab["mk"].to_numpy(), keys[d.retain]), "wrong retained keys")
    require(ids.gather(d.owner[d.retain]).equals(tab["uid"]), "wrong owners")
    raw = choice_inputs.CANON
    search = pl.read_parquet(
        checked(base.DATA / "tmp" / raw, choice_inputs.INPUTS[raw]),
        columns=[
            "uid",
            "metric_key",
            "mk",
            "score",
            "route",
            "is_c3",
            "smiles",
            "formula",
            "is_alt_precursor_hyp",
        ],
    )
    release = json.loads(checked(base.WRITER / "receipt.json", base.RELEASE).read_bytes())
    written = (
        pl.read_parquet(
            checked(base.WRITER / "offers.parquet", release["outputs"]["offers.parquet"]["sha256"]),
            columns=["metric_key", "smiles"],
        )
        .rename({"metric_key": "wmk", "smiles": "written"})
        .with_row_index("wrow")
    )
    with np.load(checked(inverse.TARGET, choice.OBSERVED), allow_pickle=False) as f:
        obs = dict(f)
    require(obs["slots"].item() == inverse.slot_hash(tab["uid"], tab["mk"]), "wrong observed slots")
    rows, aliased = representatives(tab, search, written)
    return rows, aliased, writer, obs


def support(rows, aliased):
    literals = pl.concat([rows["physical"], rows["inverse"], rows["written"], aliased["smiles"]])
    names = literals.drop_nulls().unique().alias("smiles")
    out = dict(
        slots=len(rows),
        names=len(names),
        aliased=aliased["slot"].n_unique(),
        aliases=len(aliased),
        shared=rows.drop_nulls(["search", "written"]).height,
        writer_alternates=(rows["search"] != rows["written"]).sum(),
        different_literal=(rows["physical"] != rows["inverse"]).sum(),
        different_formula=(rows["physical_formula"] != rows["inverse_formula"]).sum(),
        different_raw_key=(rows["metric_key"] != rows["mk"]).sum(),
        missing_formulas=rows.filter(pl.col("physical_formula").fill_null("") == "")
        .group_by("route")
        .len()
        .to_dicts(),
    )
    return names, out


def _columns(store):
    col = store.columns()
    for a in col.values():
        random_access(a)
    return {k: np.asarray(a) for k, a in col.items()}


def _read(store, names):
    # A large binary search touches most pages in a memory mapped hash index.
    hits = pl.concat([store.found(chunk.to_series()) for chunk in names.to_frame().iter_slices(4096)]).sort(
        "row"
    )
    require(hits["smiles"].n_unique() == len(hits), "duplicate spelling in cache index")
    return dict(hits.select("smiles", "row").iter_rows())


def graphs_and_bits(names):
    """Read each graph once, retaining small copied slices, never the mapped source pages."""
    store = graph_cache()
    manifest = json.loads((store.root / "database.json").read_bytes())
    meta = json.loads((DB / "meta.json").read_bytes())
    require(manifest["store_build"] == meta["build"] and manifest["rows"] == meta["rows"], "wrong DB order")
    fp = np.load(DB / "fp.npy", mmap_mode="r", allow_pickle=False)
    require(len(fp) == meta["rows"] and fp[0].nbytes == 256, "wrong DB fingerprint layout")
    random_access(fp)
    col = _columns(store)
    graphs, bits = {}, {}
    for i, (s, r) in enumerate(_read(store, names).items()):
        if i % 1024 == 0:
            release_random()
        if col["status"][r] == 0:
            a = slice(*col["atom_off"][r : r + 2])
            b = slice(*col["bond_off"][r : r + 2])
            graphs[s] = col["atom"][a].copy(), col["bond"][b].copy(), col["bond_feat"][b].copy()
        if r < len(fp):
            bits[s] = fp[r].tobytes()
    release_random()
    common = morgan_cache()
    index, _, off = common.arrays()
    random_access(index)
    random_access(off)
    sparse = _read(common, names)
    packed = pack_morgan(index, off, np.asarray(list(sparse.values()), dtype=np.int64))
    for s, p in zip(sparse, packed, strict=True):
        b = p.tobytes()
        require(bits.setdefault(s, b) == b, "DB and CSR masks disagree")
    release_random()
    return graphs, bits


def check_mols(names, graphs):
    """Compare the molecules used for physical evidence against independent graph records."""
    store = mol_cache()
    col = _columns(store)
    available, missing = {}, set()
    for i, (s, r) in enumerate(_read(store, names).items()):
        if i % 1024 == 0:
            release_random()
        if col["status"][r] >= 2:
            continue
        available[s] = r
        a = slice(*col["atom_off"][r : r + 2])
        b = slice(*col["bond_off"][r : r + 2])
        atoms, ends, feats = col["atom_feat"][a], col["bonds"][b], col["bond_feat"][b]
        if s in graphs:
            x, y, z = graphs[s]
            require(np.array_equal(atoms, clipped(x)), "atom order or features differ")
            require(np.array_equal(ends, y) and np.array_equal(feats, z), "bonds differ")
        else:
            missing.add(s)
            if np.any((atoms[:, 3] == 0) | (atoms[:, 3] == 4)) or (
                "hydrogens" not in col and np.any(atoms[:, 2] == 4)
            ):
                continue
            x = atoms.copy()
            x[:, 3] -= 2
            if "hydrogens" in col:
                x[:, 2] = col["hydrogens"][a]
            graphs[s] = x, ends.copy(), feats.copy()
    release_random()
    return available, missing


def masks(rows, writer, bits):
    """Rebuild the signed Direct mask from its original lookup path. No cache fills."""
    path = checked(ROOT / "v32_full_run_20261211/fp_cache_eval_1012_v13cond.npz", inverse.FP)
    names = rows["inverse"].to_list()
    search = rows["search"].is_not_null().to_numpy()
    matrix = np.empty((len(rows), 256), np.uint8)
    with np.load(path, allow_pickle=True) as f:
        want = set(names)
        pos = {s: i for i, s in enumerate(f["smiles"]) if s in want}
        index = np.array([pos.get(s, -1) for s in names])
        first = search & (index >= 0)
        matrix[first] = f["fp_u8"][index[first]]
    second = np.flatnonzero(search & ~first)
    matrix[second] = np.frombuffer(b"".join(bits[names[i]] for i in second), np.uint8).reshape(-1, 256)
    matrix[~search] = writer["fp"][rows["wrow"].filter(~search).to_numpy()]
    require(matrix.any(axis=1).all(), "empty inverse fingerprint")
    cross = 0
    for i, s in enumerate(names):
        if s in bits:
            require(bits[s] == matrix[i].tobytes(), "inverse differs from fingerprint for spelling")
            cross += bool(first[i] or not search[i])
    for i, s in rows.select("wrow", "written").drop_nulls().iter_rows():
        b = writer["fp"][i].tobytes()
        require(bits.setdefault(s, b) == b, "writer differs from stored fingerprint")
    for i, s in enumerate(names):
        require(bits.setdefault(s, matrix[i].tobytes()) == matrix[i].tobytes(), "inconsistent reused mask")
    return matrix, dict(
        first=int(first.sum()), second=len(second), writer=int((~search).sum()), crosscheck=cross
    )


def replay(rows, matrix, obs):
    """Reproduce all seven archived inverse terms and the pair tables in exact slot order."""
    path = checked(ROOT / "v32_full_slates_20261211/spec2fp_query_cache_1012q.npz", inverse.ENC)
    with np.load(path, allow_pickle=False) as z:
        enc = dict(z)
    index = {int(i): j for j, i in enumerate(enc["mol_ids"])}
    ids, owner = np.unique(rows["uid"].to_numpy(), return_inverse=True)
    require(len(index) == 954 and np.all(np.diff(owner) >= 0), "wrong encoder or owner order")
    out = []
    off = 0
    for uid, slots in zip(
        ids, np.split(np.arange(len(rows)), np.flatnonzero(np.diff(owner)) + 1), strict=True
    ):
        fp = matrix[slots]
        out.append(inverse.inverse(fp, index[int(uid.split(":")[1])], enc))
        a, b = inverse.overlap(fp)
        sl = slice(off, off + len(a))
        require(
            np.array_equal(a, obs["intersection"][sl]) and np.array_equal(b, obs["union"][sl]),
            "wrong pair masks",
        )
        off += len(a)
    require(off == len(obs["intersection"]) == len(obs["union"]), "wrong pair order")
    require(np.array_equal(np.vstack(out), obs["direct"]), "inverse numeric mismatch")
    return owner


def formula(graph):
    atoms = graph[0]
    c = np.bincount(atoms[:, 0], minlength=len(ELEMENTS))
    c[ELEMENT_INDEX["H"]] += atoms[:, 2].sum()
    return hill(dict(zip(ELEMENTS, c.tolist(), strict=True))), int(atoms[:, 3].sum())


def signature(graph):
    atoms, ends, feats = graph
    e, h, q, arom = atoms[:, [0, 2, 3, 4]].T.astype(np.int64)
    labels = e | ((q + 16) << 8) | (h << 16) | (arom << 24)
    exact = certificate(labels, *csr(len(e), ends, feats[:, 0]))
    skeleton = certificate(e, *csr(len(e), ends, np.ones(len(ends), np.int64)))
    require(len(exact) and len(skeleton), "unresolved graph certificate")
    return exact.tobytes(), skeleton.tobytes()


def aliases(pairs, graphs, formulas, bits):
    shapes = {}
    kinds = Counter()
    changed = []
    for i, x, y in pairs:
        if x == y:
            kinds["literal"] += 1
            continue
        if x not in graphs or y not in graphs:
            kinds["no_graph"] += 1
            continue
        for s in (x, y):
            if s not in shapes:
                shapes[s] = signature(graphs[s])
        a, b = shapes[x], shapes[y]
        if a[0] == b[0]:
            kinds["same_graph"] += 1
        else:
            changed.append(i)
            if formulas[x][0] != formulas[y][0]:
                kinds["different_formula"] += 1
            elif formulas[x][1] != formulas[y][1]:
                kinds["different_charge"] += 1
            elif a[1] == b[1]:
                kinds["same_skeleton_other_drawing"] += 1
            else:
                kinds["other_connectivity"] += 1
    both = [(bits[x], bits[y]) for _, x, y in pairs if x in bits and y in bits]
    return dict(
        classes=kinds, comparable_masks=len(both), different_masks=sum(x != y for x, y in both)
    ), changed


def cleared_aliases(aliased):
    """Check the counterfactual rank source only on keys with multiple retained raw search offers."""
    path = ROOT / "v32_full_run_20261211/part5_v32_zeroshot_dropalt_export/v32_zs_dropalt_oof_scores.parquet"
    cols = ["uid", "metric_key"]
    terms = pl.read_parquet(checked(path, PRIMARY), columns=cols + ["ll_E", "c1_term"])
    return (
        aliased.join(terms, on=cols, how="left", validate="1:1")
        .with_columns(clear=pl.col("ll_E") + pl.col("c1_term"))
        .sort(["slot", "clear", "metric_key"], descending=[False, True, False])
        .unique("slot", keep="first", maintain_order=True)
        .select("slot", "smiles")
    )


def verify_grid(d, owner, mol_rows, formula_id, generated):
    """Test every slot and every occurrence, not just the set of scan and molecule pairs."""
    require(np.array_equal(owner, d["owner"]), "owner mismatch")
    require(np.array_equal(np.r_[0, np.flatnonzero(np.diff(owner)) + 1], d["start"]), "ragged boundaries")
    require(np.array_equal(generated, d["generated"]), "origin mismatch")
    require(np.array_equal(mol_rows, d["mol_rows"]), "physical drawing mismatch")
    require(np.array_equal(formula_id, d["formula_id"]), "formula mapping mismatch")
    scan_owner, off, inst = d["scan_owner"], d["slot_off"], d["slot_instance"]
    scans, rows = d["scan_ids"], d["rows"]
    require((scans >= 0).all() and (scans < len(scan_owner)).all(), "invalid scan")
    require(len(off) == len(owner) + 1 and off[0] == 0 and off[-1] == len(inst), "invalid slot offsets")
    require(
        (inst >= 0).all() and (inst < len(rows)).all() and len(scans) == len(rows), "out of range instance"
    )
    require(np.unique(inst).size == len(rows), "orphaned instance")
    order = np.lexsort((rows, scans))
    duplicate = (np.diff(scans[order]) == 0) & (np.diff(rows[order]) == 0)
    require(not duplicate.any(), "duplicate instance")
    copies = np.repeat(np.arange(len(owner)), np.diff(off))
    require(np.array_equal(rows[inst], mol_rows[copies]), "instance bound to wrong graph")
    counts = np.bincount(scan_owner, minlength=len(d["start"]))
    require(np.array_equal(np.diff(off), np.where(mol_rows >= 0, counts[owner], 0)), "missing acquisitions")
    require(np.array_equal(scan_owner[scans[inst]], owner[copies]), "wrong acquisition owner")
    require(np.all((np.diff(copies) != 0) | (np.diff(scans[inst]) > 0)), "duplicate or reordered acquisition")


def verify_reuse(d):
    """Compare archived physical rows to the corresponding full-grid occurrence."""
    root = slate_inputs.TRANSFER
    meta = json.loads(checked(root / "receipt.json", slate_inputs.TRANSFER_SHA).read_bytes())

    def read(name):
        return np.load(checked(root / name, meta["files"][name]), allow_pickle=False)

    old = {}
    for i, (sid, r) in enumerate(
        zip(np.repeat(read("scan_ids.npy"), 2), read("rows.npy").ravel(), strict=True)
    ):
        old.setdefault((sid, r), i)
    reuse = np.array([old.get(pair, -1) for pair in zip(d["scan_ids"], d["rows"], strict=True)])
    require(
        len(old) == np.count_nonzero(reuse >= 0) and np.array_equal(d["reuse"], reuse), "wrong cached graph"
    )
    return len(old)


def formula_repair(raw, formulae):
    """Only replace an empty field backed by an exact uncharged molecular graph."""
    out = raw.astype(object).copy()
    for i in np.flatnonzero(raw == ""):
        text, charge = formulae[i]
        if charge == 0 and text:
            out[i] = text
    return out


def _pair_table(owner, obs):
    starts = np.r_[0, np.flatnonzero(np.diff(owner)) + 1, len(owner)]
    width = np.diff(starts)
    pairs = width @ (width - 1) // 2
    den = obs["union"].astype(np.int32)
    num = obs["intersection"].astype(np.int32)
    require(
        len(den) == pairs == len(num) and np.all((den > 0) & (num >= 0) & (num <= den)), "bad pair tables"
    )
    return starts, num, den


def collision_pairs(owner, formula, obs):
    """Select only exact fingerprint ties within formula, in the archived Direct pair order."""
    starts, num, den = _pair_table(owner, obs)
    left, right = calibration_geometry._edges(starts, np.flatnonzero(num == den))
    same = formula[left] == formula[right]
    return left[same], right[same]


def neighborhoods(owner, old, fixed, obs, flags):
    starts, num, den = _pair_table(owner, obs)
    left, right = calibration_geometry._edges(starts)
    before = old[left] == old[right]
    after = fixed[left] == fixed[right]
    require(not (before & ~after).any(), "repair split a known formula")

    def tally(mask=None):
        # A dense bit per slot avoids sorting two endpoint vectors per pair category.
        touched = np.zeros(len(owner), bool)
        select = slice(None) if mask is None else mask
        touched[left[select]] = touched[right[select]] = True
        ix = np.flatnonzero(touched)
        return {
            "pairs": len(left) if mask is None else int(mask.sum()),
            "owners": len(np.unique(owner[ix])),
            "slots": len(ix),
            **{k: int(f[ix].sum()) for k, f in flags.items()},
        }

    added = after & ~before
    near = 2 * num >= den
    tied = before & (num == den)
    result = dict(
        all=tally(),
        same=tally(before),
        near50=tally(before & near),
        near70=tally(before & (10 * num >= 7 * den)),
        tied_bits=tally(tied),
        added=tally(added),
        added_near50=tally(added & near),
    )
    return result, left[tied], right[tied]


def collisions(physical, graphs, direct, owner, left, right):
    """Can the graph presented to Forward distinguish the inverse's exact mask collisions?"""
    # Compare the clipped features actually stored. Distinguish a different
    # element skeleton from changed bonds on the same skeleton.
    ix = np.unique(np.r_[left, right])
    certs = {}
    for i in ix:
        s = physical[i]
        if s not in certs:
            a, b, f = graphs[s]
            certs[s] = signature((clipped(a), b, f))
    levels = np.array(
        [
            0 if x == y else 1 if x[1] == y[1] else 2
            for x, y in ((certs[physical[i]], certs[physical[j]]) for i, j in zip(left, right, strict=True))
        ]
    )
    same = levels == 0
    return dict(
        graph_equal=int(same.sum()),
        same_skeleton_other_graph=int((levels == 1).sum()),
        distinct_skeleton=int((levels == 2).sum()),
        graph_equal_owners=len(np.unique(owner[left[same]])),
        inverse_max_abs=float(np.max(np.abs(direct[left] - direct[right]), initial=0)),
    )


def run():
    receipt = json.loads(checked(slate_inputs.ROOT / "receipt.json", PROJECTION).read_bytes())
    require(receipt["store"] == mol_cache().root.name and receipt["allow_promotion"] is False, "wrong store")
    d, _ = slate_inputs.load(PROJECTION)
    rows, aliased, writer, obs = source()
    require(receipt["slots"] == obs["slots"].item(), "slot bindings differ")
    names, info = support(rows, aliased)
    info.update(slots_sha256=receipt["slots"], projection=PROJECTION, inverse=choice.OBSERVED)
    key_cache = MetricKeys()
    keys = {
        s: k.decode()
        for chunk in names.to_frame().iter_slices(4096)
        for s, k in key_cache.held(chunk.to_series()).iter_rows()
    }
    for names_col, key_col in (("physical", "mk"), ("inverse", "mk"), ("written", "wmk")):
        require(
            all(keys.get(s) == k for s, k in rows.select(names_col, key_col).drop_nulls().iter_rows()),
            "key mismatch",
        )
    require(
        all(keys.get(s) == k for s, k in aliased.select("smiles", "mk").iter_rows()), "alias key mismatch"
    )
    graphs, bits = graphs_and_bits(names)
    mols, fallback = check_mols(names, graphs)
    info.update(
        graphs=len(graphs), masks=len(bits), keys=len(keys), mols=len(mols), graph_fallback=len(fallback)
    )
    matrix, info["fp"] = masks(rows, writer, bits)
    owner = replay(rows, matrix, obs)
    sr = rows["s_ret"].to_numpy()
    info["v32_max_sret_error"] = float(np.nanmax(np.abs(sr - obs["direct"][:, 0])))
    require(
        np.array_equal(np.isfinite(sr), rows["search"].is_not_null().to_numpy())
        and info["v32_max_sret_error"] < 3e-5,
        "wrong v32 score",
    )
    physical = rows["physical"].to_list()
    mol_rows = np.array([mols[s] for s in physical])
    native = rows["physical_formula"].to_numpy()
    orig = slate_inputs.formula_groups(native)
    verify_grid(d, owner, mol_rows, orig, rows["is_c3"].fill_null(1).cast(pl.Boolean).to_numpy())
    info["reuse"] = verify_reuse(d)
    info.update(instances=len(d["rows"]), votes=len(d["slot_instance"]), projected_mols=len(set(physical)))
    formulas = {s: formula(g) for s, g in graphs.items()}
    missing = set(physical) - formulas.keys()
    require(not missing, f"unresolved endpoint formulas {len(missing)}")
    values = [formulas[s] for s in physical]
    bad = np.asarray(
        [bool(t) and hill(parse_formula(t)) != f for t, (f, _) in zip(native, values, strict=True)]
    )
    info["nonempty_formula_conflicts"] = Counter(rows["route"].fill_null("writer").filter(bad))
    info["charged"] = sum(q != 0 for f, q in values)
    repaired = formula_repair(native, values)
    info["filled"] = int((repaired != native).sum())
    info["missing_charges"] = Counter(str(values[i][1]) for i in np.flatnonzero(native == ""))
    fixed = slate_inputs.formula_groups(repaired)
    info["fixed_group_sha256"] = hashlib.sha256(fixed.tobytes()).hexdigest()
    shared = list(rows.select("slot", "search", "written").drop_nulls().iter_rows())
    alternate = [
        (i, physical[i], s) for i, s in aliased.select("slot", "smiles").iter_rows() if physical[i] != s
    ]
    all_pairs = list(rows.select("slot", "physical", "inverse").iter_rows())
    info["shared_graphs"], shared_diff = aliases(shared, graphs, formulas, bits)
    info["search_aliases"], search_diff = aliases(alternate, graphs, formulas, bits)
    info["actual"], actual_diff = aliases(all_pairs, graphs, formulas, bits)
    cleared = [(i, physical[i], s) for i, s in cleared_aliases(aliased).iter_rows()]
    info["clear_origins"], _ = aliases(cleared, graphs, formulas, bits)
    flags = dict(
        actual=np.isin(rows["slot"], actual_diff),
        alternate_writer=np.isin(rows["slot"], shared_diff),
        alternate_search=np.isin(rows["slot"], search_diff),
        changed_raw_key=(rows["metric_key"] != rows["mk"]).fill_null(False).to_numpy(),
        missing_formula=native == "",
        formula_conflict=bad,
    )
    info["neighborhoods"], left, right = neighborhoods(owner, orig, fixed, obs, flags)
    info["collision_graphs"] = collisions(physical, graphs, obs["direct"], owner, left, right)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with Scope() as scope:
        result = run()
    result.update(code=file_digest(Path(__file__)), usage=process(), scope=scope.report())
    text = json.dumps(result, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
