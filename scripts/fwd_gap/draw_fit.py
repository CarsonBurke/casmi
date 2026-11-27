"""Seal paired canonical and corpus-drawing epochs on one guarded scan schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.chem import ELECTRON
from casmi.compile_cache import grant
from casmi.e2s.kpack import GatheredStore, PackedSpectra, PackedStore, RaggedCollator, first_unique
from casmi.forward.data import I_H, I_O, M_H, M_H2O, MATCH_ABS, MATCH_PPM, N_H, N_LOSS
from casmi.molstore import COLUMNS, GROUPS, MolStore
from casmi.omni.data import fresh
from casmi.omni.startup import file_identity, step_codec
from scripts.frag_physics.roster import V2, Inputs, read
from scripts.omni_np.fitrows import CORPUS_KEYS, SCAN_META
from scripts.path_ion_full.audit import open_audit
from scripts.path_ion_full.pack import OUTPUTS, open_epoch
from scripts.path_ion_full.train import open_fit

FORMAT = "causal-forward-drawing-v1"
GUARD = Path("data/tmp/path_ion_full_20261126/audit.json")
RAW = Path("molstore/corpus")
STORE = Path("e2s/kgroups")


def verify_fit(data, audit):
    inputs = Inputs()
    guard = open_audit(inputs.bind(audit))
    epoch_path = Path(guard["epoch"]["path"])
    parent, _, _ = open_fit(audit, epoch_path)
    roster = read(inputs.bind(data / "tmp/frag_physics_20261126/roster.json"))
    exposure = data / V2 / "receipt.json"
    seal = read(inputs.bind(exposure, roster["inputs"][str(exposure.resolve())]))
    training = read(inputs.bind(data / V2 / "training/receipt.json", seal["source_hashes"][str(V2 / "training/receipt.json")]))
    if training["selected_step"] != 5180:
        raise ValueError("original corpus graph lineage no longer binds historical fit")

    raw = data / RAW
    source_names = [f"{k}.npy" for k in (*COLUMNS, *(name for name in GROUPS if name is not None))]
    stamps = {str((raw / name).resolve()): file_identity(raw / name) for name in source_names}
    for rel, digest in training["hashes"].items():
        if rel.startswith(f"data/{RAW}/"):
            inputs.bind(data / RAW / Path(rel).name, digest)
    for label, path in (("pack", data / STORE / "packed"), ("spectra", data / STORE / "spectra")):
        layout = guard["fit_binding"]["layout"]
        directory, files = ("pack", "packed_files") if label == "pack" else ("spectra", "spectrum_files")
        if Path(layout[directory]).resolve() != path.resolve():
            raise ValueError(f"incorrect signed {label} source")
        for name, expected in layout[files].items():
            source = path / name
            if file_identity(source) != expected:
                raise ValueError(f"signed {label} source changed: {name}")
            stamps[str(source.resolve())] = expected

    def guarded(path):
        return inputs.bind(path, guard["inputs"][str(path)])

    owner_table = pl.read_parquet(guarded(data / SCAN_META), columns=["mol_id"])
    scans = parent.roster[:, 1]
    owners = owner_table["mol_id"].to_numpy()[scans].astype(np.int64)
    unique, index, inverse = np.unique(owners, return_index=True, return_inverse=True)
    representatives = parent.roster[index, 0]
    if not np.array_equal(parent.roster[:, 0], representatives[inverse]) or len(unique) != 240400:
        raise ValueError("guarded drawing changed the physical scan-owner correspondence")
    corpus_path = guarded(data / "corpus/structures.parquet")
    corpus = pl.read_parquet(corpus_path, columns=["mol_id", "key", "smiles"])
    keys = pl.read_parquet(guarded(data / CORPUS_KEYS), columns=["mol_id", "metric_key"])
    if (not np.array_equal(keys["mol_id"].to_numpy(), corpus["mol_id"].to_numpy())
            or not np.array_equal(corpus["mol_id"].to_numpy(), np.arange(len(corpus)))):
        raise ValueError("original corpus spellings or keys lost their physical order")
    manifest = read(inputs.bind(Path(guard["corpus"]) / "manifest.json", guard["fit_binding"]["corpus"]))
    veto = pl.read_parquet(inputs.bind(Path(guard["corpus"]) / "blocked-keys.parquet",
                                      manifest["outputs"]["blocked-keys.parquet"]), columns=["metric_key"])["metric_key"]
    blocked_owners = np.load(inputs.bind(Path(guard["corpus"]) / "blocked-owners.npy",
                                        manifest["outputs"]["blocked-owners.npy"]), allow_pickle=False)
    copy_file = Path(guard["corpus"]) / "blocked-copy-scans.npy"
    blocked_scans = np.load(inputs.bind(copy_file, manifest["outputs"][copy_file.name]), allow_pickle=False)
    overlap = {
        "raw_owner_key": int(corpus["key"].gather(unique).is_in(veto.implode()).sum()),
        "corrected_owner_key": int(keys["metric_key"].gather(unique).is_in(veto.implode()).sum()),
        "veto_owner": int(np.intersect1d(unique, blocked_owners).size),
        "veto_scan": int(np.intersect1d(scans, blocked_scans).size),
    }
    if (any(overlap.values()) or corpus["key"].gather(unique).null_count()
            or (keys["metric_key"].gather(unique).str.len_bytes().fill_null(0) != 14).any()):
        raise ValueError(f"alternate corpus drawing fails signed owner or acquisition closure: {overlap}")
    store = MolStore(raw)
    representative = PackedStore(data / STORE / "packed")
    expected = (store.atom_off, store.bond_off, store.frag_off)
    alternate = (representative.atom_off, representative.bond_off, representative.frag_off)
    if (len(store) != len(corpus) or (store.status[unique] == 2).any()
            or not np.array_equal(store.status[unique], representative.status[representatives])
            or any(not np.array_equal(np.diff(a)[unique], np.diff(b)[representatives])
                   for a, b in zip(expected, alternate, strict=True))):
        raise ValueError("original representation changes more than the audited drawing convention")
    return (parent, epoch_path, owners, unique, representatives, store, representative,
            PackedSpectra.load(data / STORE / "spectra"), inputs.digests, stamps, overlap)


@njit(cache=True, nogil=True)
def window_width(sorted_mz, span):
    """Count the most observations falling in an interval of the given width."""
    largest = 0
    lo = 0
    for hi in range(len(sorted_mz)):
        while sorted_mz[hi] - sorted_mz[lo] > span:
            lo += 1
        largest = max(largest, hi - lo + 1)
    return largest


@njit(cache=True, nogil=True)
def formula_bounds(raw_mass, raw_formula, raw_off, rep_mass, rep_formula, rep_off, owner, row, max_mz):
    extra = np.zeros(len(owner), dtype=np.int64)
    hits = np.zeros(len(owner), dtype=np.int64)
    added_rows = np.zeros(len(raw_mass), dtype=np.bool_)
    for i in range(len(owner)):
        a, b = raw_off[owner[i]], raw_off[owner[i] + 1]
        c, d = rep_off[row[i]], rep_off[row[i] + 1]
        mass = raw_mass[a:b]
        order = np.argsort(mass)
        sorted_mass = mass[order]
        span = 2 * (max(MATCH_PPM * 1e-6 * max_mz[i], MATCH_ABS) + .000002)
        hits[i] = window_width(sorted_mass, span)
        used = np.zeros(d - c, dtype=np.bool_)
        j = c
        for p in order:
            target = mass[p]
            while j < d and rep_mass[j] < target:
                j += 1
            k = j
            found = False
            while k < d and rep_mass[k] == target:
                if (not used[k - c] and raw_formula[a + p, I_H] == rep_formula[k, I_H]
                        and raw_formula[a + p, I_O] == rep_formula[k, I_O]):
                    used[k - c] = True
                    found = True
                    break
                k += 1
            if not found:
                extra[i] += 1
                added_rows[a + p] = True
    return extra, hits, np.flatnonzero(added_rows)


@njit(cache=True, nogil=True)
def extra_edge_bound(mz, off, scans, owners, extra_off, extra_ids, masses, formulas, charge, carrier, carrier_h):
    """Overcount only matches to added neutral rows, including width and precursor slack."""
    bounds = np.empty(len(scans), dtype=np.int64)
    for i in range(len(scans)):
        lo, hi = extra_off[owners[i]], extra_off[owners[i] + 1]
        if lo == hi:
            bounds[i] = 0
            continue
        scan = scans[i]
        observed = mz[off[scan]:off[scan + 1]]
        width = max(MATCH_PPM * 1e-6 * observed[-1], MATCH_ABS) + .000002
        proton_h = 1 if charge[scan] > 0 else -1
        own_carrier = not np.isnan(carrier[scan])
        electron = charge[scan] * ELECTRON
        count = 0
        for j in range(lo, hi):
            row = extra_ids[j]
            h, o = formulas[row, I_H], formulas[row, I_O]
            for k in range(2 if own_carrier else 1):
                delta = proton_h * M_H if k == 0 else carrier[scan]
                dh = proton_h if k == 0 else carrier_h[scan]
                for loss in range(min(N_LOSS, o + 1)):
                    for shift in range(-(N_H // 2), N_H // 2 + 1):
                        if h + shift + dh < 2 * loss:
                            continue
                        ion = masses[row] + shift * M_H - loss * M_H2O + delta - electron
                        if observed[0] - width <= ion <= observed[-1] + width:
                            count += (np.searchsorted(observed, ion + width, side="right")
                                      - np.searchsorted(observed, ion - width))
        bounds[i] = count
    return bounds


def common_layout(parent, epoch_path, owners, unique, representatives, raw, rep, spectra):
    """Retain owner and scan placement and widen only capacities the alternate can reach."""
    scans = parent.roster[:, 1]
    if np.any(spectra.off[scans] >= spectra.off[scans + 1]):
        raise ValueError("an admitted acquisition has no observed peaks")
    where = np.searchsorted(unique, owners)
    max_mz = np.zeros(len(unique))
    np.maximum.at(max_mz, where, spectra.mz[spectra.off[scans + 1] - 1])
    extra, hits, extra_rows = formula_bounds(raw.formula_mass, raw.formulas, raw.formula_off,
                                              rep.formula_mass, rep.formulas, rep.formula_off,
                                              unique, representatives, max_mz)
    extra_edges = extra_edge_bound(spectra.mz, spectra.off, scans, where, np.r_[0, np.cumsum(extra)], extra_rows,
                                   raw.formula_mass, raw.formulas, spectra.charge, spectra.carrier_mass, spectra.carrier_h)
    if hits.max() > 32:
        raise ValueError(f"conservative raw formula window {hits.max()} exceeds native maximum 32")
    with np.load(epoch_path / "index.npz", allow_pickle=False) as idx:
        scan_off, bucket = idx["scan_off"], idx["bucket"]
    lengths = np.diff(raw.formula_off)
    formulas = np.array([lengths[first_unique(owners[a:b])[0]].sum()
                         for a, b in zip(scan_off[:-1], scan_off[1:], strict=True)])
    item_rows = np.add.reduceat(lengths[owners], scan_off[:-1]) + 1
    extra_by_batch = np.add.reduceat(extra_edges, scan_off[:-1])
    quantize = lambda n: ((int(n) + 63) // 64) * 64  # noqa: E731
    shapes = []
    for b, shape in enumerate(parent.shapes):
        pick = bucket == b
        shapes.append(replace(shape, formulas=max(shape.formulas, quantize(formulas[pick].max())),
                              item_rows=max(shape.item_rows, quantize(item_rows[pick].max())),
                              edges=quantize(shape.edges + extra_by_batch[pick].max())))
    summary = {"extra_formula_owners": int(np.count_nonzero(extra)), "extra_formulas": int(extra.sum()),
               "max_added_edges_bound_by_bucket": [int(extra_by_batch[bucket == b].max()) for b in range(len(shapes))],
               "hits": max(parent.hits, int(hits.max())), "raw_formula_window_bound": int(hits.max())}
    return tuple(shapes), summary, scan_off, bucket


def copy_fields(source, target):
    for name, previous in source.items():
        destination = target[name]
        slices = tuple(slice(None, n) for n in previous.shape)
        destination[slices] = previous.numpy()


def write_epochs(path, parent, epoch_path, shapes, hits, scan_off, bucket, owners, raw, spectra):
    """Write both lanes as PathIon epochs; physical spectra remain in the same slots."""
    original = read(epoch_path / "manifest.json")
    lanes = ("canonical", "corpus")
    direct = all(old.layout() == new.layout() for old, new in zip(parent.shapes, shapes, strict=True))
    datasets = {name: path / name for name in lanes}
    for directory in datasets.values():
        directory.mkdir()
    graph = GatheredStore(raw, np.arange(len(raw)))
    collators = tuple(RaggedCollator(graph, spectra, shape) for shape in shapes)
    sizes = np.array([shape.layout()[1] for shape in shapes], dtype=np.int64)[bucket]
    offsets = {lane: np.zeros(len(parent) + 1, dtype=np.int64) for lane in lanes}
    digest = {lane: hashlib.sha256() for lane in lanes}
    workers = max(1, grant() - 1)

    observe = ("s_adduct", "s_lib", "s_domain", "s_charge", "s_ce", "s_pmz", "s_carrier_mass", "s_carrier_h",
               "s_peaks", "p_mz", "p_w", "i_spec", "i_mol")

    def build(i):
        b = int(bucket[i])
        a, z = scan_off[i:i + 2]
        coll = collators[b]
        buf = fresh(coll.nbytes)
        if coll(owners[a:z], parent.roster[a:z, 1], out=buf)["n_spectra"] != z - a:
            raise ValueError(f"alternate collator dropped acquisitions in step {i}")
        src = parent.shapes[b].views(parent.steps.load(i, int(parent.steps.nbytes[i])))
        dst = coll.views(buf)
        for name in observe:
            if not np.array_equal(src[name].numpy().view(np.uint8), dst[name].view(np.uint8)):
                raise ValueError(f"paired observation field {name} or RNG layout changed in step {i}")
        codec = step_codec()
        alternate = codec.compress(buf, asbytes=True)
        if direct:
            return (None, alternate)
        canonical = fresh(coll.nbytes)
        copy_fields(src, coll.views(canonical))
        return (codec.compress(canonical, asbytes=True), alternate)

    with (datasets["canonical"] / "steps.bin").open("wb") as ca, (datasets["corpus"] / "steps.bin").open("wb") as co:
        files = {"canonical": ca, "corpus": co}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            width = 2 * workers
            for start in range(0, len(parent), width):
                todo = range(start, min(start + width, len(parent)))
                for i, result in zip(todo, pool.map(build, todo), strict=True):
                    for lane, blob in zip(lanes, result, strict=True):
                        if blob is not None:
                            files[lane].write(blob)
                            digest[lane].update(blob)
                            offsets[lane][i + 1] = offsets[lane][i] + len(blob)
                    if (i + 1) % 100 == 0:
                        print(f"sealed paired drawing buffers {i + 1}/{len(parent)}", flush=True)
    outputs = {}
    for lane, dest in datasets.items():
        if lane == "canonical":
            (dest / "roster.npy").symlink_to((epoch_path / "roster.npy").resolve())
        else:
            np.save(dest / "roster.npy", np.column_stack((owners, parent.roster[:, 1])), allow_pickle=False)
        if lane == "canonical" and direct:
            (dest / "steps.bin").unlink()
            (dest / "steps.bin").symlink_to((epoch_path / "steps.bin").resolve())
            (dest / "index.npz").symlink_to((epoch_path / "index.npz").resolve())
            step_digest = original["outputs"]["steps.bin"]["digest"]
        else:
            np.savez(dest / "index.npz", offsets=offsets[lane], bucket=bucket, sizes=sizes, scan_off=scan_off)
            step_digest = {"bytes": int(offsets[lane][-1]), "sha256": digest[lane].hexdigest()}
        files = {name: {"identity": file_identity(dest / name),
                        "digest": step_digest if name == "steps.bin" else receipt.file_digest(dest / name)}
                 for name in OUTPUTS}
        manifest = original | {"shapes": [asdict(shape) for shape in shapes], "hits": hits, "outputs": files,
                               "storage": {"uncompressed_bytes": int(sizes.sum()), "compressed_bytes": step_digest["bytes"]},
                               "drawing_arm": lane, "source_code": receipt.file_digest(Path(__file__))}
        receipt.write(dest / "manifest.json", manifest)
        outputs[lane] = receipt.file_digest(dest / "manifest.json")
    return outputs


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def open_drawing_fit(path: Path, audit: Path):
    """Load both immutable arms and cross-check the shared physical schedule."""
    proof = read(path / "admission.json")
    parent_manifest = Path(proof["parent_path"])
    if (proof["format"] != FORMAT or receipt.file_digest(audit) != proof["audit"]
            or receipt.file_digest(parent_manifest / "manifest.json") != proof["parent"]
            or any(proof["overlap"].values())):
        raise ValueError("paired drawing fit is unsealed or exposure closure changed")
    arms = {name: open_epoch(path / name, expected_corpus=proof["fit_binding"]) for name in ("canonical", "corpus")}
    a, b = arms["canonical"], arms["corpus"]
    if (any(arm.receipt != proof["arms"][name] for name, arm in arms.items())
            or a.shapes != b.shapes or a.hits != b.hits
            or not np.array_equal(a.steps.bucket, b.steps.bucket)
            or not np.array_equal(a.step_scan_count, b.step_scan_count)
            or not np.array_equal(a.roster[:, 1], b.roster[:, 1])
            or array_sha(a.step_scan_count) != proof["step_scans_sha256"]
            or array_sha(a.roster[:, 1]) != proof["scan_order_sha256"]
            or array_sha(b.roster[:, 0]) != proof["owner_order_sha256"]):
        raise ValueError("paired drawing fit lost exact common shape, updates or physical acquisitions")
    return arms


def stage(data, audit, out):
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with usage.Scope() as scope, TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        path = Path(tmp)
        (parent, epoch_path, owners, unique, representatives, raw, rep, spectra,
         inputs, source_identities, overlap) = verify_fit(data, audit)
        shapes, bounds, scan_off, bucket = common_layout(parent, epoch_path, owners, unique, representatives, raw, rep, spectra)
        print(json.dumps({"bounds": bounds, "shapes": [asdict(s) for s in shapes]}), flush=True)
        arms = write_epochs(path, parent, epoch_path, shapes, bounds["hits"], scan_off, bucket, owners, raw, spectra)
        if any(file_identity(Path(name)) != identity for name, identity in source_identities.items()):
            raise ValueError("a physical input changed during paired drawing staging")
        proof = {"format": FORMAT, "audit": receipt.file_digest(audit), "parent_path": str(epoch_path.resolve()),
                 "parent": parent.receipt, "arms": arms, "fit_binding": parent.source["corpus"], "inputs": inputs,
                 "source_identities": source_identities, "overlap": overlap, "capacity": bounds,
                 "steps": len(parent), "scans": len(owners), "owners": len(unique),
                 "scan_order_sha256": array_sha(parent.roster[:, 1]), "owner_order_sha256": array_sha(owners),
                 "step_scans_sha256": array_sha(np.diff(scan_off)), "usage": scope.report(),
                 "code": receipt.file_digest(Path(__file__))}
        receipt.write(path / "admission.json", proof)
        open_drawing_fit(path, audit)
        path.rename(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--audit", type=Path, default=GUARD)
    cli.add_argument("--out", type=Path, required=True)
    cfg = cli.parse_args()
    stage(cfg.data, cfg.audit, cfg.out)


if __name__ == "__main__":
    main()
