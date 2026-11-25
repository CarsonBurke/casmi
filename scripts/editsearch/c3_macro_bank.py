"""Build a bounded rooted motif bank from strictly held-out measured training owners."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import _certificate, _Cut, _unpack, prepare_parents
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.pack import ROLE_TRAIN
from casmi.compile_cache import grant
from casmi.generate.switch import Graph
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_mixed_pack import copy_guard
from scripts.editsearch.c3_neighbor_beam import _slates
from scripts.editsearch.c3_neighbor_inputs import C3
from scripts.editsearch.c3_preference_pack import ATLAS, CORPUS, GUARD, analog_sources, c3_key_scan_inputs

FORMAT = "c3-rooted-motif-bank-v1"
WRITER = Path("tmp/writer_analog_20261124")
OWNER_BUDGET = 8192
MAX_ATOMS = 16
GROUP_CAP = 16
SCHEMA = {"formula": pl.String, "host": pl.UInt8, "root": pl.UInt8, "element": pl.Binary,
          "hydrogens": pl.Binary, "bonds": pl.Binary, "support": pl.UInt32, "certificate": pl.Binary}


def _sample(owners: pl.DataFrame, blocked: pl.Series, count: int) -> tuple[pl.DataFrame, int]:
    eligible = (owners.filter(pl.col("metric_key").str.contains(r"^[A-Z]{14}$")
                              & pl.col("smiles").str.len_chars().gt(0)
                              & ~pl.col("metric_key").is_in(blocked.implode())
                              & ~pl.col("key").is_in(blocked.implode()))
                .sort("metric_key", "mol_id").unique("metric_key", keep="first", maintain_order=True))
    if len(eligible) < count:
        raise ValueError("the guarded measured cohort is smaller than the registered owner budget")
    places = np.linspace(0, len(eligible) - 1, count, dtype=np.int64)
    return eligible[places].select("mol_id", "metric_key", "smiles"), len(eligible)


def _allowed_owners(data: Path, slates: Path) -> tuple[pl.DataFrame, int, dict[str, Path], dict]:
    _, _, blocked, slate = _slates(data, slates)
    slate_info = read_json(slate)
    panels = data / C3 / "panels.json"
    guards = c3_key_scan_inputs(panels)
    closure = slate_info["config"]["clean_z"]["spectral"]["v3_copy"]
    pack = data / WRITER / "wpack2_p128_guarded"
    fit_path = pack / "fit_guard.json"
    analog_path = data / WRITER / "analog_store_v4_clean/meta.json"
    fit = read_json(fit_path)
    analog = read_json(analog_path)
    bank, _ = analog_sources(analog_path, pack, guards, fit["cohort_sha256"])
    if (fit["format"] != 1 or fit["inputs"].get("v3_copy_closure") != closure
            or any(fit["inputs"][role]["sha256"] != guards[role]["sha256"] for role in guards)
            or analog.get("v3_copy_closure_sha256") != closure["v3_proof"]["sha256"]
            or analog["audit"].get("v3_copy_closed_scans_in_cc") != 0
            or analog["audit"].get("v3_copy_closed_owners_in_clean_lib") != 0):
        raise ValueError("the measured motif fit and carrier must bind the complete held copy closure")

    guard_path = data / GUARD
    guard = read_json(require_digest(guard_path, slate_info["config"]["w1"]["guard"]["guard"]))
    atlas_path = require_digest(data / ATLAS, guard["inputs"][str(ATLAS)])
    corpus_path = require_digest(data / CORPUS, guard["inputs"][str(CORPUS)])
    extra_keys = require_digest(guard_path.with_name("synthetic-excluded-keys.parquet"),
                                guard["outputs"]["synthetic-excluded-keys.parquet"])
    blocked = pl.concat([blocked, pl.read_parquet(extra_keys)["metric_key"]]).unique()

    roots, held, copy_proof = copy_guard(data, panels)
    if copy_proof != closure:
        raise ValueError("the live copy components differ from the sealed macro slates")
    molecules_path = require_digest(pack / "molecules.parquet", fit["overlays"]["molecules.parquet"])
    roles_path = require_digest(pack / "s_role.npy", fit["overlays"]["s_role.npy"])
    clean_path = bank / "clean_lib.npy"
    clean = np.load(clean_path, mmap_mode="r", allow_pickle=False)
    roles = np.load(roles_path, mmap_mode="r", allow_pickle=False)
    molecules = pl.read_parquet(molecules_path, columns=["mol_id", "key", "train", "canonical"])
    spectra = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id", "mol", "n_peaks"])
    physical, local = (spectra[name].to_numpy() for name in ("spec_id", "mol"))
    corpus_owners = pl.read_parquet(corpus_path, columns=["mol_id"])["mol_id"].to_numpy()
    if (roles.shape != (len(spectra),) or clean.dtype != np.bool_ or clean.shape != (len(molecules),)
            or clean.sum() != analog["clean_lib"] or (local < 0).any() or (local >= len(molecules)).any()
            or (physical < 0).any() or (physical >= len(corpus_owners)).any() or len(corpus_owners) > len(roots)
            or not np.array_equal(corpus_owners[physical], molecules["mol_id"].to_numpy()[local])):
        raise ValueError("the writer's spectrum or carrier ordinals cross the signed physical owner table")
    measured = ((roles & ROLE_TRAIN) != 0) & (spectra["n_peaks"].to_numpy() > 0)
    if np.isin(roots[physical[measured]], held, kind="table").any():
        raise ValueError("a measured writer training acquisition crosses the full held copy closure")
    active = np.zeros(len(molecules), bool)
    active[local[measured]] = True
    atlas = pl.read_parquet(atlas_path, columns=["mol_id", "metric_key", "smiles"])
    allowed = (molecules.filter(pl.Series(active & clean) & pl.col("train") & pl.col("canonical"))
               .join(atlas, on="mol_id", validate="1:1"))
    sample, n = _sample(allowed, blocked, OWNER_BUDGET)
    paths = {"slates": slate, "joint_guard": guard_path, "atlas": atlas_path, "corpus_scans": corpus_path,
             "fit_guard": fit_path, "fit_roles": roles_path, "fit_molecules": molecules_path,
             "fit_spectra": pack / "spectra.parquet", "carrier_guard": analog_path, "clean_lib": clean_path,
             "extra_blocked_keys": extra_keys, "c3_panels": panels}
    return sample, n, paths, copy_proof


def _piece(graph: Graph, cut: _Cut) -> tuple[Graph, int]:
    atoms = [i for i in range(len(graph)) if cut.mask & (1 << i)]
    return Graph(graph.element[atoms], graph.hs[atoms], graph.bonds[np.ix_(atoms, atoms)]), atoms.index(cut.root)


def _harvest(owners: pl.DataFrame, wires: dict[str, bytes | None]) -> tuple[pl.DataFrame, dict]:
    counts = {}
    readable = 0
    for smiles in owners["smiles"]:
        wire = wires[smiles]
        if wire is None:
            continue
        readable += 1
        record = _unpack(wire)
        seen = set()
        for cut in record.cuts:
            if not 1 <= cut.mask.bit_count() <= MAX_ATOMS:
                continue
            cert = cut.rooted or _certificate(*_piece(record.graph, cut))
            key = cut.formula, int(record.graph.element[cut.outside]), cert
            if key in seen:
                continue
            seen.add(key)
            support, first, old = counts.get(key, (0, smiles, cut))
            counts[key] = support + 1, first, old
    ordered = sorted(counts, key=lambda k: (k[0], k[1], -counts[k][0], k[2]))
    graphs, result = {}, []
    for (formula, host), group in groupby(ordered, key=lambda k: k[:2]):
        for i, key in enumerate(group):
            if i == GROUP_CAP:
                break
            support, smiles, cut = counts[key]
            if smiles not in graphs:
                graphs[smiles] = _unpack(wires[smiles]).graph
            graph, root = _piece(graphs[smiles], cut)
            result.append((str(formula), host, root, graph.element.astype(np.uint8, copy=False).tobytes(),
                           graph.hs.astype(np.int8, copy=False).tobytes(), graph.bonds.astype(np.uint8, copy=False).tobytes(),
                           support, key[2]))
    return pl.DataFrame(result, schema=SCHEMA, orient="row"), {"readable_owners": readable, "unique_motifs": len(counts)}


def build(data: Path, slates: Path, out: Path) -> dict:
    with usage.Scope() as measured:
        owners, eligible, sources, closure = _allowed_owners(data, slates)
        workers = min(4, grant())
        wires = prepare_parents(owners["smiles"].to_list(), workers)
        motifs, harvest = _harvest(owners, wires)
        if motifs.is_empty():
            raise ValueError("the guarded measured fit produced no rooted motifs")
        digest = sha256(b"".join(k.encode("ascii") for k in owners["metric_key"])).hexdigest()
        out.parent.mkdir(parents=True, exist_ok=True)
        with _sealed_directory(out) as dest:
            path = dest / "motifs.parquet"
            motifs.write_parquet(path)
            config = {"format": FORMAT, "owners": len(owners), "eligible_owners": eligible, "max_atoms": MAX_ATOMS,
                      "motifs_per_group": GROUP_CAP, "motifs": len(motifs), "workers": workers,
                      "formula_host_groups": motifs.select("formula", "host").n_unique(),
                      "owner_selection": "evenly spaced distinct metric keys in lexicographic admitted fit order",
                      "sampled_metric_keys_sha256": digest, "copy_closure": closure, **harvest}
            bank = receipt.receipt(sources, config)
            bank["config"]["scope"] = measured.report()
            bank["outputs"] = {path.name: receipt.file_digest(path)}
            receipt.write(dest / "bank.json", bank)
    return config


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--slates", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(build(args.data.resolve(), args.slates.resolve(), args.out.resolve()), flush=True)


if __name__ == "__main__":
    main()
