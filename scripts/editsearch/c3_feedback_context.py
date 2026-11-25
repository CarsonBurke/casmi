"""Stage signed measured Iso-RAG evidence in the lossless writer's peak order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback import project_peaks, scaffold_slot
from casmi.aligned.pack import PEAKS_LOSSLESS, Acquired
from casmi.aligned.wdata import hypothesis_rows
from casmi.aligned.writer import ABSENT, LOSSLESS_PEAKS, WriterConfig
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts
from casmi.omni.startup import file_identity
from casmi.spectra import MAX_CE_VALUES, SpectrumStore
from scripts.editsearch.c3_evolve_inputs import load_seed_pools
from scripts.editsearch.c3_inputs import ROOT
from scripts.iso_rag.c1_census import checked, output, read

CONTEXT_WIDTH = 4
TOKEN_CAP = 128
FIELDS = ("c_tok", "c_formula", "c_feat", "p_analog")


def _measured_shard(root, name, digest, queries, library_meta, pools, query_digest, library_digest, query_store):
    stage = root / "clean-z-stage" / name
    side = root / "clean-z-sidecars" / name
    spec = read(checked(stage / "input.json", digest))
    packed = read(side / "manifest.json")
    if (spec["parents"]["c3_acquisitions"] != query_digest
            or spec["stores"]["reference_store"]["files"]["meta.parquet"] != library_digest
            or spec["stores"]["query_store"]["files"] != query_store
            or packed["inputs"]["origin"] != digest):
        raise ValueError(f"Sidecar has a different acquisition or reference binding: {name}")

    def table(role):
        stamp = spec["tables"][role]
        if packed["inputs"][Path(stamp["path"]).name] != stamp["digest"]:
            raise ValueError(f"Sidecar has a different {role} binding: {name}")
        return pl.read_parquet(checked(stage / stamp["path"], stamp["digest"]))

    bags = table("bags").with_columns(pl.col("qid").cast(pl.Int64))
    joined = bags.join(queries.select("qid", sealed="spectra"), on="qid", validate="1:1")
    if (len(bags) != len(joined) or not (joined["spectra"] == joined["sealed"]).all()
            or not (bags["qid"] == bags["bag_id"].cast(pl.Int64)).all()):
        raise ValueError(f"Sidecar addresses different measured acquisitions: {name}")

    donors = table("donors")
    rows = donors["lib_row"].to_numpy()
    if (np.isin(rows, pools.guard_rows).any() or donors["key"].is_in(pools.guard_keys["mkey"].implode()).any()
            or donors["exact_eligible"].any() or len(rows) and (rows.min() < 0 or rows.max() >= len(library_meta))):
        raise ValueError(f"Sidecar references cross the feedback embargo: {name}")
    donors = (donors.with_columns(pl.Series("mol_id", library_meta[rows], dtype=pl.Int64))
              .join(table("reference_structures"), on="mol_id", validate="m:1", how="left")
              .join(bags.select("bag_id", "spectra"), on="bag_id", validate="m:1", how="left"))
    if (donors["smiles"].null_count() or not (donors["key"] == donors["metric_key"]).all()
            or not (donors["formula"] == donors["formula_right"]).all()
            or not donors.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item()):
        raise ValueError(f"Sidecar donor identities or originating scans differ: {name}")

    def array(field):
        return np.load(output(side, packed, f"{field}.npy"), mmap_mode="r", allow_pickle=False)

    native = stage / "native/spectra"
    keys, scan_keys, scan_sizes, ids = (array(name) for name in ("peak_keys", "scan_keys", "scan_sizes", "bag_ids"))
    if not np.array_equal(ids, bags["bag_id"].sort().to_numpy()):
        raise ValueError(f"Sidecar records another bag order: {name}")

    expected_scans = {(qid, scan) for qid, rows in bags.select("qid", "spectra").iter_rows() for scan in rows}
    native_scans = dict(zip(map(tuple, scan_keys), scan_sizes, strict=True))
    if set(native_scans) != expected_scans or any(
        not 0 <= local < native_scans.get((qid, scan), 0) for qid, scan, local in keys
    ):
        raise ValueError(f"Sidecar sparse peak addresses are outside the registered scans: {name}")

    def native_array(field):
        array_name = f"{field}.npy"
        expected = spec["stores"]["packed"]["files"][array_name]
        if packed["inputs"][f"spectra/{array_name}"] != expected:
            raise ValueError(f"Sidecar uses another native peak layout: {name}")
        return np.load(checked(native / array_name, expected), mmap_mode="r", allow_pickle=False)

    masses, offsets = native_array("mz"), native_array("off")
    starts, ends = offsets[keys[:, 1]], offsets[keys[:, 1] + 1]
    if np.any(starts + keys[:, 2] >= ends) or np.any(ends > len(masses)):
        raise ValueError(f"Sidecar peak is missing from the registered native spectrum: {name}")
    peaks = np.where(array("peak_valid")[..., None], array("peak"), np.float16(0))
    return donors, keys, masses[starts + keys[:, 2]], peaks, ids, array("donor"), side / "manifest.json"



def stage(inputs: Path, rag: Path, data: Path, out: Path) -> None:
    pools = load_seed_pools(inputs)
    queries = pools.queries.filter(panel="clean_z").sort("qid")
    vocab_path = data / "tmp/writer_lossless_20261123/wpack2_p128/vocab.json"
    vocab = Vocab(tuple(read(vocab_path)["tokens"]))
    config = WriterConfig(lossless=True, energies=MAX_CE_VALUES, peaks=LOSSLESS_PEAKS, sources=2)
    manifest = rag / "clean-z-stage/clean-z.json"
    shards = read(manifest)["outputs"]["shards"]
    first = min(shards)
    spec = read(checked(rag / "clean-z-stage" / first / "input.json", shards[first]))
    query_store = spec["stores"]["query_store"]["files"]
    raw_path = data / "corpus/spectra_store"
    raw_generation = {name: file_identity(checked(raw_path / name, digest))
                      for name, digest in query_store.items()}
    formulas = formula_counts(queries["formula"].to_list())
    raw = SpectrumStore(raw_path)
    library = data / "library/spectra_store/meta.parquet"
    lib_meta = pl.read_parquet(library, columns=["mol_id"])["mol_id"].to_numpy()
    query_digest = receipt.file_digest(inputs / "queries.parquet")
    library_digest = receipt.file_digest(library)
    physical = [np.asarray(rows[:config.spectra], dtype=np.int64) for rows in queries["spectra"]]
    physical = [scans[raw.adduct_id[scans] >= 0] for scans in physical]
    unique = np.unique(np.concatenate(physical))
    acquired = Acquired.of(raw, unique, vocab, peaks=PEAKS_LOSSLESS)
    use = [np.searchsorted(unique, scans) for scans in physical]
    evidence = hypothesis_rows(acquired, config, use, formulas)
    indices = {qid: i for i, qid in enumerate(queries["qid"])}
    n = len(queries)
    c_tok = np.full((n, CONTEXT_WIDTH, TOKEN_CAP), vocab.pad, np.uint8)
    c_formula = np.zeros((n, CONTEXT_WIDTH, formulas.shape[-1]), np.int16)
    c_feat = np.zeros((n, CONTEXT_WIDTH, 4), np.float32)
    p_analog = np.zeros((n, config.peaks, CONTEXT_WIDTH, 4), np.float32)
    lib_rows = np.full((n, CONTEXT_WIDTH), -1, dtype=np.int64)
    slot_scan = np.full((n, config.spectra), -1, dtype=np.int64)
    for i, scans in enumerate(physical):
        slot_scan[i, :len(scans)] = scans
    scan_for_peak = np.take_along_axis(
        slot_scan, np.minimum(evidence["p_slot"], config.spectra - 1), axis=1,
    )
    scan_for_peak[evidence["p_slot"] == ABSENT] = -1

    sidecars = []
    for name, digest in sorted(shards.items()):
        refs, keys, mz, peaks, ids, similarity, side = _measured_shard(
            rag, name, digest, queries, lib_meta, pools, query_digest, library_digest, query_store,
        )
        sidecars.append(side)
        for (qid,), part in refs.sort("rank", "lib_row").group_by("bag_id"):
            i = indices[qid]
            start, end = np.searchsorted(keys[:, 0], [qid, qid + 1])
            sl = slice(start, end)
            projected = project_peaks(scan_for_peak[i], evidence["p_mz"][i], keys[sl, 1], mz[sl], peaks[sl])
            bag = int(np.searchsorted(ids, qid))
            rank_slot = 0
            total = max(float(evidence["p_w"][i].sum()), 1e-6)
            for rank, (donor, smiles, formula) in enumerate(
                part.select("lib_row", "smiles", "formula").iter_rows()
            ):
                tokens = vocab.encode(smiles)
                values = projected[:, rank]
                matched = values[:, (0, 2)] > 0
                if tokens is None or len(tokens) > TOKEN_CAP or not matched.any():
                    continue
                c_tok[i, rank_slot, :len(tokens)] = tokens
                c_formula[i, rank_slot] = formula_counts([formula])[0]
                # Iso-RAG archives modified cosine, not modified entropy.
                match_count = np.expm1(float(similarity[bag, rank, 2]) * 5)
                c_feat[i, rank_slot, 0] = similarity[bag, rank, 1] * match_count / (2 + match_count)
                c_feat[i, rank_slot, 2:4] = evidence["p_w"][i] @ matched / total
                p_analog[i, :, rank_slot] = values
                lib_rows[i, rank_slot] = donor
                rank_slot += 1
                if rank_slot == CONTEXT_WIDTH - 1:
                    break
    shifted = p_analog[..., 2] > 0
    direct = p_analog[..., 0] > 0
    stats = queries.select("pool").with_columns(
        measured=pl.Series((lib_rows >= 0).any(axis=1)),
        shift_only=pl.Series((shifted & ~direct).any(axis=(1, 2))),
    ).group_by("pool").agg(pl.len(), pl.col("measured", "shift_only").sum()).sort("pool").to_dicts()
    if any(file_identity(raw_path / name) != ident for name, ident in raw_generation.items()):
        raise ValueError("Query spectra changed while staging writer context")
    out.mkdir(parents=True, exist_ok=True)
    result = out / "context.npz"
    tmp = out / "context.partial.npz"
    np.savez(tmp, qids=queries["qid"].to_numpy(), formula=formulas, lib_rows=lib_rows, spectra=slot_scan,
             c_tok=c_tok, c_formula=c_formula, c_feat=c_feat, p_analog=p_analog, **evidence)
    tmp.replace(result)
    source = {"c3": inputs / "manifest.json", "queries": inputs / "queries.parquet",
              "rag": manifest, "sidecars": sidecars, "vocab": vocab_path, "library_meta": library}
    receipt.write(out / "context.json", receipt.receipt(source, {
        "config": vars(config), "context_width": CONTEXT_WIDTH, "token_capacity": TOKEN_CAP,
        "vocab": vocab.tokens, "query_store": query_store,
        "output": receipt.file_digest(result), "coverage": stats,
    }))
    print(json.dumps(stats), flush=True)


def install_guarded_context(base: Path, parents: Path, release: Path, out: Path) -> None:
    """Pack the V3-closed first three measured slots and leave the rewrite slot empty."""
    from casmi.aligned.feedback_contract import read_json, require_digest, verify_writer_release
    from scripts.editsearch.c3_evolve import _sealed_directory
    from scripts.editsearch.c3_mixed_held import open_context

    fit = verify_writer_release(release)
    guard = read_json(fit["fit_guard"])["inputs"].get("v3_copy_closure")
    parent = read_json(parents / "meta.json")
    original = read_json(base / "context.json")
    if (not guard or parent["config"]["copy_closure"] != guard
            or original["inputs"]["c3"] != receipt.file_digest(fit["c3"])):
        raise ValueError("The measured context and writer release require the same full copy closure")
    queries = require_digest(fit["c3"].with_name("queries.parquet"), original["inputs"]["queries"])
    vocab = Vocab(tuple(original["config"]["vocab"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest, usage.Scope() as scope:
        held = pl.read_parquet(queries, columns=["qid", "panel", "pool"]).filter(panel="clean_z").sort("qid")
        arrays = open_context(parents, base, "measured")
        if not np.array_equal(held["qid"].to_numpy(), arrays["qids"]) or arrays["c_tok"].shape[1] != CONTEXT_WIDTH:
            raise ValueError("The guarded donor context addresses another clean-z roster or slot width")
        arrays["c_tok"][:, -1] = vocab.pad
        arrays["c_formula"][:, -1] = 0
        arrays["c_feat"][:, -1] = 0
        arrays["p_analog"][:, :, -1] = 0
        arrays["lib_rows"][:, -1] = -1
        bound = held.select("pool").with_columns(
            measured=pl.Series((arrays["lib_rows"] >= 0).any(axis=1)),
            slots=pl.Series((arrays["lib_rows"] >= 0).sum(axis=1)),
        ).group_by("pool").agg(pl.len(), pl.col("measured", "slots").sum()).sort("pool").to_dicts()
        payload = dest / "context.npz"
        np.savez(payload, **arrays)
        inputs = {"base": base / "context.json", "parents": parents / "meta.json", "c3": fit["c3"],
                  "queries": queries, "writer_release": release}
        config = original["config"] | {"output": receipt.file_digest(payload), "coverage": bound,
                                       "v3_copy_closure": guard, "scope": scope.report()}
        receipt.write(dest / "context.json", receipt.receipt(inputs, config))
    print(json.dumps(bound), flush=True)


def context_for_lane(
    root: Path, parent_root: Path, vocab: Vocab, lane: str, *,
    fit_admission: Path | None = None, development: bool = False,
) -> dict[str, np.ndarray]:
    """Open fixed measured evidence with an empty, writer-selected or verifier-selected final slot."""
    if lane not in ("empty", "writer", "verifier"):
        raise ValueError(f"Unknown feedback lane {lane!r}")
    manifest = read(root / "context.json")
    if tuple(manifest["config"]["vocab"]) != vocab.tokens:
        raise ValueError("Writer vocabulary differs from prepared context")
    packed = checked(root / "context.npz", manifest["config"]["output"])
    with np.load(packed, allow_pickle=False) as stored:
        arrays = dict(stored)
    if lane == "empty":
        return arrays

    selected = read(parent_root / "parents.json")
    if not development and (
        fit_admission is None or selected["inputs"].get("writer_fit") != receipt.file_digest(fit_admission)
    ):
        raise ValueError("Strict feedback requires parents bound to the admitted writer fit")
    if any(selected["inputs"][role] != manifest["inputs"][role] for role in ("c3", "queries")):
        raise ValueError("Feedback parents and measured context use different queries")
    path = parent_root / "parents.parquet"
    choices = pl.read_parquet(checked(path, selected["config"]["outputs"][path.name])).filter(panel="clean_z")
    made = {s: vocab.encode(s) for s in choices["smiles"].unique()}
    spellable = [s for s, ids in made.items() if ids is not None and len(ids) <= arrays["c_tok"].shape[-1]]
    shared = (choices.filter(pl.col("smiles").is_in(spellable)).group_by("qid").agg(
        pl.col("lane").n_unique().alias("covered")
    ).filter(covered=2).select("qid"))
    chosen = choices.filter(lane=lane).join(shared, on="qid", how="semi")
    lookup = {qid: (smiles, formula) for qid, smiles, formula in chosen.select("qid", "smiles", "formula").iter_rows()}
    scaffolds, formulas = zip(*(lookup.get(qid, (None, "")) for qid in arrays["qids"]), strict=True)
    check = np.asarray([s is not None for s in scaffolds])
    if not np.array_equal(formula_counts(list(formulas))[check], arrays["formula"][check]):
        raise ValueError("Feedback formula conflicts with packed writer evidence")
    scaffold_slot({field: arrays[field] for field in FIELDS}, scaffolds, formulas, vocab)
    return arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--iso-rag", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--closed-parents", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--release", type=Path)
    a = parser.parse_args()
    closed = (a.closed_parents, a.base, a.release)
    if any(path is not None for path in closed):
        if not all(path is not None for path in closed):
            parser.error("guarded context requires --closed-parents, --base and --release")
        install_guarded_context(a.base, a.closed_parents, a.release, a.out)
        return
    with usage.Scope() as scope:
        stage(a.inputs or a.data / "tmp/c3_search_20261124/inputs",
              a.iso_rag or a.data / "tmp/iso_rag_20261124", a.data, a.out)
    print(json.dumps(scope.report()), flush=True)


if __name__ == "__main__":
    main()
