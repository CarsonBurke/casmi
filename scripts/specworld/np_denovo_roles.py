"""Certify formula-only training rosters against the current Writer V5 and V4 embargoes."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_INDEX
from casmi.denovo.tokens import HEAVY, canonical_smiles

FORMAT = "casmi-np-denovo-formula-only-roles-v1"
POOL = Path("tmp/simdata_20261124/pool-v2")
POOL_SHA = "d098ac36fca099153d618d63fb7a87a614c7f83cc3d7180bd7aa5fc0a481e99c"
GUARD = Path("tmp/simdata_20261124/guard-v2")
WRITER_ROLES = Path("data/tmp/writer_v5_v4_20261128/roles-fit")
V4 = Path("tmp/omni_np_v4_20261125/corpus")
CORRECTED = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
SCAFFOLDS = Path("tmp/e2s_20261109/scaffolds_487733202f37cf89.parquet")
RAW_META = Path("corpus/spectra_store/meta.parquet")
PRIOR_FILES = ("prior_key", "prior_np", "prior_off", "prior_tok", "prior_formula")
MEASURED_FILES = ("m_formula", "m_sp", "sp_off", "sp_tok")
ARRAYS = (
    "measured_fit", "measured_selection", "np_prior", "np_extra_tokens",
    "np_extra_offsets", "np_extra_formula",
)
HEAVY_COLUMNS = [ELEMENT_INDEX[element] for element in HEAVY]


def _bind(path, inputs, expected=None):
    from casmi.specworld.data import check_unsealed

    path = check_unsealed(path)
    observed = receipt.file_digest(path)
    witness = observed["sha256"] if isinstance(expected, str) else observed
    if expected is not None and witness != expected:
        raise ValueError(f"{path} does not match its signed source")
    inputs[str(path)] = observed
    return path


def _manifest(path, inputs, expected):
    return json.loads(_bind(path, inputs, expected).read_text())


def _keys(path):
    keys = pl.read_parquet(path, columns=["metric_key"])["metric_key"]
    if keys.null_count() or not keys.str.contains(r"^[A-Z]{14}$").all():
        raise ValueError(f"{path} contains an unresolved metric key")
    return keys


def _copy_owner_keys(v4, raw, corrected):
    blocked_owner = np.load(v4 / "blocked-owners.npy", allow_pickle=False)
    blocked_scan = np.load(v4 / "blocked-copy-scans.npy", allow_pickle=False)
    if not len(blocked_scan) or blocked_scan.min() < 0 or blocked_scan.max() >= len(raw):
        raise ValueError("V4 copy closure does not address the measured spectrum store")
    owners = np.union1d(blocked_owner, raw[blocked_scan])
    if not len(owners) or owners.min() < 0 or owners.max() >= len(corrected):
        raise ValueError("V4 owner closure does not address the corrected key table")
    return corrected[owners]["metric_key"].unique()


def _outer_drawings(data, guard, corrected, inputs):
    from scripts.simdata.prepare import DEV, H1, NOVEL, NP500

    panels = []
    for name, column in ((DEV, "smiles"), (H1, "drawing"), (NP500, "smiles")):
        path = _bind(data / name, inputs, guard["inputs"][str(name)])
        panels.append(pl.read_parquet(path, columns=[column])[column])
    novel = pl.read_parquet(_bind(data / NOVEL, inputs, guard["inputs"][str(NOVEL)]))
    withheld = novel.filter(pl.col("kind").is_in(["structure", "twin"]))
    measured = corrected.join(withheld.select("mol_id", "key"), on=["mol_id", "key"], validate="1:m")
    if measured.height != withheld.height:
        raise ValueError("novel-z truth and twin keys do not address the corrected drawings")
    panels.append(measured["smiles"])
    outer = pl.concat([s.rename("smiles") for s in panels]).unique()
    if outer.null_count() or (outer.str.len_bytes() == 0).any():
        raise ValueError("one of the signed panels contains an unidentified family drawing")
    return outer


def _family_filter(pool, outer, workers):
    from casmi.cache import CACHE, cached_values
    from scripts.bench.refit_rank_data import structure_chunk

    fields = cached_values(
        CACHE / "murcko_stereo_free_v1", pl.concat([pool["smiles"], outer]).unique().to_list(),
        structure_chunk, {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, workers,
    )
    held = fields.join(outer.to_frame(), on="smiles", how="semi")["parsed_scaffold"]
    if held.null_count():
        raise ValueError("an outer family could not be certified")
    held = held.filter(held != "").unique()
    checked = pool.join(fields.select("smiles", "parsed_scaffold"), on="smiles", how="left", validate="1:1")
    keep = pl.col("parsed_scaffold").is_not_null() & ~pl.col("parsed_scaffold").is_in(held.implode())
    return checked.filter(keep).drop("parsed_scaffold"), held


def _selection_key(key):
    digest = hashlib.blake2s(key.encode("ascii"), digest_size=4, person=b"specgat1").digest()
    return int.from_bytes(digest, "little") % 4 == 0


def _measured_rows(pack, corrected, scaffold, held_families, blocked, writer_forbidden):
    owners = pack.molecules.with_row_index("row")
    scaffold = scaffold.join(corrected.select("mol_id", "metric_key"), on="mol_id", validate="1:1")
    bound = owners.join(scaffold.select("mol_id", "metric_key", "scaffold"), on="mol_id",
                        how="left", validate="1:1", maintain_order="left")
    same = pl.col("key").eq(pl.col("metric_key")).fill_null(False)
    family = pl.col("scaffold").is_not_null() & ~pl.col("scaffold").is_in(held_families.implode())
    fit = bound.filter(pl.col("train") & same & family &
                       ~pl.col("key").is_in(blocked.implode()) & ~pl.col("key").is_in(writer_forbidden.implode()))
    s1 = pack.queries.filter(set="s1")["mol"].unique().to_numpy()
    held = bound[s1].filter(same & family & pl.col("canonical") & ~pl.col("key").is_in(blocked.implode()))
    held = held.filter(pl.Series([_selection_key(key) for key in held["key"]]))
    if fit.is_empty() or held.is_empty() or fit["key"].n_unique() != fit.height or held["key"].n_unique() != held.height:
        raise ValueError("missing or duplicate Writer V5 owners in formula-only roles")
    if held["key"].is_in(fit["key"].implode()).any() or not held["key"].is_in(writer_forbidden.implode()).all():
        raise ValueError("the graph-only fit does not withhold the fixed development keys")
    return (fit["row"].sort().to_numpy().astype(np.int32), held["row"].sort().to_numpy().astype(np.int32))


def _tokenize(smiles, vocab, maximum):
    # Directional bond and atomic stereo labels disappear under the metric. A raw stereo-free
    # traversal may already be usable. Stereo-marked bracket atoms can require RDKit respelling.
    if any(mark in smiles for mark in ("@", "/", "\\")):
        smiles = canonical_smiles(smiles)
    if not smiles:
        return None
    try:
        ids = vocab.encode(smiles)
    except AssertionError:
        return None
    return ids.astype(np.uint8) if ids is not None and len(ids) <= maximum else None


def _native_candidates(pack, drawn_keys):
    # The native prefix is the original de novo corpus in signed physical order. The tail
    # contains evaluation structures and cannot furnish targets for this experiment.
    end = pack.build["prior"]["corpus_rows"]
    rows = np.flatnonzero(pack.prior_np[:end])
    key = np.load(pack.path / "prior_key.npy", mmap_mode="r", allow_pickle=False)
    order = np.argsort(key[rows])
    rows = rows[order]
    keys = key[rows]
    if not len(keys) or np.any(keys[:-1] == keys[1:]):
        raise ValueError("the native NP prior does not have one row per drawn key")
    at = np.searchsorted(keys, drawn_keys).clip(max=len(keys) - 1)
    return np.where(keys[at] == drawn_keys, rows[at], -1)


def _token_roster(pack, pool, drawn_keys, counts, workers):
    from casmi.aligned.pack import MAX_LEN

    matches = _native_candidates(pack, drawn_keys)
    tokenize = partial(_tokenize, vocab=pack.vocab, maximum=MAX_LEN)
    tab = pack.vocab.atoms()
    native, extra, extra_formula = [], [], []
    mapping = np.full(len(pool), -1, np.int32)
    for start in range(0, len(pool), 8192):
        end = min(start + 8192, len(pool))
        smiles = pool["smiles"][start:end].to_list()
        with_spelling = list(map(tokenize, smiles)) if workers is None else workers.map(tokenize, smiles, chunksize=64)
        for i, ids in enumerate(with_spelling, start):
            formula = counts[i]
            if ids is None or not np.array_equal(tab[ids].sum(0), formula[HEAVY_COLUMNS]):
                continue
            row = matches[i]
            if row >= 0 and np.array_equal(formula, pack.prior_formula[row]) and np.array_equal(
                ids, pack.prior_tok[pack.prior_off[row]:pack.prior_off[row + 1]],
            ):
                mapping[i] = len(native)
                native.append(row)
            else:
                mapping[i] = -2 - len(extra)
                extra.append(ids)
                extra_formula.append(formula)

    offsets = np.r_[0, np.cumsum([len(ids) for ids in extra], dtype=np.int64)]
    arrays = {
        "np_prior": np.asarray(native, np.int32),
        "np_extra_tokens": np.concatenate(extra) if extra else np.empty(0, np.uint8),
        "np_extra_offsets": offsets,
        "np_extra_formula": np.asarray(extra_formula, np.int16).reshape(-1, counts.shape[-1]),
    }
    ledger = pool.select("isomer_row", "metric_key").with_columns(mapping=pl.Series(mapping))
    return arrays, ledger


@dataclass(frozen=True)
class FormulaOnlyRoles:
    measured_fit: np.ndarray
    measured_selection: np.ndarray
    np_prior: np.ndarray
    np_extra_tokens: np.ndarray
    np_extra_offsets: np.ndarray
    np_extra_formula: np.ndarray
    receipt: dict


def open_roles(root: Path, writer_roles: Path = WRITER_ROLES) -> FormulaOnlyRoles:
    """Reopen the verified row pointers without reading or deriving any molecules."""
    from casmi.specworld.data import check_unsealed

    root = check_unsealed(root)
    writer_roles = check_unsealed(writer_roles)
    signed = json.loads((root / "roles.json").read_text())
    if signed["format"] != FORMAT or signed["writer_roles"] != receipt.file_digest(writer_roles / "roles.json"):
        raise ValueError("formula-only roles address a different clean Writer V5 pack")
    for name, proof in signed["writer_arrays"].items():
        if receipt.file_identity(writer_roles / "pack" / name) != proof:
            raise ValueError(f"formula-only roles address a different immutable Writer array: {name}")
    inputs = {}
    return FormulaOnlyRoles(**{
        name: np.load(_bind(root / f"{name}.npy", inputs, signed["outputs"][f"{name}.npy"]),
                      mmap_mode="r", allow_pickle=False)
        for name in ARRAYS
    }, receipt=signed)


def build(data: Path, writer_roles: Path, out: Path, threads: int, scope) -> dict:
    from casmi.aligned.pack import WriterPack, key_ids
    from casmi.e2s.isomers import COCONUT, LOTUS
    from casmi.inverse.annotate import formula_counts
    from scripts.aligned.writer_v5_v4_roles import open_roles as open_writer_roles

    inputs = {}
    writer = open_writer_roles(writer_roles)
    output = writer_roles / "pack"
    writer_guard = _manifest(output / "fit_guard.json", inputs, writer["outputs"]["pack/fit_guard.json"])
    v4 = _manifest(data / V4 / "manifest.json", inputs, writer_guard["inputs"]["v4_corpus"])
    pool_meta = _manifest(data / POOL / "manifest.json", inputs, POOL_SHA)
    guard = _manifest(data / GUARD / "manifest.json", inputs, pool_meta["inputs"]["guard"])
    pack = WriterPack(output)
    corrected = pl.read_parquet(_bind(data / CORRECTED, inputs, guard["inputs"][str(CORRECTED)]))
    if not np.array_equal(corrected["mol_id"].to_numpy(), np.arange(len(corrected))):
        raise ValueError("corrected key table has changed physical owner ordinals")
    raw = pl.read_parquet(_bind(data / RAW_META, inputs, guard["inputs"][str(RAW_META)]), columns=["mol_id"])
    for name in ("blocked-keys.parquet", "blocked-owners.npy", "blocked-copy-scans.npy"):
        _bind(data / V4 / name, inputs, v4["outputs"][name])
    copied = _copy_owner_keys(data / V4, raw["mol_id"].to_numpy(), corrected)
    blocked = pl.concat([_keys(data / V4 / "blocked-keys.parquet"), copied]).unique()
    forbidden = np.load(_bind(writer_roles / "forbidden_keys.npy", inputs, writer["outputs"]["forbidden_keys.npy"]),
                        allow_pickle=False)
    writer_forbidden = pl.Series("metric_key", np.char.decode(forbidden, "ascii"))
    measured = _keys(_bind(data / GUARD / "measured-keys.parquet", inputs, guard["outputs"]["measured-keys.parquet"]))
    synthetic = _keys(_bind(data / GUARD / "synthetic-excluded-keys.parquet", inputs,
                            guard["outputs"]["synthetic-excluded-keys.parquet"]))
    veto = pl.concat([blocked, writer_forbidden, measured, synthetic]).unique()
    pool = pl.read_parquet(_bind(data / POOL / "np-catalogue.parquet", inputs, pool_meta["outputs"]["np-catalogue.parquet"]))
    if (len(pool) != pool_meta["pool"] or pool["metric_key"].n_unique() != len(pool)
            or pool["isomer_row"].n_unique() != len(pool)
            or any(pool.null_count().row(0)) or not pool["metric_key"].str.contains(r"^[A-Z]{14}$").all()):
        raise ValueError("NP pool lost a signed representative key or physical row")
    clean_keys = pool.filter(~pl.col("metric_key").is_in(veto.implode()))
    safe, held_families = _family_filter(clean_keys, _outer_drawings(data, guard, corrected, inputs), threads)
    safe = safe.sort("isomer_row")
    scaffold = pl.read_parquet(_bind(data / SCAFFOLDS, inputs, v4["inputs"][str(SCAFFOLDS)]),
                               columns=["mol_id", "scaffold"])
    fit, held = _measured_rows(pack, corrected, scaffold, held_families, blocked, writer_forbidden)

    store = data / "e2s/isomers"
    catalogue = _manifest(store / "meta.json", inputs, None)
    if catalogue["build"] != pool_meta["catalogue"]:
        raise ValueError("the signed pool indexes another catalogue build")
    catalogue_arrays = {
        name: np.load(store / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("ik14", "ident", "flags")
    }
    rows = safe["isomer_row"].to_numpy().astype(np.int64)
    if not len(rows) or rows.min() < 0 or rows.max() >= catalogue["rows"] or (
        not np.array_equal(catalogue_arrays["ident"][rows], rows)
        or not np.array_equal(catalogue_arrays["flags"][rows], safe["flags"].to_numpy())
        or not ((catalogue_arrays["flags"][rows] & (COCONUT | LOTUS)) != 0).all()
    ):
        raise ValueError("an NP pool row no longer names its signed catalogue representative")
    drawn_keys = key_ids(pl.Series(np.char.decode(catalogue_arrays["ik14"][rows], "ascii")))
    counts = formula_counts(safe["formula"].to_list())
    context = mp.get_context("forkserver").Pool(threads) if threads > 1 else nullcontext()
    with context as workers:
        np_arrays, ledger = _token_roster(pack, safe, drawn_keys, counts, workers)
    if not len(np_arrays["np_prior"]) + len(np_arrays["np_extra_formula"]):
        raise ValueError("no family-clean measured-free NP drawings fit the native Writer vocabulary")
    ledger.write_parquet(out / "np-source.parquet")
    for name, arr in (np_arrays | {"measured_fit": fit, "measured_selection": held}).items():
        np.save(out / f"{name}.npy", arr, allow_pickle=False)
    signed = {
        "format": FORMAT,
        "inputs": inputs,
        "writer_roles": receipt.file_digest(writer_roles / "roles.json"),
        "writer_arrays": {f"{name}.npy": receipt.file_identity(output / f"{name}.npy")
                          for name in (*PRIOR_FILES, *MEASURED_FILES)},
        "catalogue_arrays": {name: receipt.file_identity(store / f"{name}.npy") for name in catalogue_arrays},
        "counts": {
            "published": len(pool), "exact_keys_excluded": len(pool) - len(clean_keys),
            "families": len(held_families), "family_or_unresolved_excluded": len(clean_keys) - len(safe),
            "v4_copy_blocked_owner_keys": len(copied),
            "native": len(np_arrays["np_prior"]), "extra": len(np_arrays["np_extra_formula"]),
            "unspellable": int((ledger["mapping"] == -1).sum()),
            "measured_fit": len(fit), "measured_selection": len(held),
        },
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.iterdir())},
        "scope": scope.report(),
        "source": receipt.source_digests(),
    }
    receipt.write(out / "roles.json", signed)
    return signed


def main():
    from casmi.compile_cache import grant
    from casmi.specworld.data import check_unsealed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--writer-roles", type=Path, default=WRITER_ROLES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("MLQ_JOB_ID"):
        parser.error("run the formula-only roster builder through cpujob")
    data, writer, out = (check_unsealed(p) for p in (args.data, args.writer_roles, args.out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope, TemporaryDirectory(dir=out.parent, prefix=".roles-") as temporary:
        stage = Path(temporary)
        result = build(data, writer, stage, grant(), scope)
        stage.rename(out)
    print(json.dumps(result["counts"] | {"scope": result["scope"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
