"""Prepare and launch a random-initialised, jointly held-out forward-v2 fit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import signal
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import locked
from casmi.config import apply_overrides
from casmi.data import held_panels, mirrors
from casmi.holdout import key_digest, split_binding
from casmi.molstore import COLUMNS, GROUPS
from casmi.spectra import AdductVocab, SpectrumStore
from casmi.training import eligible_spectra

OUTER_LEASE_SECONDS = 900
SESSION_MINUTES = 11.5
CHECKPOINT_MINUTES = 4.0
YIELD_EXIT = 75
RECIPE_SHA256 = "50fa81d0427638aa7b9f417d60f3671620f0976e624375176c5326b28726f4da"
ZENODO_SHA256 = "36e61d184bb2d7cc8ae1785b61437c55f6b028a1ea03f5647a85c869f854441a"
STORAGE_FILES = ("adducts.txt", "meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy", "ce.npy")
ROW_ARRAYS = ("train_rows.npy", "selection_rows.npy")
GUARD_RECEIPTS = (
    "series-guard/v2/manifest.json",
    "enveda-series/processed-guard-v2/manifest.json",
    "np-series/processed-guard-v2/manifest.json",
    "series-guard/weights-v3/report.json",
)
WHOLE_SOURCE_RECEIPT = "series-guard/wfsr-tuebingen-v2/manifest.json"
ZENODO_RECEIPT = "tmp/macro_20261120/panels/enveda_ext_freeze.json"
FIT_FORMAT = 2


def signed(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"frozen forward input changed: {path}")
    return path


def require_reference_prefix(corpus: pl.DataFrame, serving: pl.DataFrame) -> None:
    """Bind physical rows by both stable identities, irrespective of numeric ID order."""
    keys = ("spec_id", "mol_id")
    if not corpus.select(keys).equals(serving.head(len(corpus)).select(keys)):
        raise ValueError("the corpus physical rows do not match the serving spectrum prefix")


def selection_copy_mask(data: Path, corpus: pl.DataFrame, selection: np.ndarray) -> tuple[np.ndarray, dict]:
    """Close selection scans over registered n>=1 copies, mapped back to physical corpus rows."""
    serving = data / "library/spectra_store"
    meta = pl.read_parquet(serving / "meta.parquet", columns=["spec_id", "mol_id"])
    require_reference_prefix(corpus, meta)

    root = data / "library/mirrors"
    mz = serving / "mz.npy"
    stat = mz.stat()
    name = (f"v{mirrors.VERSION}_build{mirrors.TOL_BUILD:g}_tol{mirrors.TOL:g}_icos{mirrors.ICOS:g}"
            f"_n{mirrors.N_MIN}_prec{mirrors.PREC:g}")
    generation = root / name / f"{mz.name}.{stat.st_size}.{stat.st_mtime_ns}"
    if Path((generation / "source.txt").read_text()) != mz.resolve():
        raise ValueError("registered acquisition copies bind a different serving spectrum store")
    fields = ("a", "b", "dmz", "icos", "n", "dprec", "same_mode")
    paths = {k: generation / f"{k}.npy" for k in fields}
    pairs = {k: np.load(p, mmap_mode="r", allow_pickle=False) for k, p in paths.items()}
    copies = mirrors.is_copy(pairs, n_min=1)
    groups = mirrors.groups(len(meta), pairs["a"][copies], pairs["b"][copies])
    selected_groups = np.unique(groups[selection])
    blocked = np.isin(groups[:len(corpus)], selected_groups)
    return blocked, {"n_min": 1, "generation": str(generation), "selection_components": len(selected_groups),
                     "serving_meta": receipt.file_digest(serving / "meta.parquet"),
                     "arrays": {k: receipt.file_digest(p) for k, p in paths.items()}}


def physical_rows(rows: np.ndarray, limit: int, name: str) -> np.ndarray:
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
            or rows[0] < 0 or rows[-1] >= limit or (rows[1:] <= rows[:-1]).any()):
        raise ValueError(f"{name} must contain sorted unique physical rows within the bound store")
    return rows


def training_rows(
    eligible: np.ndarray, owners: np.ndarray, old_mols: np.ndarray, old_scans: np.ndarray, old_validation: np.ndarray,
    held: np.ndarray, zenodo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply the combined acquisition and structure veto, then the independent Zenodo veto."""
    original = eligible & ~np.isin(owners, old_mols)
    original[old_scans] = False
    historical_validation = old_validation[eligible[old_validation]]
    select = historical_validation[~(held | zenodo)[historical_validation]]
    fit = original & ~held & ~zenodo
    if fit[select].any() or np.isin(owners[fit], owners[select]).any():
        raise ValueError("forward selection owners are present in the fit population")
    return fit, select, {
        "old_fit_scans": int(original.sum()), "old_selection_scans": len(historical_validation),
        "joint_guard_fit_excluded": int((original & held).sum()),
        "joint_guard_selection_excluded": int(held[historical_validation].sum()),
        "zenodo_fit_excluded_additional": int((original & ~held & zenodo).sum()),
        "zenodo_selection_excluded_additional": int((~held & zenodo)[historical_validation].sum()),
    }


def recipe(path: Path) -> dict:
    if receipt.file_digest(path)["sha256"] != RECIPE_SHA256:
        raise ValueError("forward refit requires the archived forward-v2 configuration")
    cfg = json.loads(path.read_text())
    for name in ("shape", "run_dir", "molstore", "splits", "workers", "checkpoint_minutes"):
        del cfg[name]
    return cfg


def stamp(path: Path) -> dict:
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino}


def prepare(data: Path, archived: Path, out: Path) -> dict:
    historical = recipe(archived)
    corpus = data / "corpus"
    spectrum_path = corpus / "spectra_store"
    molstore_path = data / "molstore/corpus"
    adducts = AdductVocab((spectrum_path / "adducts.txt").read_text().split("\n"))
    if len(adducts) != historical["model"]["n_adducts"]:
        raise ValueError("the corpus adduct layout differs from the forward-v2 recipe")
    meta = pl.read_parquet(spectrum_path / "meta.parquet",
                           columns=["spec_id", "mol_id", "adduct_id", "n_peaks", "ppm", "high_res"])
    owners = meta["mol_id"].to_numpy()
    status = np.load(molstore_path / "status.npy", mmap_mode="r", allow_pickle=False)
    structures_path = corpus / "structures.parquet"
    structures = pl.read_parquet(structures_path, columns=["mol_id", "key", "formula"])
    if len(status) != len(structures) or not np.array_equal(structures["mol_id"].to_numpy(), np.arange(len(status))):
        raise ValueError("the forward molstore does not address the bound corpus structure rows")

    bench = data / "bench"
    guard_paths = [bench / name for name in GUARD_RECEIPTS]
    guard, *audits, supplement = (json.loads(path.read_text()) for path in guard_paths)
    guard_sig, *audit_sigs, _ = [receipt.file_digest(path) for path in guard_paths]
    audited = {Path(name).parent.name: sig for name, sig in supplement["inputs"]["processed"].items()}
    expected_audits = {path.parent.parent.name: sig for path, sig in zip(guard_paths[1:-1], audit_sigs, strict=True)}
    if (supplement["inputs"]["guard"] != guard_sig or supplement["inputs"]["reference"] != guard["reference"]
            or audited != expected_audits
            or any(a["sparse_guard"] != guard_sig or a["reference"]["meta.parquet"] != guard["reference"]
                   for a in audits)):
        raise ValueError("the processed and supplemental receipts do not bind the same series guard")
    signed(structures_path, guard["corpus"])
    signed(data / "library/spectra_store/meta.parquet", guard["reference"])
    held = held_panels.exclusion(held_panels.CLEAN_SERIES, corpus=corpus, bench=bench)

    outer_receipt = data / ZENODO_RECEIPT
    outer = json.loads(outer_receipt.read_text())
    if outer["frozen_sha256"] != ZENODO_SHA256:
        raise ValueError("the external Enveda confirmation descriptor differs from its registered digest")
    outer_file = signed(data / "splits/panel_enveda_ext_frozen.parquet",
                        {"bytes": outer["frozen_bytes"], "sha256": outer["frozen_sha256"]})
    external = pl.read_parquet(outer_file, columns=["key", "formula"])
    zenodo_mols = structures.select(
        pl.col("key").is_in(external["key"].unique().implode())
        | pl.col("formula").is_in(external["formula"].unique().implode())
    ).to_series().to_numpy()
    splits = data / "splits"
    old_mols = physical_rows(np.load(splits / "train_excluded_mols.npy"), len(status), "old excluded molecules")
    old_scans = physical_rows(np.load(splits / "train_excluded_spectra.npy"), len(meta), "old excluded scans")
    old_validation = physical_rows(np.load(splits / "val_spectra.npy"), len(meta), "old selection")
    eligible = eligible_spectra(SimpleNamespace(meta=meta, mol_id=owners), SimpleNamespace(status=status),
                                SimpleNamespace(**historical))
    fit, selection, counts = training_rows(
        eligible, owners, old_mols, old_scans, old_validation, held.spectra, zenodo_mols[owners],
    )
    blocked, copies = selection_copy_mask(data, meta, selection)
    counts["selection_copy_fit_excluded"] = int((fit & blocked).sum())
    train = np.flatnonzero(fit & ~blocked).astype(np.uint32)
    selection = selection.astype(np.uint32)
    if not len(train) or not len(selection):
        raise ValueError("the guarded forward fit and selection sets must both be populated")
    np.save(out / ROW_ARRAYS[0], train)
    np.save(out / ROW_ARRAYS[1], selection)
    counts |= {"fit_scans": len(train), "fit_owners": len(np.unique(owners[train])),
               "selection_scans": len(selection), "selection_owners": len(np.unique(owners[selection]))}

    store_names = [f"{k}.npy" for k in (*COLUMNS, *(g for g in GROUPS if g))]
    stores = {spectrum_path: STORAGE_FILES, molstore_path: store_names}
    stamps = {str(directory / name): stamp(directory / name) for directory, names in stores.items() for name in names}
    legacy = split_binding(splits, negatives=False, structures=structures_path)
    keys = structures["key"]
    binding = legacy | {
        "held_out": key_digest([*held.keys, *keys.gather(old_mols), *keys.filter(pl.Series(zenodo_mols))]),
        "selection_owners": key_digest(keys.gather(np.unique(owners[selection]))),
    }
    return {
        "format": FIT_FORMAT, "recipe": historical, "archived_recipe": receipt.file_digest(archived) | {"path": str(archived)},
        "data": str(data), "corpus_meta": receipt.file_digest(spectrum_path / "meta.parquet"),
        "store_stamps": stamps, "corpus_structures": guard["corpus"], "split_binding": binding,
        "guard": {name: receipt.file_digest(bench / name) for name in (*GUARD_RECEIPTS, WHOLE_SOURCE_RECEIPT)},
        "zenodo": {"receipt": receipt.file_digest(outer_receipt), "descriptor": receipt.file_digest(outer_file),
                   "keys": external["key"].n_unique(), "formulas": external["formula"].n_unique()},
        "selection_copies": copies, "counts": counts, "outputs": {name: receipt.file_digest(out / name) for name in ROW_ARRAYS},
    }


@dataclass(frozen=True, slots=True)
class PreparedFit:
    data: Path
    manifest: dict
    binding: dict
    train: np.ndarray
    selection: np.ndarray

    @classmethod
    def open(cls, directory: Path) -> PreparedFit:
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text())
        version = manifest["format"]
        if version not in (1, FIT_FORMAT) or manifest["recipe"] != recipe(Path(manifest["archived_recipe"]["path"])):
            raise ValueError("unsupported forward refit input")
        data = Path(manifest["data"])
        if version == FIT_FORMAT and set(manifest["guard"]) != {*GUARD_RECEIPTS, WHOLE_SOURCE_RECEIPT}:
            raise ValueError("forward refit input lacks the complete guard receipt set")
        for name, expected in manifest["guard"].items():
            signed(data / "bench" / name, expected)
        if version == FIT_FORMAT:
            signed(data / ZENODO_RECEIPT, manifest["zenodo"]["receipt"])
            signed(data / "splits/panel_enveda_ext_frozen.parquet", manifest["zenodo"]["descriptor"])
        for name, expected in manifest["store_stamps"].items():
            if stamp(Path(name)) != expected:
                raise ValueError(f"bound forward array changed: {name}")
        signed(data / "corpus/spectra_store/meta.parquet", manifest["corpus_meta"])
        outputs = manifest["outputs"]
        train, selection = (np.load(signed(directory / name, outputs[name]), mmap_mode="r", allow_pickle=False)
                            for name in ROW_ARRAYS)
        binding = manifest["split_binding"] | {"guarded_forward": receipt.file_digest(path),
                                               "trainer_source": trainer_source()}
        return cls(data, manifest, binding, train, selection)

    def require_whole_source(self) -> None:
        if self.manifest["format"] != FIT_FORMAT:
            raise ValueError("forward refit requires the WFSR and Tübingen whole-source guard")

    def require_resume(self, state: dict) -> None:
        if state.get("split_binding") != self.binding or "batches" not in state:
            raise ValueError("cannot resume an unbound checkpoint or one from a different forward refit")

    def require_checkpoint(self, state: dict, directory: Path) -> None:
        binding = state.get("split_binding", {})
        if resident := binding.get("resident_path"):
            expected = self.binding | resident_binding(directory, Path(resident))
            if binding != expected or "batches" not in state:
                raise ValueError("resident checkpoint has a different guarded forward binding")
        else:
            self.require_resume(state)

    def rows(self, spectra: SpectrumStore) -> tuple[np.ndarray, np.ndarray]:
        train = physical_rows(self.train, len(spectra), "guarded training")
        selection = physical_rows(self.selection, len(spectra), "guarded selection")
        if np.isin(spectra.mol_id[train], spectra.mol_id[selection]).any():
            raise ValueError("guarded fit and selection owners overlap")
        return train, selection


def trainer_source() -> dict:
    from casmi.forward import train as trainer

    names = ("casmi.forward.train", "casmi.forward.model", "casmi.forward.data", "casmi.forward.graph",
             "casmi.training", "casmi.cuda_graph", "casmi.checkpoint", "casmi.optim",
             "casmi.kernels.frag_mlp", "casmi.kernels.frag_pool")
    return {"modules": {name: receipt.file_digest(Path(sys.modules[name].__file__))["sha256"] for name in names},
            "trainer": receipt.file_digest(Path(trainer.__file__)),
            "runtime": receipt.versions(("numpy", "polars", "torch", "triton"))}


def resident_source() -> dict:
    root = Path(__file__).resolve().parents[1]
    files = ("forward/resident.py", "forward/resident_data.py", "e2s/gpumatch.py", "e2s/kpack.py", "batchbuf.py",
             "molstore.py", "spectra.py", "../../scripts/bench/refit_forward_resident_profile.py")
    return {name: receipt.file_digest(root / name) for name in files}


def require_resident_admission(fit: Path, resident: Path) -> dict:
    result = json.loads((resident / "admission.json").read_text())
    if (not result.get("passed") or not isinstance(result.get("window_capacity"), int) or result["window_capacity"] < 1 or
            result["fit"] != receipt.file_digest(fit / "manifest.json") or
            result["resident"] != receipt.file_digest(resident / "manifest.json") or
            result["content_seal"] != receipt.file_digest(resident / "content-seal.json") or
            result["trainer"] != trainer_source() or result["resident_code"] != resident_source()):
        raise ValueError("resident forward fitting requires the matching native admission and memory profile")
    return result


def resident_binding(fit: Path, resident: Path) -> dict:
    a = require_resident_admission(fit, resident)
    return {"resident_path": str(resident.resolve()), "resident_inputs": a["resident"],
            "resident_seal": a["content_seal"], "resident_code": a["resident_code"],
            "resident_window_capacity": a["window_capacity"]}


@contextmanager
def yield_signal():
    requested = False

    def mark(signum, frame):
        nonlocal requested
        requested = True

    prior = signal.signal(signal.SIGUSR1, mark)
    try:
        yield lambda: requested
    finally:
        signal.signal(signal.SIGUSR1, prior)


def run_slice(directory: Path, run: Path, number: int, resident: Path | None = None) -> int:
    from casmi.forward import train as trainer

    with yield_signal() as requested, locked(run / ".forward-refit.lock"):
        with usage.Scope(whole=True) as scope:
            phase_io = []
            io_stat = scope.path / "io.stat" if scope.path is not None else None
            start = monotonic()

            def record_io(phase: str, step: int) -> None:
                if io_stat is not None and io_stat.is_file():
                    phase_io.append({"phase": phase, "step": step, "elapsed_s": monotonic() - start,
                                     "io": io_stat.read_text().splitlines()})

            fit = PreparedFit.open(directory)
            fit.require_whole_source()
            inputs = None
            if resident is not None:
                from casmi.forward.resident_data import ResidentInputs

                inputs = ResidentInputs.open(resident, directory)
                fit.binding.update(resident_binding(directory, resident))
            cfg = trainer.TrainConfig(run_dir=str(run), molstore=str(fit.data / "molstore/corpus"),
                                      splits=str(fit.data / "splits"), workers=0 if inputs is not None else 8,
                                      checkpoint_minutes=CHECKPOINT_MINUTES,
                                      session_minutes=SESSION_MINUTES)
            apply_overrides(cfg, fit.manifest["recipe"])
            if cfg.init or cfg.fit_lib or cfg.ranking_manifest or cfg.architecture != "graph":
                raise ValueError("refit requires a fresh graph model and selects on guarded validation likelihood")
            claim = run / "refit.json"
            if not claim.exists() and any(p.name != ".forward-refit.lock" for p in run.iterdir()):
                raise ValueError("an existing unbound run cannot be used as a scratch refit")
            receipt.require(claim, fit.binding)
            if not (run / "last.pt").exists() and any((run / n).exists() for n in ("best.pt", "run_state.json")):
                raise ValueError("the authoritative last.pt is missing from this existing refit")
            try:
                extra = ({"resident_inputs": inputs, "resident_window_capacity": fit.binding["resident_window_capacity"],
                          "record_io": record_io}
                         if inputs is not None else {})
                trainer.train(cfg, refit=fit, yield_requested=requested, **extra)
            except SystemExit as stop:
                if stop.code != trainer.AUTOCULL_EXIT:
                    raise
        state = json.loads((run / "run_state.json").read_text())
        leases = run / "leases"
        leases.mkdir(exist_ok=True)
        resources = {"scope": scope.report(), "state": state}
        if phase_io:
            resources["phase_io"] = phase_io
        if scope.path is not None and (scope.path / "io.stat").is_file():
            resources["scope_io_cumulative"] = (scope.path / "io.stat").read_text().splitlines()
        receipt.write(leases / f"{number:03d}.json", resources)
        return YIELD_EXIT if state["status"] == "paused" and requested() else 0


def lease_command(directory: Path, run: Path, number: int, priority: int, resident: Path | None = None) -> list[str]:
    PreparedFit.open(directory).require_whole_source()
    if resident is not None:
        require_resident_admission(directory, resident)
    repo = Path(__file__).resolve().parents[3]
    interpreter = os.path.abspath(sys.executable)
    ident = hashlib.sha256(f"{directory}\n{run}\n{number}".encode()).hexdigest()
    bus = f"/run/user/{os.getuid()}"
    environment = {
        "PYTHONPATH": str(repo / "src"), "XDG_RUNTIME_DIR": bus, "DBUS_SESSION_BUS_ADDRESS": f"unix:path={bus}/bus",
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
        "POLARS_MAX_THREADS": "4", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "TORCHINDUCTOR_CACHE_DIR": str(directory.parent / "guarded-forward-compiler/inductor"),
        "TRITON_CACHE_DIR": str(directory.parent / "guarded-forward-compiler/triton"),
    }
    command = [
        "mlq", "submit", "--json", "--name", f"casmi-guarded-forward-v2-{number}",
        "--cwd", str(repo), "--priority", str(priority), "--max-parallel-runs", "1",
        "--time-limit", f"{OUTER_LEASE_SECONDS}s", "--yield-signal", "SIGUSR1", "--yield-exit-code", str(YIELD_EXIT),
        "--idempotency-key", f"guarded-forward-v2-{ident}",
        *[arg for name, value in environment.items() for arg in ("--env", f"{name}={value}")], "--",
        "systemd-run", "--user", "--scope", "--quiet", "--property=MemoryMax=4G", "--property=MemorySwapMax=0", interpreter,
        str(repo / "scripts/bench/run_priority.py"), "10", interpreter, "-m", "casmi.forward.refit", "run",
        "--slice", str(number), "--prepared", str(directory), "--run", str(run),
    ]
    if resident is not None:
        command.extend(("--resident", str(resident)))
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    stage = sub.add_parser("prepare")
    stage.add_argument("--data", required=True, type=Path)
    stage.add_argument("--recipe", required=True, type=Path)
    stage.add_argument("--out", required=True, type=Path)
    launch = sub.add_parser("lease", help="Print one bounded mlq command")
    launch.add_argument("--priority", type=int, default=0)
    for command in (launch, sub.add_parser("run")):
        command.add_argument("--slice", type=int, required=True)
        command.add_argument("--prepared", required=True, type=Path)
        command.add_argument("--run", required=True, type=Path)
        command.add_argument("--resident", type=Path)
    args = parser.parse_args()
    if args.action == "lease":
        if args.slice < 1:
            parser.error("--slice must be positive")
        print(shlex.join(lease_command(args.prepared.resolve(), args.run.resolve(), args.slice, args.priority, args.resident)))
    elif args.action == "run":
        if args.slice < 1:
            parser.error("--slice must be positive")
        raise SystemExit(run_slice(args.prepared.resolve(), args.run.resolve(), args.slice, args.resident))
    else:
        out = args.out.resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with locked(out.with_name(f".{out.name}.lock")):
            if out.exists():
                raise FileExistsError(out)
            with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as name:
                staging = Path(name)
                with usage.Scope(whole=True, interval=.05) as scope:
                    report = prepare(args.data.resolve(), args.recipe.resolve(), staging)
                receipt.write(staging / "manifest.json", report | {"scope": scope.report(), "source": receipt.source_digests()})
                staging.rename(out)
        print(out / "manifest.json")


if __name__ == "__main__":
    main()
