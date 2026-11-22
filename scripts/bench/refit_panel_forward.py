"""Score a blinded held slice with the clean W1 forward model and five readout heads."""

from __future__ import annotations

import argparse
import json
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.cache import locked
from casmi.config import apply_overrides
from casmi.cuda_graph import use_expandable_segments
from casmi.forward import predict
from casmi.forward.readout import readout_scores
from casmi.forward.train import TrainConfig
from casmi.molstore import MolStore, mol_cache
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from scripts.bench.incumbent_projection import development_ids
from scripts.bench.refit_forward_scores import stage_native
from scripts.bench.refit_rank_data import DRAWINGS, KEYS, read_manifest, require_file

PHASES = ("pack-forward", "stage2", "readout")
QUERY_COLUMNS = ("qid", "mol_id", "spectra")


@dataclass(frozen=True)
class PanelSlice:
    work: Path
    spectra_path: Path
    inputs: dict
    binding: dict
    candidates: pl.DataFrame
    queries: pl.DataFrame

    @classmethod
    def open(cls, data: Path, arm: str, work: Path, rankers: Path) -> PanelSlice:
        source = data / "bench" / arm / "input-v1"
        source_manifest = source / "manifest.json"
        inputs = json.loads(source_manifest.read_text())["outputs"]
        prepare = work / "prepare/complete.json"
        shortlist = work / "shortlist/complete.json"
        p, s = (json.loads(path.read_text()) for path in (prepare, shortlist))
        sources = {name: p[name] for name in ("query_input", "query_range", "reference", "runtime")}
        selected = None
        if "development" in p:
            selected, sources["development"] = development_ids(data, arm, source / "input")
        if (p["phase"] != "prepare" or s["phase"] != "shortlist"
                or p["query_input"] != receipt.file_digest(source_manifest)
                or ("development" in s) != ("development" in p)
                or any(s.get(name) != sig for name, sig in sources.items())
                or s["metrics"]["ranker"] != receipt.file_digest(rankers / "fit-guided/manifest.json")):
            raise ValueError("the held shortlist does not bind the frozen input slice and clean guided ranker")
        original = require_file(source / "input/queries.parquet", inputs["input/queries.parquet"])
        query_file = require_file(prepare.parent / "queries.parquet", p["outputs"]["queries.parquet"])
        queries = pl.read_parquet(query_file, columns=list(QUERY_COLUMNS))
        start, stop = sources["query_range"]
        frozen = read_queries(original).sort("qid").slice(start, stop - start).select(*QUERY_COLUMNS)
        if frozen["qid"].to_list() != list(range(start, stop)):
            raise ValueError("the slice falls outside the frozen blinded acquisition order")
        if selected is not None:
            if p["development"] != sources["development"]:
                raise ValueError("the slice references a different development selector")
            frozen = frozen.filter(pl.col("qid").is_in(selected.implode()))
        if not queries.equals(frozen):
            raise ValueError("the slice does not preserve the frozen blinded acquisition bags")
        roster = require_file(shortlist.parent / "shortlist.parquet", s["outputs"]["shortlist.parquet"])
        candidates = pl.read_parquet(roster, columns=list(DRAWINGS))
        if (not len(candidates) or candidates.select(*KEYS).n_unique() != len(candidates)
                or any(candidates[name].null_count() for name in DRAWINGS)
                or not candidates["qid"].is_in(queries["qid"].implode()).all()):
            raise ValueError("the physical shortlist is empty or has invalid or duplicate candidate identities")
        return cls(work, source / "input/spectra_store", inputs,
                   sources | {"shortlist": receipt.file_digest(shortlist), "prepare": receipt.file_digest(prepare)},
                   candidates, queries)

    def spectrum_inputs(self, data: Path) -> SpectrumStore:
        prefix = "input/spectra_store/"
        for name in ("meta.parquet", "adducts.txt", "peak_off.npy", "ce.npy", "mz.npy", "intensity.npy"):
            require_file(self.spectra_path / name, self.inputs[prefix + name])
        eval_adducts = self.spectra_path / "adducts.txt"
        if receipt.file_digest(eval_adducts) != receipt.file_digest(data / "corpus/spectra_store/adducts.txt"):
            raise ValueError("the held and forward training spectra use different adduct ordinals")
        return SpectrumStore(self.spectra_path)

    def acquisitions(self, spectra: SpectrumStore) -> dict:
        specs = self.queries.explode("spectra", empty_as_null=False)
        rows = specs["spectra"].to_numpy()
        if (specs["spectra"].null_count() or (rows < 0).any() or (rows >= len(spectra)).any()
                or not np.array_equal(spectra.mol_id[rows], specs["mol_id"].to_numpy())):
            raise ValueError("held acquisitions do not match their owners in the blinded physical store")
        return self.query_spectra()

    def query_spectra(self) -> dict:
        return dict(self.queries.select("qid", "spectra").iter_rows())


@dataclass(frozen=True)
class ForwardStack:
    checkpoint: dict
    model: Path
    model_digest: dict
    version: dict

    @classmethod
    def open(cls, rankers: Path) -> ForwardStack:
        directory = rankers / "forward-scores"
        manifest = directory / "manifest.json"
        signed = read_manifest(manifest)
        origin = signed["provenance"]
        if origin.get("readout_oof") is not True or not origin.get("guarded_fit") or origin.get("cpu_fixture"):
            raise ValueError("the held panel requires the guard-clean forward model and fitted donor readout")
        model = directory / "readout-model.pt"
        model_digest = signed["outputs"][model.name]
        require_file(model, model_digest)
        return cls(origin["checkpoint"], model, model_digest, receipt.file_digest(manifest))


def pack(panel: PanelSlice, stack: ForwardStack, data: Path, checkpoint: Path, out: Path,
         workers: int, max_bytes: int) -> dict:
    require_file(checkpoint, stack.checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = TrainConfig()
    apply_overrides(cfg, state["config"], ignore_unknown=True)
    if cfg.architecture != "graph" or cfg.init or cfg.fit_lib or cfg.ranking_manifest:
        raise ValueError("the held forward bridge requires the guard-clean graph recipe")
    del state
    spectra = panel.spectrum_inputs(data)
    cache = mol_cache(data / "cache")
    rows = cache.rows(panel.candidates["smiles"], workers=workers, chunk=256)
    staged = stage_native(panel, spectra, cfg, (MolStore(cache), rows), out / "native", min(workers, 4), max_bytes)
    return {"checkpoint": stack.checkpoint, "donor_forward": stack.version, "native": staged,
            "outputs": {"native/manifest.json": staged["staged"]}}


def check_from_slice(panel: PanelSlice, directory: Path, phase: str) -> dict:
    path = directory / "complete.json"
    binding = json.loads(path.read_text())
    if binding["phase"] != phase or any(binding.get(k) != sig for k, sig in panel.binding.items()):
        raise ValueError(f"{path} was made for another physical shortlist or held slice")
    return binding


def check_score_rows(panel: PanelSlice, scores: pl.DataFrame, columns: tuple[str, ...]) -> pl.DataFrame:
    if not scores.select(*KEYS).equals(panel.candidates.select(*KEYS)):
        raise ValueError("forward scoring changed or reordered the held shortlist")
    for name in columns:
        values = scores[name]
        if not values.dtype.is_float() or not values.is_finite().fill_null(True).all():
            raise ValueError(f"{name} must be finite or explicitly null")
    return scores.select(*KEYS, *columns)


def stage2(panel: PanelSlice, stack: ForwardStack, checkpoint: Path, out: Path) -> dict:
    require_file(checkpoint, stack.checkpoint)
    directory = panel.work / "pack-forward"
    packed = check_from_slice(panel, directory, "pack-forward")
    if packed["checkpoint"] != stack.checkpoint or packed["donor_forward"] != stack.version:
        raise ValueError("the held forward pack used a different donor stack")
    stage = directory / "native"
    require_file(stage / "manifest.json", packed["outputs"]["native/manifest.json"])
    native = out / "peaks"
    queries = panel.query_spectra()
    if (native / "complete.json").is_file():
        host = predict._staged_header(stage, panel.candidates, queries)["host"]
        raw = predict._reuse(native, predict._bindings(checkpoint, host, torch.bfloat16))
    else:
        use_expandable_segments()
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("held forward scoring requires native CUDA BF16")
        raw = predict.forward_scores_with_peaks(checkpoint, panel.candidates, queries, None, 0, peaks=native, staged=stage)
    scores = check_score_rows(panel, raw, ("fwd_ll", "fwd_explained"))
    scores.write_parquet(out / "forward.parquet")
    return {"checkpoint": stack.checkpoint, "donor_forward": stack.version,
            "pack": receipt.file_digest(directory / "complete.json"),
            "outputs": {"forward.parquet": receipt.file_digest(out / "forward.parquet"),
                        "peaks/complete.json": receipt.file_digest(native / "complete.json")}}


def readout(panel: PanelSlice, stack: ForwardStack, out: Path) -> dict:
    directory = panel.work / "stage2"
    forward = check_from_slice(panel, directory, "stage2")
    if forward["checkpoint"] != stack.checkpoint or forward["donor_forward"] != stack.version:
        raise ValueError("held forward scores and readout heads belong to different donor stacks")
    peaks = directory / "peaks"
    manifest = require_file(peaks / "complete.json", forward["outputs"]["peaks/complete.json"])
    native = json.loads(manifest.read_text())
    if (native["complete"] is not True or native["bindings"]["checkpoint"] != stack.checkpoint["sha256"]
            or set(native["outputs"]) != set(predict.PUBLIC)):
        raise ValueError("the held peak payload is incomplete or comes from another checkpoint")
    for name, sha in native["outputs"].items():
        if receipt.file_digest(peaks / name)["sha256"] != sha:
            raise ValueError(f"the bound held forward peak array changed: {name}")
    raw = pl.read_parquet(require_file(directory / "forward.parquet", forward["outputs"]["forward.parquet"]))
    check_score_rows(panel, raw, ("fwd_ll", "fwd_explained"))
    scores = check_score_rows(panel, readout_scores(stack.model, peaks, raw), ("fwd_readout",))
    scores.write_parquet(out / "forward-readout.parquet")
    return {"model": stack.model_digest, "forward": receipt.file_digest(directory / "complete.json"),
            "donor_forward": stack.version, "outputs": {
                "forward-readout.parquet": receipt.file_digest(out / "forward-readout.parquet")}}


def execute(args) -> Path:
    panel = PanelSlice.open(args.data, args.arm, args.work, args.rankers)
    stack = ForwardStack.open(args.rankers)
    dest = panel.work / args.phase
    with locked(panel.work / f".{args.phase}.lock"):
        persistent = args.phase == "stage2"
        if (dest / "complete.json").exists() or (dest.exists() and not persistent):
            raise FileExistsError(dest)
        if persistent:
            dest.mkdir(exist_ok=True)
        location = nullcontext(dest) if persistent else tempfile.TemporaryDirectory(prefix=f".{args.phase}-", dir=panel.work)
        with location as name:
            out = Path(name)
            with usage.Scope(whole=True) as scope:
                if args.phase == "pack-forward":
                    result = pack(panel, stack, args.data, args.checkpoint, out, args.workers, args.max_pack_gib << 30)
                elif args.phase == "stage2":
                    result = stage2(panel, stack, args.checkpoint, out)
                else:
                    result = readout(panel, stack, out)
            source = receipt.source_digests() | {"scripts.bench.refit_panel_forward": receipt.file_digest(
                Path(__file__))["sha256"]}
            if args.phase != "pack-forward" and torch.cuda.is_initialized():
                result["gpu_peak_bytes"] = {"allocated": torch.cuda.max_memory_allocated(),
                                            "reserved": torch.cuda.max_memory_reserved()}
            receipt.write(out / "complete.json", {"phase": args.phase, **panel.binding, **result,
                                                   "scope": scope.report(), "source": source})
            if out != dest:
                out.rename(dest)
    return dest / "complete.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    for name in ("data", "work", "rankers", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=name != "checkpoint")
    parser.add_argument("--arm", required=True, choices=("enveda-series", "np-series"))
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--max-pack-gib", type=int, default=96)
    args = parser.parse_args()
    if args.max_pack_gib < 1 or (args.phase != "readout" and args.checkpoint is None):
        parser.error("a positive pack budget and a checkpoint for pack-forward or stage2 are required")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    print(execute(args))


if __name__ == "__main__":
    main()
