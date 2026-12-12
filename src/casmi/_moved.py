from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path

MOVED: dict[str, str] = {
    "casmi.absent": "casmi.models.absent",
    "casmi.aligned": "casmi.models.aligned",
    "casmi.analog_ctx": "casmi.models.analog_ctx",
    "casmi.analog_evidence": "casmi.pipeline.analog_evidence",
    "casmi.analogs": "casmi.pipeline.analogs",
    "casmi.analogs_c2": "casmi.pipeline.analogs_c2",
    "casmi.analogs_embed": "casmi.models.analogs_embed",
    "casmi.autocull": "casmi.nn.autocull",
    "casmi.batchbuf": "casmi.nn.batchbuf",
    "casmi.batchring": "casmi.nn.batchring",
    "casmi.bayesian": "casmi.models.bayesian",
    "casmi.bench": "casmi.pipeline.bench",
    "casmi.c3": "casmi.models.c3",
    "casmi.c3gen": "casmi.models.c3gen",
    "casmi.cache": "casmi.core.cache",
    "casmi.checkpoint": "casmi.nn.checkpoint",
    "casmi.chem": "casmi.core.chem",
    "casmi.compile_cache": "casmi.core.compile_cache",
    "casmi.config": "casmi.core.config",
    "casmi.crossfit": "casmi.pipeline.crossfit",
    "casmi.cuda_graph": "casmi.nn.cuda_graph",
    "casmi.data": "casmi.core.data",
    "casmi.denovo": "casmi.models.denovo",
    "casmi.device": "casmi.core.device",
    "casmi.disk": "casmi.core.disk",
    "casmi.distill": "casmi.models.distill",
    "casmi.e2s": "casmi.models.e2s",
    "casmi.envprior": "casmi.models.envprior",
    "casmi.eval": "casmi.core.eval",
    "casmi.exclusions": "casmi.core.exclusions",
    "casmi.f0_runtime": "casmi.models.f0_runtime",
    "casmi.fingerprint_bits": "casmi.core.fingerprint_bits",
    "casmi.forest": "casmi.pipeline.forest",
    "casmi.forward": "casmi.models.forward",
    "casmi.fragments": "casmi.core.fragments",
    "casmi.fragpart": "casmi.core.fragpart",
    "casmi.fusion": "casmi.pipeline.fusion",
    "casmi.gate": "casmi.pipeline.gate",
    "casmi.generate": "casmi.models.generate",
    "casmi.graph_records": "casmi.core.graph_records",
    "casmi.heavy_overlay": "casmi.core.heavy_overlay",
    "casmi.holdout": "casmi.core.holdout",
    "casmi.input_digest": "casmi.nn.input_digest",
    "casmi.inverse": "casmi.models.inverse",
    "casmi.ionize": "casmi.models.ionize",
    "casmi.isodiff_v2": "casmi.models.isodiff_v2",
    "casmi.isodiff_v3": "casmi.models.isodiff_v3",
    "casmi.isoformer": "casmi.models.isoformer",
    "casmi.kernels": "casmi.models.kernels",
    "casmi.libmatch": "casmi.models.libmatch",
    "casmi.metric": "casmi.core.metric",
    "casmi.molgraph": "casmi.core.molgraph",
    "casmi.molstore": "casmi.core.molstore",
    "casmi.neuralms": "casmi.models.neuralms",
    "casmi.numba_cache": "casmi.core.numba_cache",
    "casmi.omni": "casmi.models.omni",
    "casmi.one": "casmi.models.one",
    "casmi.oof_folds": "casmi.core.oof_folds",
    "casmi.optim": "casmi.nn.optim",
    "casmi.physics": "casmi.models.physics",
    "casmi.plddt": "casmi.models.plddt",
    "casmi.poe": "casmi.pipeline.poe",
    "casmi.prior_shift": "casmi.pipeline.prior_shift",
    "casmi.queries": "casmi.core.queries",
    "casmi.rank": "casmi.pipeline.rank",
    "casmi.ranker_artifact": "casmi.pipeline.ranker_artifact",
    "casmi.receipt": "casmi.core.receipt",
    "casmi.retrieval": "casmi.models.retrieval",
    "casmi.rival": "casmi.models.rival",
    "casmi.rival_v2": "casmi.models.rival_v2",
    "casmi.rival_v3": "casmi.models.rival_v3",
    "casmi.roster": "casmi.pipeline.roster",
    "casmi.setrank_features": "casmi.pipeline.setrank_features",
    "casmi.setrank_nomination": "casmi.pipeline.setrank_nomination",
    "casmi.spec2fp": "casmi.models.spec2fp",
    "casmi.specduel": "casmi.models.specduel",
    "casmi.spectra": "casmi.core.spectra",
    "casmi.spectral": "casmi.core.spectral",
    "casmi.specuni": "casmi.models.specuni",
    "casmi.specworld": "casmi.models.specworld",
    "casmi.stage1_unified": "casmi.pipeline.stage1_unified",
    "casmi.stage2_v5": "casmi.pipeline.stage2_v5",
    "casmi.structure": "casmi.core.structure",
    "casmi.studies": "casmi.lab.studies",
    "casmi.submit": "casmi.pipeline.submit",
    "casmi.tb": "casmi.nn.tb",
    "casmi.training": "casmi.nn.training",
    "casmi.transformer": "casmi.nn.transformer",
    "casmi.treecross": "casmi.models.treecross",
    "casmi.usage": "casmi.core.usage",
    "casmi.v10_native": "casmi.pipeline.v10_native",
    "casmi.v15_clean": "casmi.pipeline.v15_clean",
    "casmi.v32": "casmi.models.v32",
    "casmi.v33": "casmi.models.v33",
    "casmi.v34": "casmi.models.v34",
    "casmi.v35": "casmi.models.v35",
    "casmi.v8_unify": "casmi.pipeline.v8_unify",
    "casmi.writer": "casmi.models.writer",
    "casmi.xgbrank": "casmi.pipeline.xgbrank",
}

DISCOVERY = "scripts.discovery"


def _discovery(name: str) -> str | None:
    head, _, stem = name.rpartition(".")
    prefix = stem.split("_", 1)[0]
    if head != DISCOVERY or prefix == stem or not prefix.isidentifier():
        return None
    return f"{DISCOVERY}.{prefix}.{stem}"


def target(name: str) -> str | None:
    if name.startswith("casmi."):
        parts = name.split(".")
        for i in range(len(parts), 1, -1):
            if (new := MOVED.get(".".join(parts[:i]))) is not None:
                return ".".join((new, *parts[i:]))
        return None
    if name.startswith(DISCOVERY + "."):
        parts = name.split(".")
        for i in range(len(parts), 2, -1):
            if (new := _discovery(".".join(parts[:i]))) is not None:
                return ".".join((new, *parts[i:]))
    return None


def canonical(name: str) -> str:
    return target(name) or name


class Alias(importlib.abc.MetaPathFinder, importlib.abc.InspectLoader):
    def find_spec(self, fullname, path=None, target_=None):
        if (new := target(fullname)) is None:
            return None
        try:
            found = importlib.util.find_spec(new)
        except ModuleNotFoundError:
            found = None
        if found is None:
            return None
        spec = importlib.util.spec_from_loader(fullname, self, origin=found.origin,
                                               is_package=found.submodule_search_locations is not None)
        spec.has_location = found.has_location
        if found.submodule_search_locations is not None:
            spec.submodule_search_locations = list(found.submodule_search_locations)
        return spec

    def __init__(self):
        self._own = {}

    def create_module(self, spec):
        module = importlib.import_module(target(spec.name))
        self._own[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self._own.pop(module.__spec__.name)

    def get_code(self, fullname):
        new = target(fullname)
        spec = importlib.util.find_spec(new)
        return spec.loader.get_code(new)

    def get_source(self, fullname):
        new = target(fullname)
        spec = importlib.util.find_spec(new)
        return spec.loader.get_source(new)

    def is_package(self, fullname):
        spec = importlib.util.find_spec(target(fullname))
        return spec.submodule_search_locations is not None


def install() -> None:
    if not any(isinstance(f, Alias) for f in sys.meta_path):
        sys.meta_path.insert(0, Alias())


def former_paths(path: str) -> list[str]:
    parts = path.split("/")
    out = []
    if parts[:2] == ["src", "casmi"] and len(parts) > 3:
        current = ".".join(parts[1:-1] + [parts[-1].removesuffix(".py")])
        for old, new in MOVED.items():
            if current == new or current.startswith(new + "."):
                rest = parts[1 + len(new.split(".")):]
                out.append("/".join(["src", *old.split("."), *rest]) if rest else "src/" + old.replace(".", "/") + ".py")
                break
    elif parts[:2] == ["scripts", "discovery"] and len(parts) == 4:
        out.append(f"scripts/discovery/{parts[2]}.py" if parts[3] == "__init__.py" else f"scripts/discovery/{parts[3]}")
    elif parts[0] == "tests" and len(parts) == 3 and parts[2].startswith("test_"):
        out.append(f"tests/{parts[2]}")
    elif parts[:2] == ["docs", "history"] and len(parts) == 3:
        out.append(f"docs/{parts[2]}")
    return out


_LEDGER: dict[str, dict] | None = None


def recorded(path: Path | str, digest: str) -> tuple[str, str]:
    global _LEDGER
    root = Path(__file__).resolve().parents[2]
    if _LEDGER is None:
        ledger = root / "src/casmi/lab/layout-repin.json"
        _LEDGER = {e["path"]: e for e in json.loads(ledger.read_text())} if ledger.is_file() else {}
    try:
        rel = Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return str(path), digest
    entry = _LEDGER.get(rel)
    former = (former_paths(rel) or [rel])[0]
    return former, entry["base_sha256"] if entry is not None and entry["sha256"] == digest else digest


def digests(path: Path | str, digest: str) -> set[str]:
    recorded(path, digest)
    try:
        rel = Path(path).resolve().relative_to(Path(__file__).resolve().parents[2]).as_posix()
    except ValueError:
        return {digest}
    entry = (_LEDGER or {}).get(rel)
    if entry is None or entry["sha256"] != digest:
        return {digest}
    return {digest, entry["base_sha256"], *entry.get("earlier", [])}


def current_path(path: str) -> str | None:
    parts = path.split("/")
    if parts[:2] == ["src", "casmi"] and len(parts) > 2:
        dotted = ".".join(parts[1:-1] + [parts[-1].removesuffix(".py")])
        new = target(dotted)
        if new is None:
            return None
        return "src/" + new.replace(".", "/") + (".py" if parts[-1].endswith(".py") else "")
    if parts[:2] == ["scripts", "discovery"] and len(parts) == 3 and parts[2].endswith(".py"):
        new = _discovery(f"{DISCOVERY}.{parts[2].removesuffix('.py')}")
        return new.replace(".", "/") + ".py" if new else None
    return None


def spellings(name: str) -> list[str]:
    if "/" in name:
        found = [current_path(name), *former_paths(name)]
    else:
        found = [target(name)]
        for old, new in MOVED.items():
            if name == new or name.startswith(new + "."):
                found.append(old + name[len(new):])
        head, _, stem = name.rpartition(".")
        group = head.rpartition(".")
        if group[0] == DISCOVERY and stem.startswith(group[2] + "_"):
            found.append(f"{DISCOVERY}.{stem}")
    return [f for f in dict.fromkeys(found) if f and f != name]


def package_file(name: str, package: Path | str) -> Path:
    parts = name.removesuffix(".py").split("/")
    parts = parts[:-1] if parts[-1] == "__init__" else parts
    found = module_file(".".join(["casmi", *parts]), Path(package).parent)
    return found if found is not None else Path(package) / name


def package_name(path: str) -> str:
    former = former_paths(f"src/casmi/{path}")
    return former[0].removeprefix("src/casmi/") if former else path


def module_file(name: str, src: Path | str) -> Path | None:
    for candidate in dict.fromkeys((name, canonical(name))):
        base = Path(src).joinpath(*candidate.split("."))
        for path in (base / "__init__.py", base.with_suffix(".py")):
            if path.is_file():
                return path
    return None
