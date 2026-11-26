"""Build and publish the four shards of the copy-qualified W1 topology companion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import receipt, usage
from casmi.disk import clone
from casmi.isoformer.library import MAX_LIBRARY_DONORS, MAX_PEAK_DONORS
from casmi.isoformer.library_data import LibrarySidecar, _check_keys
from scripts.iso_rag.topology_wide import BAG_PROBE_CAP, MIN_TANIMOTO, PAIR_CAP, WideInputs, build

SHARDS = 4
LANE = "w1-full"
SHARD_FORMAT = "iso-rag-w1-topology-shard-v1"
SPARSE_COLUMNS = ("site_keys", "mcs_core", "mcs_modified", "ion_keys", "ion")
EXACT_COLUMNS = ("exact_scan_score", "exact_scan_valid")
BUILD_COUNTS = (
    "sampled_native_candidates", "eligible_graph_donor_pairs", "eligible_graph_candidates",
    "probe_count", "projected_probe_count", "probed_candidate_count",
    "mcs_only_count", "mcs_only_candidate_count",
)


def partition(groups: list[np.ndarray], index: int) -> tuple[dict, list[np.ndarray]]:
    """Assign complete acquisition groups while preserving global nomination offsets."""
    if not 0 <= index < SHARDS or len(groups) < SHARDS:
        raise ValueError("W1 topology needs exactly four nonempty acquisition shards")
    width, extra = divmod(len(groups), SHARDS)
    start = index * width + min(index, extra)
    stop = start + width + (index < extra)
    subset = groups[start:stop]
    return {
        "index": index, "shard_count": SHARDS, "group_start": start, "group_stop": stop,
        "bag_ids": np.concatenate(subset).tolist(),
    }, subset


def _columns(out: Path, arrays: dict[str, np.ndarray]) -> dict:
    outputs = {}
    for name, value in arrays.items():
        path = out / f"{name}.npy"
        np.save(path, value, allow_pickle=False)
        outputs[path.name] = receipt.file_digest(path)
    return outputs


def _check_exact(arrays: dict[str, np.ndarray], candidates: int) -> None:
    for name, dtype in zip(EXACT_COLUMNS, (np.float32, np.bool_), strict=True):
        values = arrays[name]
        if values.shape != (candidates,) or values.dtype != dtype or values.any():
            raise ValueError("full W1 must withhold its exact-scan comparator on every candidate")


def _check_coordinates(arrays: dict[str, np.ndarray], candidate_keys: np.ndarray, allowed: list[int]) -> None:
    sites, ions = arrays["site_keys"], arrays["ion_keys"]
    _check_keys("W1 shard site keys", sites, 2)
    _check_keys("W1 shard ion keys", ions, 4)
    if (sites[:, 0] >= len(candidate_keys)).any():
        raise ValueError("W1 shard site ordinal exceeds the native candidate axis")
    if not np.isin(candidate_keys[sites[:, 0], 0], allowed).all() or not np.isin(ions[:, 0], allowed).all():
        raise ValueError("W1 shard contains topology outside its copy-qualified bag partition")


def _load_shard(path: Path, expected: dict, inputs: dict, candidate_keys: np.ndarray) -> tuple[dict, dict]:
    manifest = json.loads((path / "manifest.json").read_text())
    if (manifest.get("format") != SHARD_FORMAT or manifest.get("partition") != expected
            or manifest.get("base_sha256") != inputs["base"]["sha256"]
            or any(manifest["inputs"].get(role) != digest for role, digest in inputs.items())):
        raise ValueError(f"W1 topology shard does not bind its exact parent and partition: {path}")
    arrays = {}
    for name in (*SPARSE_COLUMNS, *EXACT_COLUMNS):
        file = path / f"{name}.npy"
        if receipt.file_digest(file) != manifest["outputs"].get(file.name):
            raise ValueError(f"W1 topology shard array changed: {file}")
        arrays[name] = np.load(file, mmap_mode="r", allow_pickle=False)
    _check_exact(arrays, len(candidate_keys))
    _check_coordinates(arrays, candidate_keys, expected["bag_ids"])
    cfg = manifest["config"]
    if (cfg["lane"] != LANE or cfg["sampled_bags"] != len(expected["bag_ids"])
            or cfg["sampled_acquisitions"] != expected["group_stop"] - expected["group_start"]
            or cfg["native_candidates"] != len(candidate_keys)
            or cfg["bag_probe_cap"] != BAG_PROBE_CAP or cfg["pair_cap"] != PAIR_CAP
            or cfg["minimum_tanimoto"] != MIN_TANIMOTO or cfg["exact_scan_valid"] != 0
            or cfg["site_count"] != len(arrays["site_keys"]) or cfg["ion_count"] != len(arrays["ion_keys"])):
        raise ValueError(f"W1 topology shard changed its build policy or replay counts: {path}")
    return manifest, arrays


def _merge_columns(shards: list[dict], candidates: int) -> dict:
    arrays = {
        "exact_scan_score": np.zeros(candidates, dtype=np.float32),
        "exact_scan_valid": np.zeros(candidates, dtype=bool),
    }
    for key, values in (("site_keys", ("mcs_core", "mcs_modified")), ("ion_keys", ("ion",))):
        addresses = np.concatenate([shard[key] for shard in shards])
        order = np.lexsort(addresses.T[::-1])
        arrays[key] = addresses[order]
        _check_keys(f"merged W1 {key}", arrays[key], addresses.shape[1])
        for name in values:
            arrays[name] = np.concatenate([shard[name] for shard in shards])[order]
    return arrays


def build_shard(data: Path, root: Path, index: int, workers: int) -> dict:
    from scripts.iso_rag.topology_wide import qualified_w1_groups

    out = root / f"shard-{index}"
    if out.exists():
        raise FileExistsError(out)
    with usage.Scope() as scope:
        source = WideInputs(data, LANE)
        expected, groups = partition(qualified_w1_groups(source), index)
        arrays, config = build(source, workers, groups=groups, stratum_offset=expected["group_start"])
        candidate_keys = source.array("candidate_keys")
        _check_coordinates(arrays, candidate_keys, expected["bag_ids"])
        _check_exact(arrays, len(candidate_keys))
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root, prefix=".w1-topology-shard-") as tmp:
            stage = Path(tmp)
            outputs = _columns(stage, arrays)
            manifest = {
                "format": SHARD_FORMAT, "partition": expected, "config": config,
                "base_sha256": source.inputs["base"]["sha256"], "inputs": source.inputs,
                "outputs": outputs, "usage": scope.report(),
                "source": receipt.source_digests(), "versions": receipt.versions(),
            }
            receipt.write(stage / "manifest.json", manifest)
            stage.rename(out)
    return {
        "shard": index, "groups": config["sampled_acquisitions"], "bags": config["sampled_bags"],
        "sites": config["site_count"], "ions": config["ion_count"], "usage": manifest["usage"],
    }


def _config(arrays: dict, manifests: list[dict], groups: list[np.ndarray], candidate_keys: np.ndarray) -> dict:
    sites, ions = arrays["site_keys"], arrays["ion_keys"]
    return {
        "lane": LANE, "qualified_bags": sum(map(len, groups)), "qualified_acquisitions": len(groups),
        "native_candidates": len(candidate_keys),
        **{name: sum(m["config"][name] for m in manifests) for name in BUILD_COUNTS},
        "shard_unique_graph_pair_calls": sum(m["config"]["unique_graph_pairs"] for m in manifests),
        "bag_probe_cap": BAG_PROBE_CAP, "pair_cap": PAIR_CAP, "minimum_tanimoto": MIN_TANIMOTO,
        "site_count": len(sites), "site_candidate_count": len(np.unique(sites[:, 0])),
        "site_bag_count": len(np.unique(candidate_keys[sites[:, 0], 0])),
        "tail_site_count": int((sites[:, 1] >= MAX_PEAK_DONORS).sum()),
        "sites_by_rank": np.bincount(sites[:, 1], minlength=MAX_LIBRARY_DONORS).tolist(),
        "ion_count": len(ions), "tail_ion_count": int((ions[:, 3] >= MAX_PEAK_DONORS).sum()),
        "shifted_ion_count": int((arrays["ion"][:, 1] > 0).sum()),
        "ions_by_rank": np.bincount(ions[:, 3], minlength=MAX_LIBRARY_DONORS).tolist(),
        "exact_scan_valid": 0, "exact_scan_pool": "withheld",
    }


def merge(data: Path, root: Path, out: Path) -> dict:
    from scripts.iso_rag.topology_wide import qualified_w1_groups

    if out.exists():
        raise FileExistsError(out)
    with usage.Scope() as scope:
        source = WideInputs(data, LANE)
        groups = qualified_w1_groups(source)
        all_bags = np.concatenate(groups)
        if len(np.unique(all_bags)) != len(all_bags):
            raise ValueError("qualified W1 acquisition groups repeat a native bag")
        candidate_keys = source.array("candidate_keys")
        inputs = dict(source.inputs)
        manifests, columns, shard_hashes = [], [], {}
        for index in range(SHARDS):
            expected, _ = partition(groups, index)
            path = root / f"shard-{index}"
            manifest, arrays = _load_shard(path, expected, inputs, candidate_keys)
            # Each shard may open different optional source arrays, but a shared
            # input role must address identical bytes throughout the pack.
            for role, digest in manifest["inputs"].items():
                if source.inputs.setdefault(role, digest) != digest:
                    raise ValueError(f"W1 shards disagree on the signed input {role!r}")
            manifests.append(manifest)
            columns.append(arrays)
            shard_hashes[path.name] = receipt.file_digest(path / "manifest.json")
        arrays = _merge_columns(columns, len(candidate_keys))
        config = _config(arrays, manifests, groups, candidate_keys)
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix=".w1-topology-release-") as tmp:
            stage = Path(tmp) / "w1-r25"
            clone(source.base, stage)
            top = stage / "topology"
            top.mkdir()
            outputs = _columns(top, arrays)
            manifest = {
                "format": "iso-rag-topology-v2", "purpose": "evaluation", "config": config,
                "base_sha256": inputs["base"]["sha256"], "inputs": source.inputs,
                "shards": shard_hashes, "outputs": outputs,
                "source": receipt.source_digests(), "versions": receipt.versions(),
                "usage": scope.report(),
            }
            receipt.write(top / "manifest.json", manifest)
            if receipt.file_digest(stage / "manifest.json") != inputs["base"]:
                raise ValueError("published topology must preserve the native parent bytes")
            bags = (source.origin / source.spec["tables"]["bags"]["path"]).parent
            spectra = source.origin / source.spec["stores"]["packed"]["path"]
            graph = source.origin / source.spec["stores"]["graph"]["path"]
            LibrarySidecar.open(stage, bags, spectra, graph, donor_readout=True, flash_analog=True, topology=True)
            stage.rename(out)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="action", required=True)
    shard = commands.add_parser("shard", help="build one balanced physical-acquisition shard")
    shard.add_argument("--shards-dir", type=Path, required=True)
    shard.add_argument("--index", type=int, choices=range(SHARDS), required=True)
    shard.add_argument("--workers", type=int, default=1)
    publish = commands.add_parser("merge", help="verify and publish a native W1 evaluation companion")
    publish.add_argument("--shards-dir", type=Path, required=True)
    publish.add_argument("--out", type=Path, required=True, help="published full native parent directory")
    args = parser.parse_args()
    data, root = args.data.resolve(), args.shards_dir.resolve()
    result = (build_shard(data, root, args.index, args.workers) if args.action == "shard"
              else merge(data, root, args.out.resolve()))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
