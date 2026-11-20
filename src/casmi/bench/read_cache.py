"""Project graph dimensions and fixed incumbent reads once per packed bench."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from casmi import receipt, usage
from casmi.bench import READ_CACHE, Bench
from casmi.bench.__main__ import query_rr
from casmi.cache import locked


def key_projection(dev: Bench, roster: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map physical rows to their query/key group once, preserving query order."""
    keep = dev.row_mask(roster)
    group = np.repeat(np.arange(len(dev.queries), dtype=np.int32), np.diff(dev.query_off))[keep]
    keys = dev.rows["key"][keep]
    order = np.lexsort((keys, group))
    q, key = group[order], keys[order]
    distinct = np.r_[True, (q[1:] != q[:-1]) | (key[1:] != key[:-1])][:len(q)]
    row_to_key = np.empty(len(order), dtype=np.int32)
    row_to_key[order] = np.cumsum(distinct, dtype=np.int32) - 1
    q, key = q[distinct], key[distinct]
    key_off = np.r_[0, np.cumsum(np.bincount(q, minlength=len(dev.queries)))]
    truth = np.asarray(dev.queries["truth_key"].fill_null("").to_numpy(), dtype="S14")
    return row_to_key, key_off, key == truth[q]


def build(pack: Path) -> dict:
    path = pack / READ_CACHE
    binding_path = pack / "binding.json"
    binding = receipt.file_digest(binding_path)
    with locked(pack / f".{READ_CACHE}.lock"):
        if path.exists():
            saved = json.loads((path / "binding.json").read_text())
            if saved["pack"] != binding:
                raise ValueError("read cache does not bind this bench")
            return saved
        data = Path(json.loads(binding_path.read_text())["request"]["data"])
        dev = Bench(pack / "dev", data)
        splits = (dev, Bench(pack / "train", data)) if (pack / "train").is_dir() else (dev,)
        tmp = path.with_name(f".{path.name}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        try:
            with usage.Scope(whole=True) as scope:
                graphs = dev.graphs()
                sids = np.unique(np.concatenate([bench.rows["sid"] for bench in splits]))
                sids = sids[sids >= 0]
                valid = graphs["status"][sids] == 0
                lengths = [
                    np.where(valid, graphs[f"{kind}_off"][sids + 1] - graphs[f"{kind}_off"][sids], 0)
                    for kind in ("atom", "bond")
                ]
                dimensions = np.column_stack(lengths).astype(np.uint16)
                for bench in splits:
                    sid = bench.rows["sid"]
                    out = np.zeros((len(sid), 2), dtype=np.uint16)
                    keep = sid >= 0
                    out[keep] = dimensions[np.searchsorted(sids, sid[keep])]
                    if "molgraph_row" in bench.rows:
                        legacy = bench.legacy_graphs()
                        old = bench.rows["molgraph_row"]
                        supported = old >= 0
                        unique, inverse = np.unique(old[supported], return_inverse=True)
                        header = legacy.off[unique]
                        atom = legacy.data[header]
                        bond = legacy.data[header + 1].astype(np.uint16) + 256 * legacy.data[header + 2].astype(np.uint16)
                        out[supported, 0], out[supported, 1] = atom[inverse], bond[inverse]
                    np.save(tmp / f"{bench.path.name}_dimensions.npy", out)
                conditions = {name: dev.rows[name] for name in dev.incumbents}
                for roster in dev.rosters:
                    query_rr(dev, conditions, roster).write_parquet(tmp / f"incumbents_{roster}.parquet")
                    for name, data in zip(("row_to_key", "key_off", "key_truth"), key_projection(dev, roster), strict=True):
                        np.save(tmp / f"{roster}_{name}.npy", data)
                result = {
                    "pack": binding,
                    "outputs": {p.name: receipt.file_digest(p) for p in tmp.iterdir()},
                    "source": receipt.source_digests(),
                    "usage": scope.report(),
                    "process": usage.process(),
                }
                receipt.write(tmp / "binding.json", result)
                tmp.rename(path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.pack), indent=2))
