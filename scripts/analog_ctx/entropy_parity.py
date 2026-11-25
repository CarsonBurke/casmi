"""Compare legacy and stamped hybrid entropy search over sealed query acquisitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from casmi import receipt, usage
from casmi.analogs import TOL_DA, FlashEntropySearchCore, _clean, _index, _published
from casmi.spectra import SpectrumStore
from scripts.analog_ctx.coverage import PANELS_INPUT, panel_inputs


def build(data: Path) -> dict:
    _, index = _published(data / "eval/analog_index")
    fast = {mode: _index(index.path / mode)[0] for mode in ("positive", "negative")}
    old = {mode: FlashEntropySearchCore() for mode in fast}
    for mode in fast:
        for name in ("index", "total_spectra_num", "total_peaks_num", "mz_index_step", "max_ms2_tolerance_in_da"):
            setattr(old[mode], name, getattr(fast[mode], name))
    panels = {}
    inputs = {}
    warmed = set()
    for name in PANELS_INPUT:
        queries, path = panel_inputs(data, name, inputs)
        store = SpectrumStore(path)
        scanned = queries["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()
        rows = scanned[np.linspace(0, len(scanned) - 1, 32, dtype=int)]
        mode_of = store.meta["mode"].to_numpy()
        seconds = [0.0, 0.0]
        seen = set()
        nonempty = 0
        comparisons = 0
        for i, row in enumerate(rows):
            mode = mode_of[row]
            peaks = _clean(*store.peaks(int(row)), store.precursor_mz[row])
            if not len(peaks):
                continue
            kwargs = {"precursor_mz": float(store.precursor_mz[row]), "peaks": peaks, "ms2_tolerance_in_da": TOL_DA}
            engines = (old[mode], fast[mode])
            if mode not in warmed:
                for engine in engines:
                    engine.search_hybrid(**kwargs)
                warmed.add(mode)
            values = [None, None]
            for j in (i % 2, 1 - i % 2):
                start = process_time()
                values[j] = engines[j].search_hybrid(**kwargs)
                seconds[j] += process_time() - start
            if not np.array_equal(*values):
                raise ValueError(f"{name} acquisition {row}: change in hybrid entropy score vector")
            comparisons += len(values[0])
            nonempty += 1
            seen.add(mode)
        panels[name] = {"acquisitions": nonempty, "polarities": sorted(seen), "comparisons": comparisons,
                        "legacy_cpu_s": seconds[0], "stamped_cpu_s": seconds[1], "ratio": seconds[0] / seconds[1]}
    return {"panels": panels, "index_generation": index.path.name, "inputs": inputs,
            "sources": receipt.source_digests()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        result = build(args.data.resolve())
    result["usage"] = scope.report()
    receipt.write(args.out, result)
    print(json.dumps(result["panels"], indent=2))


if __name__ == "__main__":
    main()
