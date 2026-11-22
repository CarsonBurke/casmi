"""Bench's inverse pack and read (scripts.bench.refit_inverse_scores) for S1 checkpoints, with counterfactual
spectrum interventions.

Three changes to bench's tool:
- A checkpoint is accepted when it matches the pack on the fields that shape the pack (`PACK_FIELDS`, max_peaks)
  rather than on its whole model config. So every S1 arm (domain or physics conditioning, trunk variants) reads
  the same packs.
- A pack's blocks hold molecule batches collated in its packing source's layout, which the scorer reads as views
  of its own: a source that collates the graph differently (bond lists in place of pair codes) reads garbage
  indices. The pack manifest records the layout's digest (`tower_layout`), and a read under a source with another
  layout, or of a pack without one, refuses: pack under the scorer's own source.
- The scorer is the checkpoint's training source, given on PYTHONPATH. It is not bench's sealed runtime, so run
  without --prepared-fit. The source's tree digest, and the commit if the export recorded one, go into each read
  manifest under "runtime_source".
- `--intervene NAME` transforms the spectra the model sees (`INTERVENTIONS`):
  - "ce-30": spectra whose collision energies are an Enveda set (a nonempty subset of {20, 40, 60} eV) read as one
    30 eV energy.
  - "ce-enveda": every other spectrum reads as {20, 40, 60} eV.
  - "top30-floor": peaks under 1% of the base peak are dropped, then the 30 most intense are kept.
  CE is not in a pack, so the CE interventions read the plain packs. The cross head's queries and annotations come
  from the peaks, so "top30-floor" reads only packs packed under it (`pack --intervene top30-floor`). The pack
  manifest records the intervention, and the read checks it.

`--domain D` conditions every spectrum of a domain-conditioned checkpoint as domain D, as domain_read.py does.
Usage:

    s1_read.py [--intervene NAME] [--domain D] {pack,read} <bench refit_inverse_scores arguments>

Run with PYTHONPATH=<checkpoint's training src>:<bench worktree>, under the same scope as bench's reads.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from casmi.spectra import SpectrumStore
from scripts.bench import refit_inverse_scores as bench

# Model fields a pack depends on: the molecule tower its blocks feed, and the cross head's peak queries and
# fragment annotations. The cross head must exist on both sides (the pack carries its annotations).
PACK_FIELDS = ("mol_tower", "cross_peaks", "fragment_cuts", "fragment_alternatives")
ENVEDA_CE = np.array([20.0, 40.0, 60.0], np.float32)
TOP_PEAKS, FLOOR = 30, 0.01


def enveda_set(ce: np.ndarray) -> np.ndarray:
    """Rows whose valid energies are a nonempty subset of Enveda-180's {20, 40, 60} eV."""
    valid = ~np.isnan(ce)
    inside = np.isin(ce, ENVEDA_CE) | ~valid
    return valid.any(1) & inside.all(1)


def ce_30(store: SpectrumStore) -> dict:
    rows = enveda_set(store.ce)
    store.ce = store.ce.copy()
    store.ce[rows] = np.nan
    store.ce[rows, 0] = 30.0
    return {"spectra_changed": int(rows.sum())}


def ce_enveda(store: SpectrumStore) -> dict:
    rows = ~enveda_set(store.ce)
    store.ce = store.ce.copy()
    store.ce[rows] = np.nan
    store.ce[rows, : len(ENVEDA_CE)] = ENVEDA_CE
    return {"spectra_changed": int(rows.sum())}


class TopFloorStore(SpectrumStore):
    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        m, inten = super().peaks(i)
        if not len(m):
            return m, inten
        keep = np.flatnonzero(inten >= FLOOR * inten.max())
        if len(keep) > TOP_PEAKS:
            keep = np.sort(keep[np.argpartition(-inten[keep], TOP_PEAKS)[:TOP_PEAKS]])
        return m[keep], inten[keep]


def top30_floor(store: SpectrumStore) -> dict:
    store.__class__ = TopFloorStore
    return {"top_peaks": TOP_PEAKS, "floor": FLOOR}


# name: (transform, whether it changes the peaks and so needs a pack made under it)
INTERVENTIONS = {"ce-30": (ce_30, False), "ce-enveda": (ce_enveda, False), "top30-floor": (top30_floor, True)}


def runtime_source() -> dict:
    import casmi

    src = Path(casmi.__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(src.rglob("*.py")):
        digest.update(path.relative_to(src).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    commit = src.parent / "COMMIT"
    return {"src": str(src), "tree_sha256": digest.hexdigest(),
            "commit": commit.read_text().strip() if commit.is_file() else None}


def tower_layout() -> dict:
    """The molecule tower batch layout of the source on the path: every field's name, dtype and shape, and a digest."""
    from casmi.inverse import score
    from casmi.inverse.data import InverseShape

    shape = getattr(score, "TOWER_SHAPE", None) or InverseShape(  # sources before TOWER_SHAPE built it inline
        spectra=1, rows=1, row_len=8, peaks=1, mols=score.MOL_CHUNK + 1, entries=score.MOL_ENTRIES, ce_values=1,
        graph_rows=score.GRAPH_ROWS, graph_row_len=score.GRAPH_ROW_LEN)
    fields = [[name, np.dtype(dtype).str, list(dims)] for name, (dtype, dims) in shape.fields().items()]
    return {"sha256": hashlib.sha256(repr(fields).encode()).hexdigest(), "fields": fields}


def pack_shape(max_peaks: int, model: dict) -> dict:
    return {"max_peaks": max_peaks, "cross": model["cross_layers"] > 0} | {k: model[k] for k in PACK_FIELDS}


def install(intervention: str | None, domain: str | None) -> None:
    transform, peak_level = INTERVENTIONS[intervention] if intervention else (None, False)
    record = {}
    source, layout = runtime_source(), tower_layout()

    def store(path):
        s = SpectrumStore(path)
        if transform is not None:
            record.update(transform(s))
        return s

    _prepare, _load_reader, _read = bench.prepare, bench.load_reader, bench.read

    def prepare(*args, **kwargs):
        if intervention and not peak_level:
            raise SystemExit(f"{intervention} leaves packs unchanged: read the plain packs")
        return _prepare(*args, **kwargs) | {"intervention": intervention, "intervention_record": record,
                                            "tower_layout": layout, "pack_runtime_source": source}

    def load_reader(checkpoint, device_name):
        model, cfg, device = _load_reader(checkpoint, device_name)
        if domain is not None:
            from casmi.data.domains import DOMAIN_INDEX

            model.spec.condition_domain_as(domain)  # raises for a physics-conditioned encoder
            assert int(model.spec.domain_as) == DOMAIN_INDEX[domain]
        return model, cfg, device

    def read(pack, spectra, checkpoint, out, reader, saved, **kwargs):
        model, cfg, _ = reader
        packed = saved.get("intervention")
        if packed != (intervention if peak_level else None):
            raise ValueError(f"pack {pack} was made under intervention {packed!r}; this read needs "
                             f"{intervention if peak_level else None!r}")
        packed_layout = saved.get("tower_layout", {}).get("sha256")
        if packed_layout != layout["sha256"]:
            raise ValueError(f"pack {pack} holds molecule batches in layout {packed_layout}, and this source reads "
                             f"{layout['sha256']}: pack it under this source")
        actual = {"max_peaks": cfg["max_peaks"], "model": asdict(model.cfg)}
        want = pack_shape(**saved["checkpoint_shape"])
        if pack_shape(**actual) != want:
            raise ValueError(f"the checkpoint does not fit the pack: {pack_shape(**actual)} against {want}")
        # Bench's whole-config check, against the checkpoint's own config once the pack fields agree.
        result = _read(pack, spectra, checkpoint, out, reader, saved | {"checkpoint_shape": actual}, **kwargs)
        return result | {"pack_checkpoint_shape": saved["checkpoint_shape"], "checkpoint_config": actual,
                         "runtime_source": source, "domain": domain, "intervention": intervention,
                         "intervention_record": record}

    bench.SpectrumStore = store
    bench.prepare, bench.load_reader, bench.read = prepare, load_reader, read


def main() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--intervene", choices=sorted(INTERVENTIONS))
    p.add_argument("--domain")
    a, rest = p.parse_known_args()
    if "--prepared-fit" in rest:
        raise SystemExit("S1 reads score with the checkpoint's own source, not bench's sealed runtime")
    sys.argv = [sys.argv[0], *rest]
    install(a.intervene, a.domain)
    bench.main()


if __name__ == "__main__":
    main()
