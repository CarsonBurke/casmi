---
date: 2026-12-12
line: discovery
arm: ion-acquisition
status: running
result: unknown
topics: inverse, architecture, neural-ranker
code: src/casmi/inverse/ion_acquisition.py, tests/test_ion_acquisition.py
---

## 2026-12-12: Condition the atom reader on visible scan relationships

Searches for scan identity, acquisition, 40362, 40519, 41652 found [recurrence](2026-12-12_discovery_recurrence-contrast.md), [censoring](2026-12-12_discovery_recurrence-censor.md), [weak ions](2026-12-12_discovery_atom-weak.md), [conditioned training](2026-12-12_discovery_atom-censor.md) and [hazard](2026-12-12_discovery_acquisition-hazard-grade.md). Weak physical matches improved prospective contribution .00442, W1 .00038 at .25 scaling. Recurrence of omitted peaks at shifted locations yielded near-zero RR against quality and displacement gave asymmetric eligibility. Preserve every signed quadrature point and derive relationships among visible measurements only. [Idea](../ideas/ion-acquisition.md). Existing context already exposes each selected scan's mean positive collision energy over six entries, range and missingness. It does not mark which points share that exact scan.

Adapter parity read only. Match every existing tensor on integer views and on exactly replayed randomized tensor views of atom_strict, including wrapped intervals and concealed energy. Distinct sampled peak addresses are counted once within a scan. Local run IDs have no library, owner or scan address meaning. Derive per-scan relative energy, exposure, strength and duplicate correction, and recurrence at another scan within max(2 mDa, 10 ppm) for products of like polarity and max(4 mDa, 15 ppm) for positive losses. Count distinct physical peaks in window, allowing several per matching scan. Require that changing a censored point cannot influence an active feature and that inactive rows are zero. Concealing energy must erase all energy-dependent outputs. Check direct CPU implementation against interpreted fused kernel on ties, masks, singletons, polarity and neutral complements. Predict exact parity for all prior fields and active censor invariance to float32 tolerance. This read cannot establish model gain. Training, GPU validation and evaluation are separate. No new persistent measurement copy.

CPU fixtures and offline kernel compilation, 1 CPU 3 GiB cap 43s, .002–.006 CPU-h, 1.3 GiB RSS against Python, PyTorch and Numba import floor .6 GiB and first quadrature JIT plus static compiler overhead about 5 CPU-s. Any interpreter control invokes no GPU. Fixed 128-point GPU operator processes 16,384 possible within-owner pairs without a global pair tensor, ~8 KiB output per owner (plus two 128-long identity arrays). No GPU allocation or launch in this experiment.
