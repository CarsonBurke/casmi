---
date: 2026-12-12
line: discovery
arm: atom-apprentice
status: planned
result: unknown
topics: training-recipe, neural-ranker, inverse
code: scripts/discovery/atom_apprentice.py
scratch: data/tmp/discovery_atom_apprentice_20261212/
---

## 2026-12-12: atom-apprentice (discovery)

Search residual teacher returned no older direct study. [41773](2026-12-12_discovery_atom-mixedtriad.md) improved 23-way validation, lost on incumbent. [41812/13](2026-12-12_discovery_residual-teacher.md) produce predictions on each family using the opposite half of training, all physical matches on a fixed 128-position view. Re-train 41759 with the original 24 passes and validation NLL selection, changing only the external prior to that full K2 posterior. Even though teacher training families differ, exposure can propagate through upstream retrieval, prices and shared rival graphs. The apprentice observes independent peak draws during training but validation uses the teacher's same view. Expect smaller updates, strongest when the first reader cannot explain a peak with two cuts. Predict .857 intact .470 recovered and +.025 overall vs teacher, .25 deltas history +.003 prospective +.004 W1 +.001 H1 +.002 NP500 −.001. Unmeasured distribution shift from a single atom teacher to the v13 committee remains. Exposed-only grades.
Cost path 41754 exact plus 14 MB reading and validating signed teacher scores. Profile 96 updates and all widths. Host 6G device 23 GiB 2 CPUs 67s .007 CPU-h ~19 GPU-s ~3.3 GiB RSS vs 10s setup 2.2 anon 18.78 device and 1.1s training plus captures. Fit after profile.

41822 observed L24/32 10.46/12.64ms, 98 updates in 2.73s incl capture. 12.15s elapsed, 14.95 CPU-s, 2.91 GiB RSS 2.16 anon with 3.05 GiB file-backed at peak, reserved 18.78 GiB. Brief file reclaim during loading. 24 epochs estimated 352 GPU-s .099 CPU-h vs minimum ~289s training, 47s validation and 9s setup as 41759. 3.1 GiB RSS 6G host 22 GiB device 2 CPUs 475s. Held analysis 6G host 18 device 2 CPUs 70s ~16 GPU-s .005 CPU-h ~3.1 GiB RSS vs 9s setup and rerunning 4,411 at batch 32. Exposure 5G host 7 GiB device 2 CPUs 57s ~15 GPU-s .005 CPU-h 3 GiB RSS vs 41772 10.52 CPU-s 2.07 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 RSS vs 41773 9.45 CPU-s 1.08 anon.
