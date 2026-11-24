---
date: 2026-10-09
line: legacy
arm: glacier-eligible-checkpoint-audit-and-matched-w1-protocol
status: stopped
result: withdrawn: released GLACIER/MassSpecGym checkpoints cannot be shown free of NIST-derived data (MSG supplement documents NIST20 filtering), so no weights loaded and no compute run
topics: data-sources, forward-model
moved_from: ABLATIONS.md line 3933 at b2b89c7b
---
### GLACIER eligible-checkpoint audit and matched W1 protocol (2026-10-09)

**ID / status:** glacier_eligible_w1_20261009 / stopped before checkpoint loading or compute.
**Question:** can an eligible released GLACIER spectrum scorer improve fixed-list isomer ranking and
add evidence to W1? Comparative ordering remains unknown; no quality prediction was recorded before audit.
**Treatment / control:** proposed GLACIER versus forward-v2/readout, then paired OOF W1 control versus
W1+GLACIER. No treatment weights were downloaded or loaded; no GPU job was queued.
**Data / code / artifacts:** inspected upstream ms-pred commit
`708148c2a8eb0c32120644436fefd2fe90cd2214`; retained MSG training/fine-tuning config snapshots and
W1 selected-artifact hashes in
`research_notes/CASMI fragment scorer architecture/glacier_eval/`.
**Observation / eligibility:** the official MassSpecGym supplement, §2.2 pp.5–6, lists
`GNPS-NIST14-MATCHES.mgf` and `HMDB.mgf` as collected sources; §2.3 p.7 and Table 2 p.8
explicitly document NIST20-based quality filtering. MSG v1.5 describes nearly identical main spectra
with SMILES restandardization, not source removal or undoing this selection. The inspected GLACIER
MSG config declares `msg/labels.tsv` with no documented source-exclusion manifest. No released
checkpoint-specific clearance was established. Counts surviving in a particular weight file are unknown.
**Evaluation / selection:** protocol is recorded in
[glacier_evaluation.md](research_notes/CASMI%20fragment%20scorer%20architecture/glacier_evaluation.md):
fixed W1 lists, matched top1/MRR/RR@25, NP/PUB C2/C3 strata, all-query failure accounting, nested OOF
learned fusion and paired mixture sensitivity. Candidate artifacts were identified but query IDs,
acquisitions and full pool content hashes were not frozen because scoring did not pass eligibility.
**Decision:** not adopted; released MSG checkpoint comparison cannot proceed under AGENTS data rules.
A fresh GLACIER architecture trained with competition-only acquisitions, freshly generated MAGMa
labels, PubChem decoys and mirrored-identity holdouts is feasible in principle; runtime and quality are
unmeasured. No large training was launched. mlq's effective limit was one, occupied by job 12451.
**Dated correction:** `docs/history/external_data_sources.md`'s “NIST was not used” and “OK-ish” MSG-weight
statements do not clear strict project provenance. Preserve their historical wording, but the official
supplement supplies contrary curation evidence. The historical prohibition on using MSG weights is
supported by this audit; it is not just a licensing claim. No source-record surviving-count claim is made.
**Existing-corpus mapping:** `casmi.data.corpus` reads competition `train.parquet`; source/script search
found no external MSG ingestion, and corpus `lib` labels contain no MSG entry. This is not a full
upstream mirror audit. Competition data is expressly permitted; no corpus change was made.
**Sources:** [official supplement](https://proceedings.neurips.cc/paper_files/paper/2024/file/c6c31413d5c53b7d1c343c1498734b0f-Supplemental-Datasets_and_Benchmarks_Track.pdf),
[MSG v1.5 card](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/README.md),
[GLACIER config](https://github.com/coleygroup/ms-pred/blob/708148c2a8eb0c32120644436fefd2fe90cd2214/configs/glacier/joint_train_msg.yaml).

