---
date: 2026-11-25
line: iso-rag
arm: v4-counted-donor-plan
status: completed
result: "CPU 26115 sealed 0 missing counts across both Omni V4 S2 fit epochs and native S3 fit/val, with 0 inherited validation key overlap and exact R4/R25 Flash receipt checks."
topics: shortcut-leakage, eval-protocol
---

## 2026-11-25

The default Stage 3 S2 co-training schedule lacks 7,031,178 and 7,043,566
unique counts in its two fit epochs and 200,890 in development against
the V4 joint edge archive. The V4 role audit identifies two signed native
ordinary epochs that already address that archive. Reuse the original
members, acquisitions, candidate identities and deletion flags. Exclude
the matched-donor lane, partition by the inherited Stage 3 formula-group
split, and refit only the batch geometry. Both widths must consume this
same schedule and 9,576 fixed updates. The internal validation stream
inherits the V4 native deletion mix and backbone exposure. The signed
358/358 selection and calibration lanes remain the outer decision sets.
[Default geometry](2026-11-25_iso-rag_v4-preflight-donor-completeness.md)
[V4 archives and role audit](2026-11-25_omni-np_v4-two-stage.md)

Predict zero missing counts on all two S2 epochs and development and on
both strict S3 splits, zero carried V4 embargo scans, disjoint inherited
fit and development formula/scan/truth-key roles, and acceptance by the
native trainer's receipt checks for R4 and R25 Flash. This is a geometry
and isolation check. Changing the S2 schedule changes the co-training
distribution relative to the legacy recipe.

Reserve four CPU threads and 7 GiB under cpujob. Estimate 120 CPU-s and
4 GiB anon peak, with analytic minimum about 48 CPU-s to verify the
37 MB signed plan, map the two native epochs, resolve about 13 million
physical S2 occurrences against the 186 MB counts, and build and check
the two native S3 splits once. The live arrays need roughly 2 GiB
resident at their largest join. No GPU work or new edge counting.

### CPU 26108 and correction

The first exact job stopped at the native drawing assertion after 8 s,
with 1.47 GB peak anon. The assertion compared the ranked truth
against the canonical likelihood row. Native `Groups` stores the
owner's ranked truth in `list_row`, which can differ from `row`.
Use the ranked drawing while preserving all signed column checks and
all owner checks. The regression fixture now gives the two drawings
different physical rows. Reuse the original job bounds and prediction
for the corrected read.

CPU 26112 passed the ranked column remapping and stopped as the
native loader resolved the raw peak store to the isolated Git worktree.
It ran 8 s at 1.43 GB peak anon. Pass the shared raw spectrum path
explicitly to both Stage 3 loader calls and bind its peak offsets.
The coverage prediction and compute bounds remain unchanged.

### Cross-lane key closure

CPU 26113 passed the remapping and native S3 geometry load, then
stopped on an inherited selection key among the S2 rivals. It ran
13 s at 2.31 GB peak anon. The independent split review found 487
S3 fit candidate rows spanning 78 additional inherited S2 owner
keys, plus 3,032 R25 fit donor slots carrying inherited S2 keys.

Exclude whole S2 units carrying held rivals, remove held keys from
S3 candidate selection before capping its widths, and zero the
corresponding physical fit donor slots at R4 and R25. Check the
projected four-slot prefix, the strict native row binding and the
same six blocked bag IDs. Bind the terminal V4 backbone and both
projected Flash manifests in the runtime receipt. Predict all
remaining physical counts are already present and both sidecars
open against the shared plan. Estimate 150 CPU-s (minimum 60),
4 GiB anon (minimum 2), four threads, 7 GiB cap and no GPU. The
additional work is one sparse projection and checksum pass over
the two existing Flash fit packs.

### Sealed CPU result

Job 26115 verified zero missing counts on all batches of each lane.

| Lane | Groups or bags | Batches | Candidate–scan pairs |
| --- | ---: | ---: | ---: |
| S2 fit epoch 0 | 19,423 units | 9,767 | 5,909,585 |
| S2 fit epoch 1 | 19,422 units | 9,767 | 5,917,452 |
| S2 development | 567 units in 500 groups | 285 | 175,966 |
| S3 fit | 20,154 bags | 5,070 | 2,254,386 |
| S3 development | 498 bags | 127 | 54,487 |

The two S2 fit epochs lose 971 and 972 indivisible units carrying
inherited validation rivals. The S3 fit loader removes inherited
truth keys before choosing candidates. The two Flash fit views
withhold the same 571 aligned slots, and R25 withholds 2,618 more
tail slots. The matcher preserved the four-slot Flash and literal
identity prefix across both widths. The shared plan contains no
inherited validation key in its fit roles, no shared physical fit
and development scan, and zero acquisitions under the V4 copy
embargo. The two width-specific manifests open and pass the
native trainer's binding. They retain the same six embargoed fit
bag IDs. The registered isotope budget is 32, with observed stored
width 16 in each edge archive.

The exact 9,576-update plan uses the terminal Omni V4 EMA at 15,528
steps. The native S2 validation uses the source deletion policy and
owners already seen by the frozen backbone. It remains diagnostic.
Official selection and calibration use the independent outer lanes.
The original 24 Flash sidecars remain the source and eval packs.
Training uses the R4 and R25 fit views under the counted-plan
directory.

The job took 22.64 CPU-s, with 2.28 GiB peak anon and 5.96 GiB
inclusive. Reuse and mmap projection kept actual CPU usage below
the preregistered estimate. No additional GPU edge counting ran.

[Shared signed receipt](../../data/tmp/iso_rag_20261125/v4-counted-donor-plan/layout.json)
[Flash feature protocol](2026-11-25_iso-rag_v4-flash-analog-readout.md)

CPU 26118 passed 46 focused loader, fixed-step, library and
projection tests. The experiment index and records check passed.
