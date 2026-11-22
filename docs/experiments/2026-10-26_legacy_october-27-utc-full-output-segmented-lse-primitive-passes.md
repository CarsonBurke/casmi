---
date: 2026-10-26
line: legacy
arm: october-27-utc-full-output-segmented-lse-primitive-passes
status: legacy
result: full-output segmented LSE primitive passes: median FP32 replay scatter 1091.650 ms, segments 245.240 ms (4.45x), repeated-dummy collapse 0.261248 ms (4178.6x); all nine outputs byte-identical; no model or quality claim
topics: speed, forward-model
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6504 at b2b89c7b
---
### October 27 UTC: full-output segmented LSE primitive passes; canonical opt-in backend added

MLQ 15139/12075 succeeded, 27.290 s lease/24.943 s consumer, 1.062 GB peak allocated GPU.
Median strict FP32 GPU replay: scatter 1091.650 ms; full stable segments 245.240 ms (4.45×);
guarded finite repeated-dummy collapse 0.261248 ms (4178.6×). Independent mmap/chunk review verifies
all nine full 561600×42 outputs byte-identical, finite/−inf patterns exact, zero conditional-bound
violations. Actual generated segment calls are two, not the producer's metadata-inclusive count six.
The 10× shortcut point forecast was much too low for this fixture.

Value guard 2.013 ms and CPU preparation 1.565 s are excluded from replay speed; no NN, gradient,
production or quality claim follows. Main fc17d98 adds only the opt-in general inference route;
default scatter stays, 27 CPU/math/META/private-cache tests + Ruff and native review pass. Dense
zero-length layout is a new implementation, not already covered by compact primitive timing.
Reviewed 15153 is submitted for exact all-1920-output canonical neural/layout controls, 180 s cap,
3× fixture-speed point forecast/2× gate. No results or neural admission inferred yet.
[Source, raw review, costs and exact next protocol](docs/history/forward-segmented-lse-2026-10-27.md).


