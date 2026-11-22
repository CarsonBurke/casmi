---
date: 2026-11-20
line: legacy
arm: c2-full-peak-input-inventory
status: legacy
result: pre-registration only: released c2 reader loses stored peaks in 1,953/2,750 native bags (219,172 of 1,113,449 peaks used); full-peak latent-attention graft planned, no GPU run
topics: inverse, architecture
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20585 at b2b89c7b
---
### c2 full-peak input inventory (2026-11-20)

The released c2 reader loses stored peaks in 1,953/2,750 native bags
(Enveda 948/1,000, NP 219/250, public 786/1,500). It uses 219,172 of
1,113,449 peaks across 6,759 physical scans. The initial top-64 cut is
per scan and the second cut divides 118 slots equally among ordered
scans. TRAIN has 261.21M stored peaks, 3.33× its packed inventory. The
signed 1,024-bag continuation fit has 750,373 peaks, 7.40× its quota-118
input. The corpus caps export at 512, reached by 844 eval scans. Counts
measure the available input. 22077 tests only quotas 64 and 118.

The proposed warm start preserves served c2 at step zero and adds
count-linear latent attention over all stored peaks. Relative amplitude
enters as a calibrated mark likelihood ratio. Compare against an
identical graft restricted to released input. Initial fit and paired
placement are forecast at 462–595 GPU-s including parity/profile.
The measured inventory used .699 CPU-s, .156 GiB anonymous and
.279 GiB RSS. There was no GPU run.
[Plan, predictions and gate](docs/history/c2-full-peak-plan-2026-11-20.md) ·
[Signed count receipt](docs/history/c2-full-peak-inventory-2026-11-20.json).

c2rank2's raw extent audit on the same historical bags recovers 465,548
additional clean peaks beyond the store cap. It measures 1,578,997 total
and a maximum 13,316 peaks per bag. The plan now specifies where to bind
boundary rows and distinguishes stored-peak costs from a raw replay forecast.
[Raw extent and trainer handoff](docs/history/c2-full-peak-plan-2026-11-20.md#raw-extent-and-trainer-handoff).

