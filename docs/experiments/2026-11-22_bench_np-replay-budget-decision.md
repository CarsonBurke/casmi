---
date: 2026-11-22
line: bench
arm: np-replay-budget-decision
status: unknown
result: unknown
parent: 2026-11-21 · Clean NP replay admission and channel retention
---
### NP replay budget decision

Pricing job 22643 ran the selected guard-clean forward checkpoint
on 128 signed development bags with 500 blind clean-inverse-ranked
candidates per query. This is a workload proxy for the future
guided shortlist. It scores 303,000 acquisitions across 98
native blocks, all 64,000 drawings supported. The full native
pass took 62.35 scored s and 73.14 leased GPU-s. Pack CPU was
192.63 s at 1.03 GiB peak anon, writing 8.64 GB of native blocks.
A sorted projection of the selected MolStore records made the
compact pack feasible after the unrestricted native pack stalled
on initial random reads. Two retained physical blocks gave
57.9k acquisitions/s of resident forward and transfer service
in job 22627, at 72.28 leased GPU-s including setup. Full staged
service is about 4.86k acquisitions/s including its export path.

The signed full-panel base pool already supplies 5,281,283
candidate–scan pairs at a 500-drawing shortlist cap. The
ceiling with guided additions is 5,336,000. Scaling the staged
forward pilot gives 18.11–18.30 GPU-min. At the fastest observed
exclusive base-inverse part rate and existing schedule, the
subtotal is 51.52–51.71 GPU-min. Across the two base pilot
rates it reaches 65.84. Eight exclusive base leases sharing
restoration would lower the optimistic subtotal to 46.08–46.27
GPU-min. These projections exclude guided inverse and the
donor-trained peak readout. The pricing proxy does not read
rank quality or establish the rate on the final guided shortlist.

The measured-price projection exceeds the 45 GPU-min replay
authorization. No full replay jobs were submitted. The donor
CPU trainer and its publication stage are independently scoped.
[Signed admission calculation](data/tmp/bench_20261120/refit/whole-source-v2/np-series/forward-price/admission.json) ·
[Full native timing and pack](data/tmp/bench_20261120/refit/whole-source-v2/np-series/forward-price/read-usage.json)

