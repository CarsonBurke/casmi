---
date: 2026-11-20
line: legacy
arm: tracked-placebo-wrapper-replay
status: legacy
result: wrapper replay reproduces the published scores: listed panel 145,260 keys, 140,062 bit-exact, max error 1.44e-6 nat; sibling max 1.79e-6 (snapshot) and 1.44e-6 (checkout); scorer wall 15.19 s listed, 10.79-12.34 s sibling
topics: speed, kaggle-serving, forward-model
parent: Frozen f0 tracked fread integration
moved_from: ABLATIONS.md line 14981 at b2b89c7b
---
### Tracked placebo wrapper replay

Use the wrapper merged at e14be04, the published packed spectra and registered
fragment rows. The listed panel replays 145,260 views from 21750. The sibling
panel replays 64,681 fresh views and imports 4,244 exact scores from 21750.
Compare the published scores by graph SID and corpus scan, with exact coverage
and finite values and median/max gates of .001/.006 nats. Test the sibling in
snapshot and checkout modes. Record wrapper binding, native scoring and output
publication separately.

Prediction before binding and queueing. Recover the listed plan by joining the
published physical pairs and original requests to the registered fragment index.
Expect .003 CPU-h (minimum .001), no GPU work and .60 GiB anon (minimum .12 GiB).
For the listed GPU phase expect 28–65 s scorer wall, .025 CPU-h vs .006 minimum,
3.3 GiB host anon vs .2 GiB minimum and 3.5 GiB device allocation vs 1.7 GiB
minimum. Static floor 5.69 GPU-s and observed packing about 6.9 GPU-s. For the
sibling phase expect 17–65 s per source, depending on warm guard extents, and
.018 CPU-h vs .004 minimum, 3.0 GiB anon vs .15 minimum, and up to 3.5 GiB device
vs 1.6 minimum. Static floor 2.25 GPU-s and observed packing about 3 GPU-s per
source. Lease limit 235 s for all three phases and startup variance. Each starts
from a separate scratch copy of the prepared inputs.

Binding reused the original archived controls and packed acquisition features.
It took 2.94 CPU-s and 0.58 GiB scoped anon. End-to-end replay is queued as
22029. The checkout selector is applied before the wrapper's first casmi
import. CPU preparation still resolves the pinned snapshot. The two sibling
arms carry the original peer manifest and archived acquisition tensors.

Job 22029 completed the listed panel in 15.19 s scorer wall (16.06 s through
wrapper scoring and writing), with static floor 5.67 GPU-s. The sibling stopped
during input binding because its published peer had removed scratch instance
arrays. The launch extent is now read from the peer's GPU receipt, with the
prepared array length used for legacy receipts. Reuse the completed listed
output and rerun only the two sibling GPU phases. Keep the original sibling
predictions and resource floors. Lease limit 155 s for the two replays.

The listed wrapper published exactly the original 145,260 physical keys.
Of those, 140,062 values matched bit for bit. Median absolute error was zero
and the maximum was 1.44e-6 nats. First calls took 4.83 s, capture 0.22 s and
observed host input wait 1.43 s. Native model setup took 0.67 s, acquisition
loading 0.017 s and graph setup 1.74 s. Scoped anon peaked at 2.86 GiB and
device allocation at 1.28 GiB. The 16.06 s wrapper interval begins after its
imports. The sibling retry is job 22030.

Job 22030 finished both sibling arms. Each published the same 68,925 physical
keys, computed 64,681 views and imported 4,244 bit-identical scores from the
listed peer. The peer receipt supplied the 145,260-slot extent after its
scratch instance arrays were removed. Both runs used the original 12,195-row
acquisition extent. The snapshot and checkout maximum errors against the
published sibling read were 1.79e-6 and 1.44e-6 nats, with zero medians.

| Wrapper replay | Scorer wall (s) | Wrapper interval (s) | First calls (s) | Capture (s) | Input wait (s) | Static floor (GPU-s) |
|---|---:|---:|---:|---:|---:|---:|
| Listed, snapshot | 15.19 | 16.06 | 4.83 | 0.22 | 1.43 | 5.67 |
| Sibling, snapshot | 10.79 | 13.16 | 4.72 | 0.21 | 0.63 | 2.15 |
| Sibling, checkout | 12.34 | 13.81 | 6.62 | 0.18 | 0.64 | 2.15 |

The earlier sibling scorer took 41.74 s. The retry's per-source scopes used
29.57 and 32.23 CPU-s, 3.16 and 3.01 GiB anon, and at most 1.30 GiB device.
Wrapper publication took under .016 s in all three replays. The sibling
wrapper interval includes shared reader import. First calls remain the
largest measured overhead in the sibling. These replays predate the
checkout-only reader. `gpu --profile` records the breakdown.
[Listed receipt](data/tmp/f0_placebo_wrapper_20261120/listed/scoring/gpu.json) ·
[Sibling snapshot](data/tmp/f0_placebo_wrapper_20261120/sibling-snapshot/scoring/gpu.json) ·
[Sibling checkout](data/tmp/f0_placebo_wrapper_20261120/sibling-checkout/scoring/gpu.json) ·
[Paired score checks](data/tmp/f0_placebo_wrapper_20261120/parity.json) ·
[Binding scope](data/tmp/f0_placebo_wrapper_20261120/prepare-usage.json)

