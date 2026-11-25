---
date: 2026-11-24
line: omni-np
arm: v2-diagnosis
status: completed
result: "H1 heavy/minor total drops −.0443 even as likelihood rises +.0179; light/minor gain tracks likelihood and light protonated or deprotonated gain tracks readout. Heavy/minor scans were 4.72% of sealed V1 draws."
topics: omni, np-chemistry, instrument-shift, spectrum-density, eval-protocol
---

## 2026-11-24 · Why the sealed fit transfers differently

The first fit combined fresh weights, six passes, changed source exposure, mostly single-scan bags and shared calibration. W1 fell in both channels inside formula. NP500 sparse and larger bags fell similarly. H1 gained despite 151/154 bags holding at least three scans, with a negative heavy slice. Separate training-budget evidence from acquisition and chemistry support. [V1 fit](2026-11-24_omni-np_joint-fit.md) · [V1 matched reads](2026-11-24_omni-np_fixed-panels.md) · [H1 acquisition analysis](2026-11-24_lead_h1-e2e-bet-a-falsifier.md)

**Prediction before CPU audit.** Reuse the signed v1 plan's physical draws and the archived H1 native channels. Heavy × minor-adduct training support will be much lower than inspecting either marginal suggests, while some less-supported H1 cells will still improve because support is a joint distribution. Expect the H1 lift mainly among light protonated/deprotonated bags with three or more scans. Diagnose whether the gain survives restricting to truth formula and compare distinct likelihood and spectral readout channels. Report availability among signed acquisitions separately from actual updates, distributions by source, and comparable W1 and NP500 bag-size deltas. Training loss trends and group contrasts can guide a controlled continuation, but neither identifies a budget effect. One indexed 888k-scan join and projections of 629k true draws, 76.6k H1 score rows and existing receipts. Forecast .006–.018 CPU-h, minimum .003 CPU-h, zero GPU, 1.7 GiB peak anon (minimum .7), 4 GiB cap, two slots.

### 2026-11-24 · Saved-channel and signed-support result

CPU `25311` reproduced the matched H1 point gain (+.02849 full, +.01927 truth formula). In heavy/minor cases (n=34), total fell −.04432 and truth-formula total fell −.04562 despite likelihood gaining +.01794 in both populations. Readout lost −.02430 full and −.02698 within formula. The light/minor gain (+.05856, n=41) tracked likelihood (+.04827), while light protonated/deprotonated (+.04980, n=64) tracked readout (+.04943). Heavy protonated/deprotonated gained +.02043 (n=15). H1 heavy/minor ions are 34/154 queries; heavy/minor scans were 29,735/629,341 fit draws (4.72%), of which 9,708 were public NP (1.54%). These denominators describe query bags and training spectra respectively. The sealed positive bank supplies 65,453 heavy public spectra across 7,779 owners, including 38,188 across 1,502 public NP owners. An independent inventory found only 29 heavy public NP owners with a same-formula public peer that both have three scans of one common minor ion, before pair caps. The H1 heavy result therefore motivates readout and coverage work beyond global adduct weighting. CPU used 1.22 in-scope CPU-s, 1.29 GiB peak anon and 1.68 GiB with cache. [Signed diagnostic](../../data/tmp/omni_np_v2_20261124/diagnosis.json)

W1's e180 loss contributes about 60% of its overall decline. The 110 NP bags with three or more scans fell .32873→.27386, while NP500 lost .02270 and .02328 in its one-to-two and larger bags. H1's gains are mainly in its larger bags. This pattern supports testing multiscan exposure under a matched continuation while disfavoring a universal scan-count explanation. The late CE decline shows continued train-set progress, with no independent evidence for a training-budget effect yet.
