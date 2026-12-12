---
date: 2026-12-11
line: v34
arm: response-contract
status: completed
result: The checksum-only path admitted reversed scores and rejected all three correction arms on empty fragment slots. A separate frozen Direct issuer reproduced 3,499 ungraded decisions with 625 abstentions.
topics: eval-protocol, release, shortcut-leakage, forward-model
---

## Frozen Direct decisions from individual observations

[Physical correction](2026-12-11_v33_physical-correction.md) 36744 graded a frozen, fit-only correction on internal paired training owners. [V34](2026-12-11_v34_response.md) issued single-acquisition margins on the [Direct transfer](2026-12-11_v33_response-transfer.md). These are different tasks. The transfer roster is nominated from v32 and V5 Direct ranks. Equal owner counts do not imply the same slate as raw global catalogue masking. [Historical exposure](2026-12-11_discovery_historical-exposure.md) found the v13 decision layer had seen all 845 owners' labels. V13 decisions and the raw masked replay are ineligible sources here.

Test whether an independently issued receipt can guarantee that a Direct comparator consumes exactly the intended physical margins, fit recipe, acquisition roster and exposure contract. The existing transfer judge admits arbitrary checksum-paired tapes. It requires the caller to declare Forward ancestry and treats only two names as global. Of 99 empty fragment slots, 56 retained global values in the recorded transfer. Predict the metadata-only path will admit a relabelled or reversed vector and misclassify global corrections on empty slots. Require the new path to reject arbitrary producers, transplants, stale geometry, unilateral sign or calibration changes, extra arrays and partial products.

Before reading new arrays, fix one optional diagnostic per the [two-reader proposal](../ideas/2026-11-28_ideation_system.md). Average all acquisition margins inside each challenge in column order for V34 full and the shared correction from 36744. If the signs agree and are nonzero, report that sign. Otherwise abstain. There is no default policy, fitting, access to incumbent order or ancestry during issuance, or claim of calibration. Predict both abstentions and directional agreements on the 3,499 challenges. Keep the signed roster of 9,212 votes and 355,434 peaks. A separate consuming judge must use the original sign mapping and strict gate intersected with the Forward closure. Do not grade any arm here.

CPU only. Synthetic tests under cpujob 2 CPUs, 2G, 37s. Floor .5 CPU-s and .10 GiB for imports and small arrays. Expect 2–10 CPU-s (.003 CPU-h), .45 GiB anonymous. Real frozen issuance and verification using authenticated bytes only, 2 CPUs 2G 29s. Floor one sub-5 MB geometry, score and model-receipt read with vectorized means, ~.15 CPU-s .05 GiB. Predict .5–3 CPU-s (.001 CPU-h), .18 GiB anonymous. No molecular parsing, GPU, protected owners, labels or historical grades. Keep only the cited decision receipt and vote file.

### 2026-12-11 · Read and verification

36792 counted 99 empty slots among the signed 9,212 observations. Each of raw, conditional and shared was nonzero on 56 of them, just like both global Forward channels. All six learned V34 outputs were exactly zero there. This verifies the mismatch for the new physical corrections. In a synthetic reversal test 36820, the archived reader accepted an unregistered reversed score with its matching checksum, then refused the conditional array with a nonzero empty-slot margin. Identical values passed under the global Forward designation. These are interface failures, with no evidence that any reported grade used a reversed array.

The [receipt implementation](../../src/casmi/v34/receipt.py) admits two fixed issuers, [correction b35f36ad](../../data/tmp/v34_issue_physical_20261211/receipt.json) and [V34 0f1782e0](../../data/tmp/v34_finals_20261211/receipt.json). Correction denotes the inference projection of 36731's fitted parameters graded in 36744. Each raw control must reproduce the FoldA score difference in its own arithmetic. Corrected and learned scores stay bound to that issuer's exact prediction bytes and fit recipe. Receipt verification reconstructs the declared decision and compares every byte. The [separate judge adapter](../../scripts/v33/response_contract_judge.py) applies the signed incumbent mapping only after verification and forces abstention outside the strict intersection with the Forward exclusion set. All trials retain the original development scope. The contract does not certify a new raw producer, guarantee independence of historical training or establish score transfer.

36831 passed 33 CPU fixtures including all 12 explicit policies, with .43 GB peak anonymous and .44 GB resident. 36836 issued and immediately verified the optional consensus on every challenge. It gave 2,874 directional votes and 625 abstentions before any exposure filter. 36841 independently reproduced the [receipt](../../data/tmp/v34_response_contract_20261211/receipt.json) 7163a404 and [decisions](../../data/tmp/v34_response_contract_20261211/decisions.npy) e5069ab0. Each process consumed under .13 CPU-s and .038 GiB RSS, below the forecast because every large model and observed-peak tensor is represented by its upstream signed receipt. Neither ran a judge or saw labels, incumbent order or masks. The two files total 30,862 bytes. No promotion or default policy.

Reproduce the blind verification from the project root.

```sh
scripts/host/cpujob --mem 2G --threads 2 --name v34-contract-verify --time-limit 29s -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.response_contract verify --arm shared-consensus --sha256 7163a404e60b89a67dffea93df5e78579753ce9ca4a84d5aab793b0628cc9d52 data/tmp/v34_response_contract_20261211
```
