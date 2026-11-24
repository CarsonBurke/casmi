---
date: 2026-11-23
line: inverse2
arm: inverse-editft
status: running
result: unknown
topics: inverse, generation, training-recipe, shortcut-leakage
parent: 2026-11-23: the inverse encoder yardstick (inverse2, `docs/experiments/2026-11-23_inverse2_inverse-yardstick.md`)
---

## 2026-11-23: edit fine-tunes of S1-P (inverse2, agent editft3), registered before any run

### Why
On the yardstick's 274 inner rounds at depth >= 2, S1-P's spectral edit score b_edit_pmi reaches recall@1% .058
(probe seed 1: .080), well under the no-spectrum prior (.255) and the noisy-.3 bar (.883). The probe is fit on S1-P's
frozen spectrum embedding. A beam round ranks a parent's one-switch products against one another. S1-P never trained
against such a contrast: its 15 negatives a spectrum are other database structures of the formula. Two cheap
interventions on the encoder, each against a control fine-tune on the same budget:
- **switch** (arm A): hard negatives one 2-switch (`casmi.generate.switch`, the beam's own move) from each training
  truth.
- **bits** (arm B): an auxiliary head on the spectrum embedding predicting the truth's switch-fingerprint bits.

Searched first: `records find` "hard negative", "edit neighbour", "one-edit", "switch", "auxiliary", "bit head".
Related but not this: librival's hard-isomer decoys, the legacy hard-negative C2, temporal one-edit reach, item-2's
list-table masks. Nothing measures edit-neighbour negatives or a bit head on the inverse encoder.

### Design
Recipe (`scripts/inverse2/editft/configs.py`). Every arm is S1-P's config continued from S1-P's best.pt (the EMA at
step 5,730) for 955 steps (one epoch). Rates are 4x S1-P's final rates (lr 1e-4, muon_lr 1e-3), constant after a
0.03-epoch warmup. EMA runs over half an epoch, with one evaluation at the end, seed 0, and no epoch selection (none
under init_model). This is S2-ft's "ema-x4" recipe. Each arm is read at its final EMA. best.pt holds whichever of
raw and EMA scored higher on validation, which can differ by arm, so the EMA is exported from last.pt with
`scripts/inverse2/ema_checkpoint.py`. table.json must show `encoder.weights == "ema"` for every arm.
- **control**: no change. **control-seed1**: the control under training seed 1 (batch order and dropout). It sets
  the training-noise floor, which the two probe seeds can't measure.
- **switch**: `switch_decoys=4`. Four of the 15 same-formula decoy slots are drawn uniformly from the truth's
  switch decoys, after the hard ones and before the ordinary ones; the total stays 15. The table is
  `data/decoys/switch1` (`casmi.data.switch_decoys`, CPU, once). Each S1-P training structure gets 6 of its distinct
  one-switch products, drawn uniformly, distinct under the metric key, with its own key (tautomers) dropped. The
  switch preserves formula and valence, so every row has its owner's formula.
- **bits**: `aux_bits=<npz>`, `aux_weight=10`. A head (512 -> 1024 -> 2048, GELU; the probe's shape) on the normalized
  spectrum embedding predicts the 2,048 `fingerprint` bits of each counted spectrum's structure, scored by mean BCE.
  The output weights start at zero and the bias at the bit log-odds, so the encoder's first gradient is zero and the
  head starts at the prior (BCE .0785). Weight 10 puts the head's loss at about .8, beside a retrieval loss of
  about 1. The head has its own Muon/AdamW on the shared schedule. It lives outside the model, so it is not in the
  EMA or the read, and it is saved in last.pt only. The targets are precomputed in the same CPU pass.

Code: `src/casmi/inverse/train.py` (the SWITCH source, the slot draw, the null-key hash, BitHead wiring),
`src/casmi/inverse/objectives.py` (BitHead), `src/casmi/data/switch_decoys.py`, `scripts/inverse2/editft/`. Tests:
`tests/test_switch_decoys.py`, and four tests in `tests/test_inverse.py`: switch slot draw, unchanged plan when
off, the null-key hash, BitHead lookup/prior/loss, the wrapper's counted mask.

### Size: why one epoch
The lead asked for the shortest run that can decide.
- **Switch arm.** One epoch of 955 steps shows every training truth once as a positive, with 4 of its 6 switch
  neighbours as negatives. The visits are uniform without replacement, so each truth's neighbourhood has been seen
  about .7 times. The direct effect should be largest on the inverse's own round columns.
- **Bits arm.** The probe it imitates fits to AUC .82 in under 60 s on 118k structures. The head sees all 245k
  structures' bits once in an epoch. From a zero output it reaches the probe's regime in a few hundred steps.
- **Precedent.** S2-ft's fine-tunes at this rate moved np113 by more than .02 in 1,000 steps (S2-ft records).
- **What would argue for more.** The yardstick's b_edit_pmi barely separates whole trainings: S1-P .058, S1-A .047,
  f844f216 .051. So one epoch may well be null for the switch arm. A null at one epoch is registered as such. A
  second epoch, run fresh for that arm and a control, is registered only if inv/joint moved by >= +.03.
- **No intermediate read.** The trainer writes no step-indexed EMA, so reading an earlier checkpoint would need new
  checkpoint code. At about 4.5 min per arm, the full arm costs little more than the early read would save.
- **No concurrency.** The arms run one after another. At S1's measured VRAM peak x 1.25 (about 19 GiB), two don't
  fit on the 32 GB card.

### Leakage
- **Builder exclusions.** By the grammar's `wl_hash`, the builder excludes the 688 z truths, every one-switch
  neighbour of each, and the 684,676 round candidates. It also drops any product whose metric key is that of a z
  truth, any drawing of a z truth's neighbours, or a round candidate. This catches tautomers of the neighbours too,
  a gap the red-team found. Keys are gated both ways through `keys_sharing`: products against corpus, z-truth and
  candidate SMILES; candidates against products. That catches drawings and tautomers that the graph hash misses.
- **Bit targets.** Owners that are themselves excluded get no bit target: a z neighbour or a round candidate.
- **Veto.** `scripts/inverse2/editft/switch_masks.py` runs bench's `negative_masks` with no owner scope on the
  switch table, under novel-z's protected population (a superset of S1-P's). The checks are protected metric key
  through the skeleton gate (lists_masks' three runs), Zenodo confirmation formula, and held Murcko scaffold. The
  arm manifest is S1-P's negative-identity.json with a `switch` source added, so it contains S1-P's
  (`exclusion_shortfall`).
- **Trainer.** The trainer also masks every owned row by the held-out keys (MoleculeData).
- **Control and bits manifest.** Both use S1-P's manifest unchanged.
- **Yardstick leakage check.** It must pass for every arm (table.json `leakage`: no z truth trained, in
  validation, or decoy-eligible). Every arm trains S1-P's split, so it reads as S1-P's.
- **Probe split.** The yardstick's probe trains on S1-P's split (its training structures minus every z truth's
  ik14). For fine-tunes of S1-P on S1-P's split, that is the right split: the probe's structures are the encoder's
  training structures for all three arms alike.
- **Arm A caveat.** S1-P trains with `hard=0`, so the switch slots are arm A's only hard negatives. They replace 4
  of the 15 ordinary same-formula decoys. A gain is "harder negatives" and "one-edit negatives" together; a
  `hard=4` arm on the existing hard table would separate the two. That arm is not run: its owned rows would add
  about 16 GB of VRAM. Arm A's direct test is the inverse's own round columns (inv/joint), at depth 1 as well as at
  inner depth >= 2.
- **Arm B caveat.** Arm B's head trains on the target the probe reads, namely switch bits of training structures,
  including the probe's training structures. A gain on b_edit_pmi is therefore partly by construction. It is
  evidence only if it transfers to the z truths, which neither the head nor the probe saw. The S1 read (np113,
  e517) is the check that the embedding's retrieval did not pay for it. The probe's holdout AUC
  (`auc_mean.probe_holdout`) is in-sample for arm B, so only the eval-truth, never-trained and round metrics compare
  across arms. Two more details of the bits arm:
  - The head is built under a forked RNG, so the arm's dropout stream is the control's.
  - The trainer refuses an npz that covers less than 95% of the training structures' keys, and logs the share it
    covers.

### Pricing (predicted before the runs)
| stage | where | wall | peak | note |
|---|---|---|---|---|
| neighbours + bits (`casmi.data.switch_decoys`) | cpujob 4 threads | 8-14 min | 5 GB host | profiled on 400 owners: draw 4.8 ms/owner, keys_sharing .3 ms/row warm (the candidates' skeletons now in the shared store), key_duplicates .04 ms/row; fp + graphs ~.4 ms/row |
| veto emit / list_keys / keys | cpujob 4 threads | 3 + 3 + 6 min | 3-5 GB | ~1.5M rows, most absent from the literal cache |
| inverse store per arm | cpujob 4 threads | 1-5 min | 6 GB | switch part new; control/bits parts likely S1-P's (cache hit) |
| train, per arm (4 runs) | gpuscope | ~4.5 min (174 s steps + compile + 2 evals) | VRAM: control/bits ~15.4 GiB (S1), switch ~20 GiB (+~1.5M rows x 3.3 KB) | host ~7.6 GB (S1-P's job 23088) |
| yardstick, 4 checkpoints x 2 probe seeds | gpuscope | ~55 s GPU each | 8.2 GiB declared | + trainset on CPU |
| S1 read, 4 checkpoints, one job | gpuscope | ~14 min (4 x 206 s) | as S1 read | |

- GPU-s per arm: about 270 training + 110 yardstick + 210 S1 read, so about 590 GPU-s.
- Analytic minimum: the step budget at the trainer's measured S1-P throughput, 955 / 5.5 steps/s = 174 s per arm. Startup and evaluations add about 25% over that.
- Each training lease should be at least 70% busy, because the step is one CUDA graph replay with the collator on
  the device. The busy share is quoted from rss.py.
- VRAM is declared at the measured S1 peak x 1.25. The switch part's size is measured after the store build, then
  added.

### Predictions (inner rounds at depth >= 2; arm minus control, mean over probe seeds 0 and 1)
One epoch, so smaller than a longer run would give.

| quantity | switch | bits |
|---|---|---|
| b_edit_pmi recall@1% | +.005, P(>= +.03) = .2, P(<= -.03) = .1 | +.02, P(>= +.03) = .35, P(<= -.03) = .1 |
| b_edit_pmi mean percentile | +.005, P(> 0) = .6 | +.01, P(> 0) = .65 |
| inv_mean_own recall@1% | +.02, P(>= +.02) = .45 | 0, P(abs < .02) = .7 |
| joint_mean_own recall@1% | +.015, P(>= +.02) = .4 | 0, P(abs < .02) = .7 |
| np113 own mean RR | -.005, P(<= -.02) = .2 | -.005, P(<= -.02) = .15 |
| e517 own mean RR | -.005, P(<= -.02) = .15 | -.003, P(<= -.02) = .1 |

- control-seed1 against the control: b_edit_pmi within ±.02, np113 within ±.01. P = .7.
- The control against S1-P itself: b_edit_pmi within ±.02. np113 and e517 within ±.01. P = .75.
- Why the switch arm is favored on inv/joint: it trains the molecule tower directly to place one-edit neighbours
  below the truth.
- Why the bits arm is favored on the probe read: it trains the spectrum embedding toward the same bits.

### Decision rule (written before the read)
Per arm, against the control, with the probe seeds paired:
- Δ = arm minus control on b_edit_pmi recall@1%. It is the mean over probe seeds 0 and 1, with a 95% bootstrap
  interval over the 274 rounds.
- The per-seed noise is about ±.02, so the seed-mean noise is about ±.014.

1. **Edit gain.** Δ >= +.03 and Δ >= |control-seed1 minus control| on the same read. The interval excludes 0, both seeds' differences are positive, and the
   mean-percentile difference is >= 0.
2. **No retrieval cost.** np113 own and e517 own mean RR are each >= -.01 against the control (paired).
3. **Leakage passes** for the arm and the control.

Verdicts:
- **Adopt:** rules 1-3 hold. The change goes to the next S1 recipe as a full-length arm.
- **Null at this budget:** -.03 < Δ < +.03. It is not pursued at this size. A longer or stronger arm is
  registered only if inv/joint moved by >= +.03.
- **Reject:** Δ <= -.03, or rule 2 fails with Δ < +.05. If Δ >= +.05 and rule 2 fails, the trade is reported and
  the lead decides.
- **Bits arm:** a gain counts only together with no retrieval cost, because of the caveat above.

### Addendum before any arm ran (lead, via inverse2)
- **Noise bar.** Each arm's b_edit_pmi gain over the control is compared with the larger of two noise estimates:
  the probe-seed noise (±.02) and the training-noise gap |control - control-seed1| on the same read.
  - Rule 1's +.03 floor is stricter than ±.02, and it already takes that maximum (`read.py`, `verdict`).
  - The report quotes both noise estimates next to each Δ.
- **Board framing (calibration from genrank).** On dev, the never-listed truths one switch from a reachable seed
  are worth at most .022 of the board. The dev-to-board gap is a population deficit that dev can't see.
  - Each b_edit_pmi gain is reported as its share of that .022 ceiling, never as a board gain.
  - The scaling is crude. On the inner depth >= 2 rounds, a recall@1% gain of Δ against the bar's .883 lifts at
    most Δ / .883 of the reachable mass, so it is worth at most .022 x Δ / .883 of the board.
- **Priority.** At the lead's OK, the arms run at priority 3, behind the build, which holds the protected drain.
- About 23% of hidden queries score 0 because their truth is never listed, per genrank's board fit. Encoder gains
  can therefore only reach the listed-truth part. This is context next to the .022 ceiling and doesn't change the
  rule.

### Changes to placement and declarations after the control ran (before any other arm trained)
These change resources only. Every arm's config, steps, seeds and the read are as registered.
- **VRAM is declared at the card's ceiling, not at the peak x 1.25.**
  - The control (mlq 24528) peaked at 24.2 GiB as nvidia-smi counts it. That is 8.24 GiB of molecule store on the
    device plus the step. The pricing's 15.4 GiB was wrong.
  - Peak x 1.25 is 30 GiB. mlq reports that the card gives 24.8-25.0 GiB beside the display, so any declaration
    above that never runs.
  - control-seed1 and bits are therefore declared at 24.5 GiB and run alone on the card. S1-P's own runs were
    declared the same way, at 23-23.5 GiB against a 22.4 GiB peak.
- **The switch arm's molecule store is on the host** (`molecules_on_host: true`).
  - On the device, the switch part's 3.6 GiB would take the step to about 27.8 GiB, past the card.
  - On the host the collator gathers the same values in the same order, so batches are byte-for-byte the same
    (casmi.inverse.collate).
  - The parts (about 12.1 GiB: owner .8, formula decoys 7.5, hard/mined .1, switch 3.6) must stay in the page
    cache. Otherwise each gather becomes random 4 KiB reads at 2-10 s a batch (the wsd record's molhost probe).
  - The job therefore declares 18 GiB host and 20 GiB VRAM (about 16 x 1.25), and reads the parts sequentially
    into its own cgroup's page cache before training.
- **Yardstick leases.**
  - The control's yardstick lease (mlq 24547) was 7.7% busy and took 401 s. It ran without `CASMI_CACHE_ROOT`, so
    it featurised the round candidates on two CPUs. That cost about 170 s of the first seed's 232 s scoring.
  - It peaked at 23.2 GiB of VRAM (torch reserved 22.6), against the yardstick record's 6.57 GiB.
  - From here, one lease scores every remaining arm with the featcache. The control is rerun in that same lease.
    Its first-lease outputs are kept beside it (`yard/control-nofc-s*`) and compared, as a check that
    featurisation does not change the read.

### State at suspend (2026-11-24, about 00:00)
**Jobs.** None of this experiment's jobs is queued or running, so no time limit can trip across the suspend.
- 24528, the control's training: done (291 s, busy 60%).
- 24547, the control's yardstick: done (401 s, busy 7.7%, run without the featcache).
- Failed on their 15-min limits during host-wide memory-pressure storms (PSI memory "some" 60-96%, from processes
  outside mlq):
  - 24573, control-seed1, store on the device: GPU 2.6% busy;
  - 24572, switch, store in the page cache: GPU 5.4% busy, killed before any step finished.
- Cancelled before start:
  - 24541-24543: over-declared VRAM, so they could never run;
  - 24569/24570, 24584/24585: charged 25.8 GiB VRAM from mlq's learned peak, more than the card's 24.9;
  - 24574 (bits): stalled in the storm;
  - 24604/24605: switched to the resident store;
  - 24613: the test cpujob.
- No arm except the control has a result.

**Code since the last record entry, uncommitted until this commit.**
- `InverseTrainConfig.molecules_resident` with `MoleculeStore(resident=True)`: with molecules_on_host, the parts'
  values are copied into the process's anon memory. A GPU scope has MemorySwapMax=0, so reclaim cannot evict them.
- The batches are byte-for-byte the same.
- tests/test_inverse_collate.py's byte-for-byte collate test now has a `resident` case. It has NOT been run yet:
  pytest timed out in the storm, and its cpujob was cancelled at suspend.
- configs.py puts control-seed1, switch and bits on HOST = molecules_on_host + molecules_resident. The control ran
  on the device, and the batches are the same either way.
- The configs in data/tmp/inverse_editft_20261123/configs/ are regenerated: control is unchanged; the other three
  only gained the placement fields.

**Next steps, in order.**
1. Wait for calm: `cat /proc/pressure/memory`, "some" avg60 below about 10.
2. Run the tests: `scripts/host/cpujob --mem 4G --threads 2 --name inverse2-editft-tests -- .venv/bin/python -m
   pytest -q tests/test_inverse_collate.py -k "molecules_on_host or molecule_store"`.
3. Train the three arms back to back at priority 3. Use one snapshot for all three (pass the first submit's
   `--snapshot HASH` to the rest), with the same declarations, from .worktrees/inverse-editft:

       S=/home/marvin/Documents/repositories/casmi/data/tmp/inverse_editft_20261123
       P=/home/marvin/Documents/repositories/casmi/.venv/bin/python
       $P scripts/omni/snap_submit.py editft-control-seed1 15m --memory-max 16G --vram 20 --line inverse2 --priority 3 -- python -m casmi.inverse.train --config $S/configs/control-seed1.json
       $P scripts/omni/snap_submit.py editft-bits 15m --memory-max 16G --vram 20 --line inverse2 --priority 3 --snapshot HASH -- python -m casmi.inverse.train --config $S/configs/bits.json
       $P scripts/omni/snap_submit.py editft-switch 15m --memory-max 18G --vram 20 --line inverse2 --priority 3 --snapshot HASH -- python -m casmi.inverse.train --config $S/configs/switch.json

   - Host: anon about 4.4 GiB, plus 8.24 GiB of resident values (11.7 GiB for switch). That is x1.25 for the
     first two. Switch is capped by the 18 GiB GPU slice (MemoryHigh 17.1 against about 16.1 needed).
   - VRAM: 15.8 GiB measured on the host placement (24572), x1.25.
   - If a job is killed across a suspend, resubmit it unchanged (same config, snapshot and declarations).
4. Per arm, after it trains: `cpujob ... -- bash scripts/inverse2/editft/prepare_read.sh ARM $S`, which writes
   the ema-final.pt export and the trainset.
5. Run the yardstick for all arms in one GPU lease, the control rerun included: `bash
   scripts/inverse2/editft/yard.sh $S control control-seed1 switch bits`. It sets CASMI_CACHE_ROOT to the
   featcache. Declare VRAM from 24547's 23.2 GiB peak or less: the featcache may lower it, so check.
   - Before the control rerun, $S/yard/control-s{0,1} were moved to control-nofc-s{0,1}, and train-structures was
     copied into the new dirs.
   - Compare the rerun's rounds.parquet against the old one.
6. Run the S1 read in one lease: `python scripts/inverse2/s1read/run.py $S/s1read control=... control-seed1=...
   switch=... bits=...`, using runs/inverse/inverse2-editft-ARM/ema-final.pt.
7. Run `python scripts/inverse2/editft/read.py $S/yard $S/s1read $S/read.json`, append the results here, and
   quote busy shares from `scripts/host/gpulog busy JOB...`.

**Placement across arms (lead-approved plan, via inverse2).**
- The control (24528) trained with its molecule store on the device. control-seed1, switch and bits train with
  `molecules_resident` (16G host for control-seed1 and bits, 18G for switch, VRAM 20), each alone, back to back,
  on one snapshot. Page-cache placement is not used.
- The two placements write byte-identical batches. The parity test is tests/test_inverse_collate.py::
  test_molecules_on_host_collate_the_device_stores_batches_byte_for_byte, whose `resident` cases compare a resident
  host store's batches with the device store's byte for byte. It passed on 2026-11-24 (mlq 24641, cpujob, TRITON_INTERPRET=1:
  20 passed, the 6 `resident` cases among them; without the interpreter the byte-for-byte cases skip). The resident
  cases reuse the mapped cases' seeds, so their batches overflow the graph rows as the test requires.
