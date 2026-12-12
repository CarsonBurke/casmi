---
date: 2026-12-11
line: v33
arm: release-gates
status: completed
topics: release, checkpoints-ema, shortcut-leakage
result: 35964 last.pt rejected at epoch 5 step 3350 on all three model gates. Zero staged files. 79 CPU checks passed including the permissive-swap bypass.
---

## Release eligibility under relaxed trainer limits

[Arm A](2026-12-11_v33_joint-forward-pairformer-factorial.md) 35964 produced a diagnostic final EMA. At f4d1add29 staging replays the trainer's verdict, which relies on the stored pass indicators for swap and rival bias. A run with a looser threshold can pass that check even if the checkpoint exceeds the limit used in [paired confirmation](../../scripts/v33/confirm_pair.py).

Predict that a synthetic checkpoint with positive pass flags and a swap maximum of .80 or rival bias maximum of .50 will pass the trainer's verdict but fail release preflight. Check both checkpoint layouts, both swap heads, all three AUROCs, the gradient probe, signed rival bias, finite measurements and nonempty evidence. Standard limits of .52 AUROC and .15 nats are inclusive. Preserve stricter settings and diagnostic use. Test against the actual [last.pt](../../runs/v33_joint_e2e/arm_a_20261211_live/last.pt) in a disposable directory under data/tmp. Expect rejection at epoch 5 step 3350 on all three gates, no release assets and an unchanged source digest. No prediction, reserved queries or upload.

CPU only. For the real check budget .001–.003 CPU-h, 1.5 GiB RSS, cpujob 3G 2 CPUs 38s. Floor .0008 CPU-h and 1 GiB for imports, one checkpoint load and digest verification. Synthetic fixtures including Git archive and isolated contract loads budget .008–.016 CPU-h, 1.3 GiB RSS, cpujob 3G 2 CPUs 84s. Floor .004 CPU-h and .8 GiB for interpreter imports, model construction and four isolated loads. Both use zero GPU-s.

### 2026-12-11 · Results

CPUjob 36531 called the staging entry point with the actual 477,660,321-byte 35964 checkpoint under f4d1add29 plus the local release changes committed as 49e5a47fa. It rejected epoch 5 step 3350 before installing files. Hybrid difference was 1.90735e−6, same-formula AUROCs .545 and .623 and rival bias −.1571 nats on 1,739 bags. Source modification time and SHA-256 `4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c` matched before and after. The temporary destination stayed empty and was removed. Peak resident 0.95 GB, 5 s elapsed.

CPUjob 36536 at 49e5a47fa passed 79/79 targeted fixtures including four Git package loads. The trainer accepted the synthetic .623 total swap AUROC under a configured .80 ceiling. Normal staging rejected it and diagnostic staging produced a package that failed Gate 2 and competition eligibility. Both checkpoint layouts rejected relaxed limits, and the stricter .51 control rejected .515. Peak resident 1.12 GB, 38 s elapsed. These checks use checkpoint evidence only. We scored no new queries. Older exports without validation evidence remain unverified.
