"""The edit fine-tune's four configs: S1-P's recipe continued from its best weights (EMA, step 5,730) for 955 steps
(one epoch) at 4x its final rates, constant after a 0.03-epoch warmup, EMA over half an epoch, one evaluation at the
end, no epoch selection or autocull (S2-ft's "ema-x4", ft_configs.py). Every arm is the control plus one change:
- control: none; control-seed1: the control under training seed 1 (the training-noise floor).
- switch: 4 of the 15 same-formula decoy slots are switch decoys (casmi.data.switch_decoys, data/decoys/switch1), under
  the arm manifest that adds their veto to S1-P's (switch_masks.py). Its molecule store is on the host
  (`molecules_on_host`, byte-for-byte the same batches): on the device the switch part's 3.6 GiB would take the step
  past the 25 GiB the card has beside the display. control-seed1 and bits are on the host too: on the device their
  24.2 GiB peak (the control's, mlq 24528) is charged at 25.8 against the card's 24.9. The control ran on the device.
- bits: the bit head (casmi.inverse.objectives.BitHead) on the switch fingerprints of the training structures, weight
  AUX_WEIGHT.
usage: configs.py OUT_DIR SWITCH_MANIFEST BITS_NPZ"""
import json
import sys
from pathlib import Path

R = Path("/home/marvin/Documents/repositories/casmi")
S1P = R / "runs/inverse/inverse2-s1-p"
SWITCH_SLOTS, AUX_WEIGHT, EPOCHS, RATE = 4, 10.0, 1.0, 4
# The molecule store on the host, its values copied into the process (a host-wide reclaim cannot evict them: mlq
# 24572 crawled at 5% busy with them in the page cache)
HOST = {"molecules_on_host": True, "molecules_resident": True}

out, manifest, bits = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
base = json.loads((S1P / "config.json").read_text())
base.pop("shape")  # the batch shape S1-P recorded, not an option
base |= {"init_model": str(S1P / "best.pt"), "epochs": EPOCHS, "eval_every_epochs": EPOCHS,
         "lr": base["lr"] * base["min_lr_frac"] * RATE, "muon_lr": base["muon_lr"] * base["min_lr_frac"] * RATE,
         "min_lr_frac": 1.0, "warmup_epochs": 0.03, "ema_epochs": 0.5, "ema_selection_epochs": [], "seed": 0}
arms = {"control": {}, "control-seed1": {"seed": 1, **HOST}, "switch": {"switch_decoys": SWITCH_SLOTS, "negative_exclusions": str(manifest),
                                                                          **HOST},
        "bits": {"aux_bits": str(bits), "aux_weight": AUX_WEIGHT, **HOST}}
out.mkdir(parents=True, exist_ok=True)
for arm, change in arms.items():
    cfg = base | change | {"run_dir": str(R / f"runs/inverse/inverse2-editft-{arm}")}
    (out / f"{arm}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    print(arm, change)
