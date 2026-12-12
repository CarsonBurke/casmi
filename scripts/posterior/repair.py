"""Owner-quarantined repeat of grouped odds, locked to the original update schedule.

Run as python -m scripts.posterior.repair train on the GPU queue. Grade via
scripts.posterior.repair_grade under cpujob after the fit has been sealed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.posterior.prepare import TRAIN_COUNTS, digest
from scripts.posterior.protocol import (
    BATCH,
    EPOCHS,
    GROUP_INPUTS,
    GROUPS,
    TENSORS,
    artifacts,
    recipe,
    seal,
    verify_group_inputs,
    verify_inputs,
)

ROOT = Path("data/tmp/rival_attention_20261211/canonical")
QUARANTINE_SHA = "fc12a882d3511ebf10dbaec594e4e6ebafa2952838bee4dcd44c935271da2f75"
EXPECTED_ROWS = [11, 47, 99, 331, 402, 1143]
N_TRAIN = TRAIN_COUNTS["train"]


def checked_owners(root: Path, receipt: str) -> dict:
    verify_group_inputs(root, receipt)
    q = json.loads(checked(root / "quarantine.json", QUARANTINE_SHA).read_bytes())
    require(
        q["receipt"] == receipt
        and q["source_sha256"] == digest(Path(__file__).with_name("quarantine.py"))
        and q["dropped"] == EXPECTED_ROWS
        and q["n_train"] == N_TRAIN - len(EXPECTED_ROWS)
        and q["n_supported"] == TRAIN_COUNTS["train_supported"] - len(EXPECTED_ROWS),
        "wrong owner quarantine",
    )
    return q


def settings(receipt: str, q: dict) -> dict:
    return {
        **recipe("groups"),
        "study": "groups",
        "receipt": receipt,
        "repair_source_sha256": digest(Path(__file__)),
        "quarantine_sha256": QUARANTINE_SHA,
        "n_train": q["n_train"],
        "n_supported": q["n_supported"],
        "schedule_size": N_TRAIN,
    }


def verify_repair(run: Path, receipt: str) -> dict:
    """A conventional groups release has 1,808 answers. Refuse it here."""
    q = checked_owners(run.parent, receipt)
    info = json.loads((run / "train.json").read_bytes())
    require(all(info.get(k) == v for k, v in settings(receipt, q).items()), "different repair recipe")
    require(set(info["arms"]) == set(GROUPS), "incomplete refit")
    require(set(info["artifacts"]) == artifacts("groups"), "incomplete release")
    for name, sha in info["artifacts"].items():
        checked(run / name, sha)
    return info


def retained(n: int, dropped: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Map every original permutation to clean row indices or one ignored sentinel."""
    require(bool(dropped) and sorted(set(dropped)) == dropped, "ambiguous exclusions")
    require(dropped[0] >= 0 and dropped[-1] < n and len(dropped) < n, "invalid exclusions")
    keep = np.ones(n, bool)
    keep[dropped] = False
    survivors = np.flatnonzero(keep)
    remap = np.full(n, len(survivors), np.int64)
    remap[survivors] = np.arange(len(survivors))
    return survivors, remap


def clean_tensor(a: np.ndarray, survivors: np.ndarray, *, target: bool = False) -> np.ndarray:
    """Materialize the surviving rows and a benign ignored row before device transfer."""
    out = a[np.r_[survivors, survivors[:1]]]
    if target:
        out[-1] = -100
    return out


def training_inputs(root: Path, q: dict, device):
    import torch

    from casmi.rival_v3 import member_weights

    keep, remap = retained(N_TRAIN, q["dropped"])
    clean = {}
    for directory, hashes in ((root, TENSORS), (root / "group_inputs", GROUP_INPUTS)):
        with np.load(checked(directory / "train.npz", hashes["train.npz"]), allow_pickle=False) as pack:
            for name in pack.files:
                a = pack[name]
                require(len(a) == N_TRAIN, f"wrong training shape {name}")
                value = clean_tensor(a, keep, target=name == "target")
                if name == "target":
                    hit = (value >= 0) & (value < clean["valid"].shape[1])
                    require(hit.sum() == q["n_supported"], "wrong retained coverage")
                clean[name] = torch.from_numpy(value).to(device)
    clean["group"] = clean["group"].long()
    clean["weight"] = member_weights(clean["x"], clean["gen"], clean["target"])
    return clean, torch.from_numpy(remap).to(device)


def matched_batches(remap):
    """Consume exactly the random draws of train.py, preserving every surviving slot."""
    import torch

    n = len(remap)
    pad = n - len(EXPECTED_ROWS)
    batches = []
    for _ in range(EPOCHS):
        perm = torch.randperm(n, device=remap.device)
        for rows in remap.index_select(0, perm).split(BATCH):
            if len(rows) < BATCH:
                rows = torch.nn.functional.pad(rows, (0, BATCH - len(rows)), value=pad)
            batches.append((rows, torch.rand((BATCH, 1, 1), device=remap.device) > 0.5))
    return batches


def evaluate(model, net, test, out: Path):
    import torch

    valid = test["valid"]
    outputs = {
        "slots": test["slots"][valid].cpu().numpy(),
        "questions": test["questions"].cpu().numpy(),
    }
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for arm, flags in GROUPS.items():
            model.load_state_dict(torch.load(out / f"{arm}.pt", weights_only=True))
            formula, _, support, _, _ = torch.tensor(flags[:5], device="cuda").unbind()
            for clear in (False, True):
                x = test["x"].clone() if clear else test["x"]
                if clear:
                    x[..., 8:] = 0
                scores, evidence, outside = net(
                    x, test["gen"], valid, test["group"], test["extra"], formula, support
                )
                key = arm + ("_clear" if clear else "")
                outputs[key] = scores[valid].cpu().numpy()
                if not clear:
                    outputs[key + "_evidence"] = evidence[valid].cpu().numpy()
                outputs[key + "_miss"] = (outside[:, 0] - scores.logsumexp(1)).sigmoid().cpu().numpy()
    np.savez(out / "scores.npz", **outputs)


def train(root: Path):
    import torch

    from casmi.rival_v3 import RivalPosteriorV3, grouped_objective
    from scripts.posterior.train import fit, load

    require(torch.cuda.is_bf16_supported(), "BF16 CUDA required")
    _, receipt = verify_inputs(root)
    q = checked_owners(root, receipt)
    info = settings(receipt, q)
    out = root / "repaired"
    out.mkdir(exist_ok=False)
    clean, remap = training_inputs(root, q, "cuda")
    test = load(root / "test.npz", TENSORS["test.npz"])
    test.update(load(root / "group_inputs/test.npz", GROUP_INPUTS["test.npz"]))
    test["group"] = test["group"].long()
    loss = torch.compile(grouped_objective, dynamic=False, fullgraph=True)
    torch.manual_seed(2026)
    batches = matched_batches(remap)
    require(len(batches) == info["steps"], "changed schedule")
    model = RivalPosteriorV3().cuda()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    net = torch.compile(model, dynamic=False, fullgraph=True)
    info.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), arms={})
    for arm, flags in GROUPS.items():
        require(flags[1] and flags[3] and not any(flags[5:]), "changed groups factorial")
        model.load_state_dict(initial)
        model.train()
        switches = torch.tensor(flags[:5], device="cuda").unbind()
        report = fit(model, net, clean, switches, batches, loss)
        info["arms"][arm] = report
        torch.save(model.state_dict(), out / f"{arm}.pt")
        print(arm, report, flush=True)
    evaluate(model, net, test, out)
    info.update(peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30, process=process())
    seal(out, info)
    print("done", info["peak_vram_gib"], info["process"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train",))
    parser.parse_args()
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        train(ROOT)
