"""Run the complete clean-z paired soft-guidance decode with fresh-A replay reuse."""

import argparse
import json
import subprocess
from hashlib import blake2b
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.td_decode import A_HASH, ALIGNED_REV, CHUNK, DRAWS, HOLDOUT_HASH, digest, draw

ARMS = ("restart", "soft")


def lookup_arrays(row, capacity, vocab_size):
    transitions = np.zeros((capacity, vocab_size), dtype=np.int16)
    bias = np.zeros_like(transitions, dtype=np.float16)
    source = np.asarray(row["src"], dtype=np.int64)
    token = np.asarray(row["token"], dtype=np.int64)
    transitions[source, token] = row["dst"]
    bias[source, token] = row["bias"]
    return transitions, bias


def sampling_terms(base, bias, nodes, active):
    """Add the guide ahead of sampling while leaving the writer's base law intact."""
    return (base + bias[nodes].float() * active).softmax(-1)


def workspace_class():
    import torch

    from casmi.denovo.fast_decode import DecodeWorkspace

    class SoftWorkspace(DecodeWorkspace):
        def __init__(self, *args, capacity, **kwargs):
            super().__init__(*args, **kwargs)
            device = self.token.device
            shape = (capacity, len(self.vocab.tokens))
            self.bias = torch.zeros(shape, device=device, dtype=torch.float16)
            self.transitions = torch.zeros(shape, device=device, dtype=torch.int16)
            self.active = torch.zeros((), device=device, dtype=torch.float32)
            self.node = torch.ones_like(self.token)
            self.policy_score = torch.zeros_like(self.score)
            self.guided_probabilities = torch.compile(self._guided_probabilities, fullgraph=True)
            self.finish_guided = torch.compile(self._finish_guided, fullgraph=True)

        def _guided_probabilities(self, logits):
            # The historical base mask is applied before the guide. Illegal scores remain -inf.
            base, _ = self._probabilities(logits)
            return base, sampling_terms(base, self.bias, self.node, self.active)

        def _finish_guided(self, base, probs, next_token):
            selected = probs.gather(1, next_token[:, None])[:, 0]
            self.policy_score.add_(selected.log())
            self.node.copy_(self.transitions[self.node, next_token].long())
            self._finish_sample(base, next_token)

        def _body(self):
            with torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
                logits = self.forward(self.token, self.remaining, self.cache)
                base, probs = self.guided_probabilities(logits)
                next_token = torch.multinomial(probs, 1, generator=self.rng)[:, 0]
                self.finish_guided(base, probs, next_token)

        def reset(self, heavy):
            super().reset(heavy)
            self.node.fill_(1)
            self.policy_score.zero_()

        def guide(self, row):
            if row is None:
                self.active.zero_()
                return
            transitions, bias = lookup_arrays(row, self.bias.shape[0], self.bias.shape[1])
            self.transitions.copy_(torch.from_numpy(transitions))
            self.bias.copy_(torch.from_numpy(bias))
            self.active.fill_(1)

    return SoftWorkspace


def read(model, pack, plan, td, out):
    import torch
    from casmi.aligned.wdata import evidence_rows

    from casmi.device import amp_dtype

    wstype = workspace_class()
    device = next(model.parameters()).device
    capacity = int(plan["states"].max())
    token_shape = (len(plan), len(ARMS), DRAWS, model.config.max_len)
    specs = (("tokens", np.uint8, token_shape), ("logp", np.float32, token_shape[:-1]),
             ("policy_logp", np.float32, token_shape[:-1]))
    output = {name: np.lib.format.open_memmap(out / f"{name}.partial.npy", mode="w+", dtype=dtype, shape=shape)
              for name, dtype, shape in specs}
    restart_paths = np.load(td / "tokens.npy", mmap_mode="r")
    restart_scores = np.load(td / "logp.npy", mmap_mode="r")
    formula = torch.as_tensor(pack.m_formula[plan["mol"].to_numpy()], device=device)
    heavy = model.heavy(formula)
    encode = torch.compile(model.encode, fullgraph=True)
    costs = {arm: {"query_runs": 0, "wall_s": 0.0, "positions": 0} for arm in ARMS}
    workspace = None
    neutral_reuse = []
    start = perf_counter()
    with torch.inference_mode():
        for lo in range(0, len(plan), 32):
            block = plan.slice(lo, 32)
            obs = evidence_rows(pack, model.config, block["spectra"].to_list())
            with torch.autocast("cuda", dtype=amp_dtype(device)):
                memory, mask = encode(formula[lo:lo + len(block)], **{
                    k: torch.as_tensor(v, device=device) for k, v in obs.items()
                })
            memory, mask = memory.clone(), mask.clone()
            for j, row in enumerate(block.iter_rows(named=True)):
                i = lo + j
                h = heavy[i:i + 1]
                if workspace is None:
                    workspace = wstype(model, pack.vocab, memory[j:j + 1], mask[j:j + 1], model.token_atoms,
                                       DRAWS, model.config.max_len, "sample", graph_chunk=CHUNK, capacity=capacity)
                    workspace.capture(h)
                else:
                    workspace.update_memory(memory[j:j + 1], mask[j:j + 1])
                seed = int.from_bytes(blake2b(f"td-v1-fresh:{row['qid']}".encode(), digest_size=8).digest(), "little")
                for a, arm in enumerate(ARMS):
                    old = row["restart_tape"] if arm == "restart" else None
                    if old is not None:
                        paths, base = restart_paths[old, 0], restart_scores[old, 0]
                        policy = base
                    else:
                        t = perf_counter()
                        workspace.guide(row if arm == "soft" else None)
                        paths, base, steps, _ = draw(workspace, None, h, None, seed)
                        policy = workspace.policy_score.cpu().numpy()
                        costs[arm]["query_runs"] += 1
                        costs[arm]["wall_s"] += perf_counter() - t
                        costs[arm]["positions"] += steps * DRAWS
                    output["tokens"][i, a], output["logp"][i, a], output["policy_logp"][i, a] = paths, base, policy
                    if arm == "soft" and row["restart_tape"] is not None and not row["src"]:
                        old_base = output["logp"][i, 0]
                        joint_finite = np.isfinite(base) & np.isfinite(old_base)
                        neutral_reuse.append({
                            "qid": row["qid"],
                            "matching_token_tapes": int((paths == output["tokens"][i, 0]).all(1).sum()),
                            "joint_finite_scores": int(joint_finite.sum()),
                            "max_total_base_logp_gap": (float(np.max(np.abs(base[joint_finite] - old_base[joint_finite])))
                                                        if joint_finite.any() else None),
                        })
            print(json.dumps({"queries": lo + len(block), "costs": costs}), flush=True)
    for name, value in output.items():
        value.flush()
        (out / f"{name}.partial.npy").replace(out / f"{name}.npy")
    return {"costs": costs, "overall_wall_s": perf_counter() - start, "guide_lookup_bytes": 4 * capacity * len(pack.vocab.tokens),
            "empty_guide_reused_witness": neutral_reuse,
            "device_peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def main():
    import torch
    from casmi.aligned import score
    from casmi.aligned.pack import WriterPack

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "run", "td", "d6", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    parity = json.loads((args.d6 / "partition.json").read_text())
    if not parity["objective_followup_checks"]["teacher_parity"]:
        raise ValueError("D6 found a numerical discrepancy above the preregistered tolerance")
    receipt = json.loads((args.out / "guide.json").read_text())
    d6 = json.loads((args.d6 / "prepare.json").read_text())
    path = args.out / "guide.parquet"
    source = Path(score.__file__).resolve().parent
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != ALIGNED_REV:
        raise ValueError("Expected the T-D runtime")
    with Scope(.1, whole=True) as scope:
        if digest(path) != receipt["plan_sha256"] or digest(args.run / "best.pt") != A_HASH:
            raise ValueError("The guide or checkpoint differs from its binding")
        if any(digest(args.td / name) != value for name, value in d6["tape_sha256"].items()):
            raise ValueError("The fresh-restart tapes differ from the D6 binding")
        pack = WriterPack(args.data / "aligned/wpack2")
        torch.set_float32_matmul_precision("high")
        model, state = score.load(args.run, torch.device("cuda"))
        if (state["step"] != 15000 or state["holdout"] != HOLDOUT_HASH
                or tuple(state["vocab"]) != tuple(receipt["vocab"]) or tuple(receipt["vocab"]) != pack.vocab.tokens):
            raise ValueError("Checkpoint and guide disagree on training binding")
        del state
        rows = pl.read_parquet(path).sort("qid")
        if len(rows) != 564 or rows["restart_tape"].count() != 200:
            raise ValueError("Wrong paired panel")
        result = read(model, pack, rows, args.td, args.out)
    result.update(scope=scope.report(), process=process(), arms=ARMS, draws=DRAWS, checkpoint_sha256=A_HASH,
                  aligned_rev=revision, guide_sha256=receipt["plan_sha256"])
    (args.out / "decode.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
