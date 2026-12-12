"""Control only the floating-point order of the historical CLS precursor sum."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import challenge_live_perturb as experiment
from scripts.discovery import common_e, refit_model
from scripts.discovery.refit_model_data import require

REFERENCE = "6ec22bdea79d11348d7f21cd9a551c1c1c9e809e5aabcf9e28eb76fdabc76113"
ISSUE = experiment.pack.ROOT / "fixed"


def reference():
    doc = json.loads(checked(experiment.ISSUE / "receipt.json", REFERENCE).read_bytes())
    require(doc["binding"] == experiment.binding(), "interventions changed")
    return doc


def binding():
    return dict(reference()["binding"], fix=common_e.sha(__file__), prior=REFERENCE)


def mean(x, valid):
    enabled = valid.float()
    return (x.float() * enabled).sum(1) / enabled.sum(1).clamp_min(1.0)


def cpu():
    with usage.Scope() as scope, torch.inference_mode():
        old = reference()
        batch, target = experiment.pack.load(experiment.PACK)
        source = experiment.pack.inverse_live_exposure.V4
        model = experiment.pack.window.load_spec2fp_v4_checkpoint(
            checked(source, old["binding"]["source"]["fit"]), torch.device("cpu")
        )
        selected = old["audit"]["logits"]["largest"]
        keys = np.r_[selected, np.setdiff1d(np.arange(845), selected)[:10]]
        data = {k: torch.from_numpy(v[keys]) for k, v in batch.items()}
        q, z = experiment.measured(model, data, "native", experiment.permutation(data["peak_valid"]))
        print(
            "CPU",
            experiment.parity(q.numpy(), target[0][keys]),
            experiment.parity(z.numpy(), target[1][keys]),
        )
    print(usage.process(), scope.report())


class FixedMass(torch.nn.Module):
    """Supply the CPU value of each peak-weighted precursor for every intervention."""

    def __init__(self, model, batch):
        super().__init__()
        self.original = model
        enabled = torch.as_tensor(batch["peak_valid"])
        x = torch.as_tensor(batch["precursor_mz"])
        require(x.device.type == "cpu" and enabled.any(1).all().item(), "expected nonempty CPU queries")
        self.register_buffer("target", mean(x, enabled).to(next(model.parameters()).device))
        self.index = 0
        self.touched = []

    @property
    def pmz_enc(self):
        return self.original.pmz_enc

    @property
    def mz_enc(self):
        return self.original.mz_enc

    @property
    def nl_enc(self):
        return self.original.nl_enc

    def forward_retrieval(self, batch):
        start = self.index % len(self.target)
        stop = start + len(batch["peak_valid"])
        require(stop <= len(self.target), "unexpected batch boundary")
        count = 0

        def fix(_layer, args):
            nonlocal count
            if args[0].ndim == 1:
                count += 1
                self.touched.append(args[0] - self.target[start:stop])
                return (self.target[start:stop],)

        with self.pmz_enc.register_forward_pre_hook(fix, prepend=True):
            result = self.original.forward_retrieval(batch)
        require(count == 1, "missing or repeated CLS mass")
        self.index += stop - start
        return result

    def shifts(self):
        delta = torch.cat(self.touched).cpu().numpy().reshape(len(experiment.MEASURED), len(self.target))
        require(np.all(delta[2:] == delta[0]), "unexpected shift in unchanged inputs")
        return delta[:2].copy()


def main():
    require(not ISSUE.exists(), "already issued")
    with usage.Scope() as scope:
        t = perf_counter()
        refit_model.configure()
        proof = binding()
        inputs, target = experiment.pack.load(experiment.PACK)
        physical = experiment.pack.inverse_live_issue.load()["pooled"]
        source = experiment.pack.inverse_live_exposure.V4
        ck = checked(source, proof["source"]["fit"])
        trained = experiment.pack.window.load_spec2fp_v4_checkpoint(ck, torch.device("cuda")).requires_grad_(
            False
        )
        model = FixedMass(trained, inputs)
        auth = perf_counter() - t
        prices, stats, report = experiment.project(model, inputs, target, physical)
        delta = model.shifts()
        report["precursor_change"] = int(np.count_nonzero(delta[0]))
        report["precursor_max_da"] = float(np.max(np.abs(delta[0])))
        report["tuple_change"] = int(np.count_nonzero(delta[0] != delta[1]))
        require(proof == binding(), "changed projection")
    with TemporaryDirectory(dir=experiment.pack.ROOT, prefix=".fixed-") as folder:
        root = Path(folder)
        path = root / "prices.npz"
        np.savez(path, prices=prices, stats=stats, drift=delta)
        doc = dict(
            binding=proof,
            sha256=common_e.sha(path),
            audit=report,
            wall=perf_counter() - t,
            auth=auth,
            usage=usage.process(),
            scope=scope.report(),
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
        (root / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        root.rename(ISSUE)
    print(common_e.sha(ISSUE / "receipt.json"), doc)


if __name__ == "__main__":
    main()
