"""One frozen FIT reader, ordered physical projection and original FP32 inventory scores."""

from __future__ import annotations

import numpy as np
import torch

from scripts.discovery import adaptive_issue, catalogue_trial, observed_bank_io, observed_runtime, rel_issue
from scripts.discovery import deployment_menu_input as source
from scripts.discovery import observed_issue as issue
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

RUNTIME = "707069e5593825b7618e3a3edefa68f0444c9449b9a46f2285d538567a0fd267"
TRIAL = catalogue_trial.Trial(source.ROOT / "prices", ("structure",), 1024)


class Layout(stream.Layout):
    """The signed TRAIN layout, with a separate axis for owners without a formula."""

    def __init__(self, bank):
        r = bank.search.routes
        self.roster = r.owner[bank.selected]
        group = np.searchsorted(bank.group, r.group[bank.selected]).astype(np.int64)
        require(
            len(self.roster)
            and (np.diff(self.roster) > 0).all()
            and self.roster.min() >= 0
            and self.roster.max() < len(bank.ids)
            and (group < len(bank.group)).all()
            and np.array_equal(bank.group[group], r.group[bank.selected]),
            "incorrect deployment owner or group",
        )
        super().__init__(group, bank.off)
        width = np.zeros(len(bank.ids), np.int64)
        width[self.roster] = r.visible[bank.selected]
        self.offsets = np.r_[0, width.cumsum()]
        require(
            np.array_equal(self.offsets[self.roster], self.scores[:-1])
            and np.array_equal(self.offsets[self.roster + 1], self.scores[1:])
            and int(self.off[-1]) == len(bank.sid) == len(bank.bits)
            and np.all(bank.sid[1:] > bank.sid[:-1]),
            "incomplete scoring layout",
        )

    def tiles(self, start, stop, **kw):
        # The compressed reader consumes an indexable plan rather than a generator.
        return list(super().tiles(start, stop, **kw))


def binding(measured, bank, layout):
    require(
        len(measured.sha256) == 64
        and bank.search.sha256 == measured.sha256
        and np.array_equal(measured.owners, bank.ids)
        and issue.refit_model.KERNEL == "dense"
        and issue.TILE == stream.TILE == source.observed_bank.TILE,
        "invalid deployment projection",
    )
    return dict(
        **source.POLICY,
        schema="casmi.deployment.native.v1",
        arms=list(TRIAL.arms),
        shape=[1, int(layout.scores[-1])],
        observations=measured.sha256,
        fit=rel_issue.STRUCTURE,
        runtime=RUNTIME,
        bank=bank.sha256,
        owners=data.sha(measured.owners),
        offsets=data.sha(layout.offsets),
        sources={
            module.__name__: data.digest(module.__file__)
            for module in (
                source,
                issue,
                stream,
                adaptive_issue,
                catalogue_trial,
                observed_runtime,
                observed_bank_io,
                issue.refit,
                data,
            )
        },
        issuer=data.digest(__file__),
    )


def reader():
    receipt = issue.read_receipt(observed_runtime.ROOT / "receipt.json", RUNTIME)
    require(
        receipt["fit"] == rel_issue.STRUCTURE
        and receipt["issuer"] == data.digest(observed_runtime.__file__)
        and receipt["allow_promotion"] is False,
        "wrong frozen FIT projection",
    )
    return observed_runtime.restore(observed_runtime.ROOT / "structure.pt", receipt["weights"])


def queries(model, spectra, layout):
    """The complete acquisition encoder runs once per owner in physical inventory order."""
    device = model.mass.device
    require(not model.training and spectra.width == issue.refit.WIDTH, "changed encoder")
    inputs = data.Inputs(spectra, np.empty((0, 0), np.uint8), np.empty(0, np.int64), {})
    table = data.Device(inputs, device=device)
    take = torch.tensor(layout.roster[layout.order], device=device)
    result = torch.empty((len(take), issue.refit.BITS + TRIAL.learned), device=device)
    for i in range(0, len(take), data.BATCH):
        part = slice(i, i + data.BATCH)
        ids, weights = table.observations(take[part])
        q, _ = model.spectrum(ids, weights.float(), kernel=issue.refit_model.KERNEL)
        require(q.dtype == torch.float32 and q.shape == result[part].shape, "changed spectral projection")
        result[part] = q
    require(all(part.isfinite().all().item() for part in result.split(16384)), "nonfinite query")
    return result


def spans(size, profile):
    require(size > 0, "no representative")
    if not profile:
        return [(0, size)]
    width = min(32 * stream.TILE, max(1, size // 10))
    if size < 16:
        return [(0, size)]
    return [(a, a + width) for a in (size // 16, size // 2, 7 * size // 8)]


@torch.inference_mode()
def score(spectra, bank, layout, profile, scope):
    proof = binding(spectra, bank, layout)
    require(not TRIAL.issue.exists() and not TRIAL.issue.is_symlink(), "scores already issued")
    issue.refit_model.configure()
    model = reader()
    q = queries(model, spectra, layout)
    transport = issue.Retiring(observed_bank_io.Stream(bank, layout), bank.bits)
    prices, timings = adaptive_issue.sweep(
        (q,), {"structure": model}, transport, layout, spans(len(bank.sid), profile)
    )
    require(proof == binding(spectra, bank, layout), "scoring provenance changed")
    report = dict(
        binding=proof,
        timings=timings,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    print("Scored", timings, report["allocated_gib"], report["reserved_gib"], flush=True)
    if not profile:
        print("Prices", TRIAL.publish(prices, report, scope), flush=True)


def tape(spectra, pin):
    bank = spectra.bank()
    layout = Layout(bank)
    proof = binding(spectra, bank, layout)
    z = issue.round_grade_issue.open_prices(TRIAL.issue, pin, proof)
    return bank, layout, z[0]
