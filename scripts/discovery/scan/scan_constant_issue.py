"""One frozen observation reader with matched FIT constants and measured exposures."""

from __future__ import annotations

import torch

from scripts.discovery import scan_constant_fit as constants
from scripts.discovery import scan_mean_issue as parent
from scripts.discovery.refit_model_data import require

TRAIN = parent.TRAIN
EVENT_AXES = parent.EVENT_AXES
DEPENDENCIES = (constants, parent, *parent.DEPENDENCIES)
PIN = "32473ed28707ea8c9090781d00743215182e3dc8f91916f6faf5d9ca53453c53"
ARMS = (
    "complete",
    "mean_owner",
    "global_projection",
    "input_mean",
    "density",
    "other",
    "aligned_quality",
    "aligned_marks",
    "erased",
    "scaled",
    "exposure_scaled",
    "quality",
    "quality_constant",
    "quality_erased",
    "quality_scaled",
    "quality_exposure",
    "cross",
    "repeat",
)
PRIMARY = ("complete", "global_projection")
PAIRS = (
    PRIMARY,
    ("complete", "mean_owner"),
    ("mean_owner", "global_projection"),
    ("global_projection", "erased"),
    ("global_projection", "scaled"),
    ("global_projection", "input_mean"),
    ("complete", "scaled"),
    ("complete", "density"),
    ("complete", "other"),
    ("density", "input_mean"),
    ("other", "input_mean"),
    ("aligned_quality", "global_projection"),
    ("aligned_marks", "global_projection"),
    ("scaled", "erased"),
    ("exposure_scaled", "scaled"),
    ("quality", "quality_constant"),
    ("quality", "quality_scaled"),
    ("quality_constant", "quality_scaled"),
    ("quality_constant", "quality_erased"),
    ("quality_scaled", "quality_erased"),
    ("quality_exposure", "quality_scaled"),
)


class Anchors:
    def __init__(self, doc, device):
        self.vectors = {
            k: torch.tensor(v, dtype=torch.bfloat16, device=device) for k, v in doc["vectors"].items()
        }
        self.scales = {
            k: torch.tensor(
                [doc["groups"][g]["moments"][k]["scale"] for g in ("all", *constants.CELLS)],
                dtype=torch.float32,
                device=device,
            )
            for k in constants.CHECKPOINTS
        }
        require(len(self.scales) == 2, "wrong foreground baselines")

    def scale(self, name, erased, peaks):
        # Empty rows have no physical contribution. They remain in slot zero.
        length = peaks[:, 0, 9]
        band = sum((length > n).int() for n in (0, *constants.LIMITS))
        ratios = self.scales[name]
        return ratios[0] * erased, ratios.index_select(0, band)[:, None] * erased


class EventTable(parent.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        self.anchors = Anchors(constants.load(PIN), self.peaks.device)


def intervene(nets, args, context, anchors):
    p, peaks, env, second, neighbors = args
    mask = peaks[..., 2:3] > 0
    x = context.to(peaks.dtype)
    net = nets["complete"]
    aligned = net.encode(x)
    owner = parent.group_means(peaks, aligned)[1]
    average = anchors.vectors["complete"].to(aligned.dtype) * mask
    mean = anchors.vectors["inputs"].to(x.dtype) * mask
    result = {}

    def score(assignment, **qualities):
        left, right = p, second
        if assignment is not None:
            shifts = assignment[..., 16:].unflatten(-1, (2, 32))
            left, right = TRAIN.model.perturb(p, second, shifts)
        rates = net.rates(left, peaks, env, right)
        for key, quality in qualities.items():
            observation = neighbors if quality is None else (neighbors, quality[..., :16])
            result[key] = net.marginal(rates, p[3], peaks, observation)

    score(aligned, complete=aligned, aligned_marks=average)
    score(average, global_projection=average, aligned_quality=aligned)
    score(owner, mean_owner=owner)
    for key, raw in (
        ("input_mean", mean),
        ("density", torch.cat((x[..., :8], mean[..., 8:]), dim=-1)),
        ("other", torch.cat((mean[..., :8], x[..., 8:]), dim=-1)),
    ):
        latent = net.encode(raw)
        score(latent, **{key: latent})
    score(None, erased=None)
    result["scaled"], result["exposure_scaled"] = anchors.scale("complete", result["erased"], peaks)

    quality = nets["quality"]
    rates = quality.rates(p, peaks, env, second)
    observed = quality.encode(x)
    fixed = anchors.vectors["quality"].to(observed.dtype) * mask
    result["quality"] = quality.marginal(rates, p[3], peaks, (neighbors, observed))
    result["quality_constant"] = quality.marginal(rates, p[3], peaks, (neighbors, fixed))
    result["quality_erased"] = quality.marginal(rates, p[3], peaks, neighbors)
    result["quality_scaled"], result["quality_exposure"] = anchors.scale(
        "quality", result["quality_erased"], peaks
    )
    return result


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = (*physical, table.neighbors[ids])
    context = table.scan_context[ids]
    cross, repeat = parent.source.reference(), parent.source.parent.reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores = intervene(nets, args, context, table.anchors)
        scores["cross"] = cross(*args)
        scores["repeat"] = repeat(*args)
    return torch.stack([scores[k] for k in ARMS]), physical[0][0].overflow | physical[3].batch.overflow
