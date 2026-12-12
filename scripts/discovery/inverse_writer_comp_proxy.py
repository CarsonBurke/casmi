"""Use only six new candidate projections to issue mean-seven fragment scores."""

from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_proxy as proxy
from scripts.discovery import inverse_writer_absent_score as score
from scripts.discovery.frontier_real import require

ROOT = wide.ROOT


@torch.inference_mode()
def run():
    before = perf_counter()
    role = wide.load()
    matrix = proxy.verified()
    controls = score.issue.verified(role["owners"], len(matrix))
    plan = score.panel_nested.Plan()
    models = score.ensemble.load(plan, score.FIT)
    require(tuple(models) == ("catalogue", *score.round_models.ARMS), "wrong arms")
    del models["catalogue"]
    q = score.observations(plan, models, role["owners"])[:, :-1]
    active = tuple(models.values())
    share = tuple(map(score.ensemble.can_share, active))
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    packed = torch.from_numpy(matrix).cuda()
    result = torch.tensor(controls[:-1], device="cuda")
    torch.cuda.synchronize()
    start = perf_counter()
    for k in range(0, len(matrix), 8192):
        sl = slice(k, k + 8192)
        v = score.ensemble.compare(q, active, packed[sl], shifts, share)
        result[:, sl].add_(v.sum(1)).div_(7)
    require(torch.isfinite(result).all().item(), "nonfinite projection")
    projected = perf_counter()
    dest = ROOT / "proxy7.f32"
    with dest.open("xb") as output:
        for part in result.split(64):
            output.write(part.cpu().numpy())
    return dict(
        code=grammar.digest(__file__),
        original=score.issue.PROXY,
        fit=score.FIT,
        role=wide.ROLE,
        projection=grammar.digest(dest),
        shape=list(result.shape),
        prepare_s=start - before,
        score_s=projected - start,
        write_s=perf_counter() - projected,
        allow_promotion=False,
    )


if __name__ == "__main__":
    score.base.refit_model.configure()
    with usage.Scope() as scope:
        doc = run()
    doc.update(
        process=usage.process(), scope=scope.report(), reserved_gib=torch.cuda.max_memory_reserved() / 2**30
    )
    grammar.stamp(ROOT / "proxy7.json", doc)
    print(doc)
