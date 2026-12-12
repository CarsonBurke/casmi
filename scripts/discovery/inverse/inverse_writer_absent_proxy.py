"""Price each rooted piece under the methyl cap once. No receiver graph access."""

import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse.refit import unpack
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import inverse_writer_score as model
from scripts.discovery.frontier_real import require

ROOT = wide.ROOT
CAP = "731f49624623993b0945cdf8fd053b73f1d2621988618990ec1c455263a45d44"


def verified():
    raw = (ROOT / "cap.json").read_bytes()
    require(grammar.sha(raw) == CAP, "unverified cap graph projection")
    doc = json.loads(raw)
    path = ROOT / "cap.u8"
    require(
        doc["vocab"] == pack.LEX
        and doc["producer"] == grammar.digest(pack.__file__)
        and doc["projection"]["sha"] == grammar.digest(path)
        and doc["allow_promotion"] is False,
        "unexpected cap inputs",
    )
    return np.memmap(path, dtype=np.uint8, mode="c", shape=(doc["projection"]["count"], pack.bits.WIDTH))


@torch.inference_mode()
def run():
    start = perf_counter()
    matrix = verified()
    role = wide.load()
    plan = model.panel_nested.Plan()
    network = model.issuer.load(plan, model.FIT)["catalogue"]
    idx, weight = model.observed(plan, role["owners"])
    q = network.spectrum(idx, weight)[0]
    q = torch.cat((q, q.mean(0, keepdim=True)), dim=0)
    packed = torch.from_numpy(matrix).cuda()
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    score = torch.empty((len(q), len(matrix)), device="cuda")
    torch.cuda.synchronize()
    upload = perf_counter()
    for lo in range(0, len(matrix), 4096):
        sl = slice(lo, lo + 4096)
        score[:, sl] = q @ network.candidate(unpack(packed[sl], shifts).float()).T
    torch.cuda.synchronize()
    projected = perf_counter()
    require(torch.isfinite(score).all().item(), "non-finite proxy")
    path = ROOT / "proxy.f32"
    with path.open("xb") as f:
        for chunk in score.split(64):
            f.write(chunk.cpu().numpy())
    return dict(
        cap=CAP,
        role=wide.ROLE,
        fit=model.FIT,
        reader=grammar.digest(model.__file__),
        code=grammar.digest(__file__),
        proxy=grammar.digest(path),
        shape=list(score.shape),
        load_s=upload - start,
        score_s=projected - upload,
        write_s=perf_counter() - projected,
        allow_promotion=False,
    )


if __name__ == "__main__":
    model.refit_model.configure()
    with usage.Scope() as scope:
        doc = run()
    doc.update(
        process=usage.process(), scope=scope.report(), reserved_gib=torch.cuda.max_memory_reserved() / 2**30
    )
    grammar.stamp(ROOT / "proxy.json", doc)
    print(doc)
