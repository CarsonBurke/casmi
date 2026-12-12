from pathlib import Path

from casmi.eval.transfer import checked
from scripts.discovery import sibling

REVISIONS = {
    (
        sibling("ion_transfer_ancestry.py"),
        "54187659223247d60493e7ca8bc9c1aa316b492bf1d082f4f50dedde73159d8d",
    ): "8a69af9a533725bb02a497b0adcb93dfb24a326871ccb2d3923f11c70915397b",
    (
        sibling("ion_transfer_score.py"),
        "17dd921cf60bfcfd68c3990efc427f8d45df7a865da9de2b9d338b40c69982c6",
    ): "83b3fc16c970c605c6c900d967408e0a4399fbe549276eebf387a03d1726500d",
}


def checked_source(path: Path, receipt_sha: str) -> Path:
    return checked(path, REVISIONS.get((path.resolve(), receipt_sha), receipt_sha))
