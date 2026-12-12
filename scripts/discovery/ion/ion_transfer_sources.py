"""Reviewed source revisions for the 2026-12-11 instrument correction.

Only validation of source files from the original transfer receipts uses this
table. Input arrays, result receipts and external dependencies retain their own
exact SHA checks. A subsequent edit requires a new explicit compatibility review.
"""

from pathlib import Path

from casmi.eval.transfer import checked
from scripts.discovery import sibling

REVISIONS = {
    (
        sibling("ion_transfer_ancestry.py"),
        "54187659223247d60493e7ca8bc9c1aa316b492bf1d082f4f50dedde73159d8d",
    ): "e62610725551e76df3a239c289d49200d57a605a426ff18830c3a5e518908695",
    (
        sibling("ion_transfer_score.py"),
        "17dd921cf60bfcfd68c3990efc427f8d45df7a865da9de2b9d338b40c69982c6",
    ): "01504e15958f6fb221d03c97fc79e5fb01ec63829bdea756e9056c51146fdd5c",
}


def checked_source(path: Path, receipt_sha: str) -> Path:
    """Check the exact current revision associated with this specific historical source."""
    return checked(path, REVISIONS.get((path.resolve(), receipt_sha), receipt_sha))
