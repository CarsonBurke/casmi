"""Score the audited shared-yield treatment with native Forward-v3 likelihood."""

from scripts.forward_v3.score import main
from scripts.shared_yield.train import checked_yield_endpoint

if __name__ == "__main__":
    main(checked_yield_endpoint)
