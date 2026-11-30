"""Regenerate a report from an audited final state, without training."""
import sys

from deep_regularization.cli import main

if __name__ == "__main__":
    main(["report", *sys.argv[1:]])
