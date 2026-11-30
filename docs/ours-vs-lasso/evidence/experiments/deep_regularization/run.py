"""Use after installing the src-layout package (pip install -e . --no-deps)."""
import sys

from deep_regularization.cli import main

if __name__ == "__main__":
    main(["run", *sys.argv[1:]])
