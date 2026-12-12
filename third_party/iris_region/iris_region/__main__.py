"""``python -m iris_region <command>`` entry point (contract section 7)."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
