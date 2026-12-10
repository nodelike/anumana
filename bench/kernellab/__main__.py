"""Module entry point for `python3 -m bench.kernellab`."""

import sys

from .runner import main

if __name__ == "__main__":
    sys.exit(main())
