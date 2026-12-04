"""Module entrypoint for `python -m bean`."""

import sys

from bean.cli import main

if __name__ == "__main__":
    sys.exit(main())
