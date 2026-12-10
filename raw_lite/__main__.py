"""Allow running the package via `python -m raw_lite`."""

import sys

from raw_lite.cli import main

if __name__ == "__main__":
    sys.exit(main())
