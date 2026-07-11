"""Enable ``python3 -m polyakstep``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
