"""Private single-run subprocess entrypoint; never accepts references or scans media."""

import sys
from pathlib import Path

from .baseline import execute

if __name__ == "__main__":
    execute(Path(sys.argv[1]).resolve())
