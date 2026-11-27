"""Private single-run subprocess entrypoint; never accepts references or scans media."""

import sys
from pathlib import Path

if __name__ == "__main__":
    from .artifacts import read_json

    directory = Path(sys.argv[1]).resolve()
    if "experiment" in read_json(directory / "request.json"):
        from .experiments import execute
    else:
        from .baseline import execute
    execute(directory)
