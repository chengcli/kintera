"""Run an example with the checkout's Python code and the 2.7.4 native wheel."""

import os
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
wheel = distribution("kintera")
if wheel.version != "2.7.4":
    raise SystemExit("Install requirements.txt or run directly with a checkout build.")
if len(sys.argv) < 2:
    raise SystemExit("Usage: python with_checkout.py run_transport.py [options ...]")

# The native libraries and resources keep their installed relative layout.
# Nothing is written to the installation or to the working tree.
with TemporaryDirectory() as directory:
    package = Path(directory) / "kintera"
    package.mkdir()
    for path in wheel.locate_file("kintera").iterdir():
        if path.name == "__pycache__":
            continue
        if path.name in ("atm2d", "kinetics_base"):
            path = here.parents[1] / "python" / path.name
        (package / path.name).symlink_to(path, target_is_directory=path.is_dir())
    env = dict(os.environ, PYTHONPATH=directory, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, str(here / sys.argv[1]), *sys.argv[2:]], env=env, check=False
    )
    sys.exit(result.returncode)
