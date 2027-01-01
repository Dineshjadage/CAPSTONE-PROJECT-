"""Install and test the optional workflow runtime in a dedicated Python 3.12 venv."""

import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-workflow"
BIN = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def setup(uv):
    python = ENV / BIN
    if not ENV.exists():
        run(uv, "venv", "--no-project", "--python", "3.12", ENV)
    if ENV.is_symlink() or not (ENV / "pyvenv.cfg").is_file() or not python.is_file():
        raise SystemExit(f"Expected a virtual environment at {ENV}. Existing files left intact.")
    # Do not install into a pre-existing environment with a different interpreter.
    run(python, "-I", "-c", (
        "import sys, pathlib\n"
        "if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix "
        "or not pathlib.Path(sys.prefix).samefile(sys.argv[1]):\n"
        "    sys.exit('Expected a Python 3.12 virtual environment in .venv-workflow')"
    ), ENV)
    run(uv, "pip", "install", "--python", python, "--torch-backend", "cpu",
        "-e", ".[dev,workflow]")
    run(uv, "pip", "check", "--python", python)
    run(python, "-m", "pytest", "-q")
    print(f"Workflow interpreter ready at {python}")


def main():
    uv = shutil.which("uv")
    if uv:
        setup(uv)
        return
    # Bootstrap uv temporarily so the user's default Python stays unchanged.
    with tempfile.TemporaryDirectory() as directory:
        venv.create(directory, with_pip=True)
        python = Path(directory) / BIN
        run(python, "-m", "pip", "install", "uv>=0.9,<1")
        setup(python.with_name("uv.exe" if os.name == "nt" else "uv"))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except OSError as error:
        sys.exit(str(error))
