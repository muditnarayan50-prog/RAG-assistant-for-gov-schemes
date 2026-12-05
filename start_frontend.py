"""Build when necessary, then serve the React app and API on one local URL."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_ROOT = PROJECT_ROOT / "frontend"
NODE_MODULES = FRONTEND_ROOT / "node_modules"
DIST_INDEX = FRONTEND_ROOT / "dist" / "index.html"


def build_frontend(force: bool = False, runner=subprocess.run) -> None:
    """Install exact locked dependencies only when needed, then build the SPA."""
    if not force and DIST_INDEX.is_file():
        return

    npm = shutil.which("npm")
    if npm is None:
        raise RuntimeError("Node.js and npm are required. Install them, then run this launcher again.")
    if not NODE_MODULES.is_dir():
        runner([npm, "ci"], cwd=FRONTEND_ROOT, check=True)
    runner([npm, "run", "build"], cwd=FRONTEND_ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Build the frontend before starting, even when dist already exists.")
    args = parser.parse_args(argv)
    build_frontend(force=args.build)
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
