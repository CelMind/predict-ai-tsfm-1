"""Build the distributions and verify them in a fresh environment outside the checkout.

    python scripts/verify_package.py                 # build, install the wheel, run the checks
    python scripts/verify_package.py --python 3.11   # use another interpreter (needs uv)

Steps:
1. build the source distribution, and the wheel *from* the source distribution, so a file
   missing from the sdist breaks the build;
2. check that the wheel contains the package data and nothing but the package;
3. create a new virtual environment, install the wheel with its core dependencies only;
4. from a temporary directory (never the checkout), run the documented commands: import,
   ``predictai-tsfm --version``, the baseline quickstart, a CSV forecast with the bundled
   sample, and the TSFM-1 path, which must either work (when PREDICTAI_TSFM_CHECKPOINT is
   set) or fail with the documented "not released" error and exit code 4.

Timings of the installation and of the first forecast are printed, so that statements about
the first-run experience can be measured instead of assumed.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPECTED_DATA = {"predictai_tsfm/py.typed", "predictai_tsfm/release.json"}


def run(
    command: list[str], *, cwd: Path, env: dict[str, str] | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if check and result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"FAILED ({result.returncode}): {' '.join(command)}")
    return result


def build(dist: Path) -> tuple[Path, Path]:
    run([sys.executable, "-m", "build", "--outdir", str(dist), str(REPO)], cwd=REPO)
    (wheel,) = dist.glob("*.whl")
    (sdist,) = dist.glob("*.tar.gz")
    return wheel, sdist


def check_wheel(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    missing = EXPECTED_DATA - names
    if missing:
        raise SystemExit(f"FAILED: wheel lacks {sorted(missing)}")
    stray = sorted(
        name for name in names if not name.startswith(("predictai_tsfm/", "predictai_tsfm-"))
    )
    if stray:
        raise SystemExit(f"FAILED: wheel contains files outside the package: {stray}")


def make_environment(directory: Path, python: str | None) -> Path:
    uv = shutil.which("uv")
    if uv:
        command = [uv, "venv", str(directory)]
        if python:
            command += ["--python", python]
        run(command, cwd=directory.parent)
    else:
        if python:
            raise SystemExit("--python needs uv on PATH")
        run([sys.executable, "-m", "venv", str(directory)], cwd=directory.parent)
    binary = directory / ("Scripts" if os.name == "nt" else "bin")
    return binary


def install(binary: Path, wheel: Path) -> None:
    python = str(binary / "python")
    uv = shutil.which("uv")
    if uv:
        run([uv, "pip", "install", "--python", python, str(wheel)], cwd=binary)
    else:
        run([python, "-m", "pip", "install", "--quiet", str(wheel)], cwd=binary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--python", help="interpreter version for the fresh environment")
    parser.add_argument("--keep", action="store_true", help="keep the temporary directory")
    args = parser.parse_args(argv)

    work = Path(tempfile.mkdtemp(prefix="predictai-tsfm-verify-"))
    try:
        wheel, sdist = build(work / "dist")
        check_wheel(wheel)
        print(f"built   {wheel.name} ({wheel.stat().st_size:,} bytes)")
        print(f"built   {sdist.name} ({sdist.stat().st_size:,} bytes); wheel built from it")

        started = time.perf_counter()
        binary = make_environment(work / "venv", args.python)
        install(binary, wheel)
        install_seconds = time.perf_counter() - started
        python = str(binary / "python")
        cli = str(binary / "predictai-tsfm")
        outside = work / "elsewhere"
        outside.mkdir()
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

        started = time.perf_counter()
        location = run(
            [python, "-c", "import predictai_tsfm as t; print(t.__file__); print(t.__version__)"],
            cwd=outside,
            env=env,
        ).stdout.split()
        first_import = time.perf_counter() - started
        if str(REPO) in location[0]:
            raise SystemExit(f"FAILED: imported from the checkout: {location[0]}")
        version = run([python, "--version"], cwd=outside, env=env).stdout.strip()
        print(f"install {install_seconds:6.1f} s  fresh environment, {version}")
        print(f"import  {first_import:6.1f} s  first import in the new environment")
        print(f"        predictai_tsfm {location[1]} from {location[0]}")

        run(
            [
                python,
                "-c",
                "import importlib.util as u, sys, predictai_tsfm as t\n"
                "assert u.find_spec('matplotlib') is None, 'matplotlib leaked into core deps'\n"
                "f = t.Naive().forecast([1.0, 2.0, 4.0], horizon=2)\n"
                "try:\n    t.plot_forecast([1.0, 2.0, 4.0], f)\n"
                "except ImportError as e:\n    assert 'predictai-tsfm[plot]' in str(e)\n"
                "else:\n    raise SystemExit('plot_forecast worked without matplotlib')\n"
                "assert 'torch' not in sys.modules\n",
            ],
            cwd=outside,
            env=env,
        )
        print("extras  core install has no Matplotlib; plot_forecast names the extra to install")

        reported = run([cli, "--version"], cwd=outside, env=env).stdout.strip()
        if reported != f"predictai-tsfm {location[1]}":
            raise SystemExit(f"FAILED: unexpected --version output {reported!r}")

        started = time.perf_counter()
        quickstart = run(
            [python, str(REPO / "examples" / "quickstart_baseline.py")], cwd=outside, env=env
        ).stdout
        first_forecast = time.perf_counter() - started
        if "forecaster: seasonal-naive\npoint: (1, 24) median" not in quickstart:
            raise SystemExit(f"FAILED: unexpected quickstart output:\n{quickstart}")
        print(f"run     {first_forecast:6.1f} s  examples/quickstart_baseline.py")

        output = outside / "forecast.csv"
        run(
            [
                cli,
                "forecast",
                "--input",
                str(REPO / "examples" / "data" / "hourly_synthetic.csv"),
                "--output",
                str(output),
                "--horizon",
                "24",
                "--model",
                "seasonal-naive",
                "--quiet",
            ],
            cwd=outside,
            env=env,
        )
        with output.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 24 or rows[0]["timestamp"] != "2026-03-30 00:00:00":
            raise SystemExit("FAILED: unexpected forecast.csv content")
        print(f"cli     forecast of the sample CSV wrote {len(rows)} rows")

        has_checkpoint = bool(env.get("PREDICTAI_TSFM_CHECKPOINT"))
        tsfm1 = run(
            [
                cli,
                "forecast",
                "--input",
                str(REPO / "examples" / "data" / "hourly_synthetic.csv"),
                "--output",
                str(outside / "tsfm1.csv"),
                "--horizon",
                "24",
                "--context-length",
                "max",
            ],
            cwd=outside,
            env=env,
            check=False,
        )
        if has_checkpoint:
            if tsfm1.returncode != 0:
                raise SystemExit(f"FAILED: TSFM-1 forecast failed:\n{tsfm1.stderr}")
            print("tsfm-1  forecast of the sample CSV succeeded with the configured checkpoint")
        else:
            if tsfm1.returncode != 4 or "No checkpoint was given" not in tsfm1.stderr:
                raise SystemExit(
                    f"FAILED: expected exit code 4 without a checkpoint, got "
                    f"{tsfm1.returncode}:\n{tsfm1.stderr}"
                )
            print("tsfm-1  NOT VERIFIED: no checkpoint configured; the command failed with the")
            print("        documented error and exit code 4 instead of substituting a forecast")
        print("ok")
        return 0
    finally:
        if args.keep:
            print(f"kept {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
