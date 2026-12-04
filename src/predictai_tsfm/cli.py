"""Command-line interface: ``predictai-tsfm forecast`` and ``predictai-tsfm info``.

The command line is a thin layer over the Python interface: it reads a CSV file with
:func:`predictai_tsfm.read_csv`, forecasts with the selected forecaster and writes
:meth:`predictai_tsfm.Forecast.to_dataframe`. The helpers :func:`add_model_arguments` and
:func:`forecaster_from_args` are shared with the example and benchmark scripts.

Exit codes: 0 success; 1 unexpected error; 2 invalid command line; 3 invalid input data;
4 checkpoint missing, corrupt or incompatible, or unsupported device/dtype; 5 inference failed.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Literal

from predictai_tsfm._implementations import available_implementations
from predictai_tsfm._version import __version__
from predictai_tsfm.base import Forecaster
from predictai_tsfm.baselines import Naive, SeasonalNaive
from predictai_tsfm.checkpoint import CHECKPOINT_ENV_VAR, read_manifest, verify_files
from predictai_tsfm.errors import (
    CheckpointError,
    InferenceError,
    InputValidationError,
    TSFMError,
    UnsupportedConfigurationError,
)
from predictai_tsfm.io import csv_columns, read_csv
from predictai_tsfm.manifest import release_record
from predictai_tsfm.model import load_model

__all__ = [
    "EXIT_INFERENCE",
    "EXIT_INPUT",
    "EXIT_MODEL",
    "EXIT_OK",
    "EXIT_USAGE",
    "MODEL_CHOICES",
    "add_model_arguments",
    "exit_code_for",
    "forecaster_from_args",
    "main",
]

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_INPUT = 3
EXIT_MODEL = 4
EXIT_INFERENCE = 5

#: Values accepted by ``--model``.
MODEL_CHOICES: tuple[str, ...] = ("tsfm-1", "seasonal-naive", "naive")


def exit_code_for(error: TSFMError) -> int:
    """Map a package error to the documented process exit code."""
    if isinstance(error, InputValidationError):
        return EXIT_INPUT
    if isinstance(error, CheckpointError | UnsupportedConfigurationError):
        return EXIT_MODEL
    if isinstance(error, InferenceError):
        return EXIT_INFERENCE
    return 1


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def _context_length(text: str) -> int | Literal["max"]:
    if text == "max":
        return "max"
    try:
        return _positive_int(text)
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer or 'max', got {text!r}"
        ) from None


def _quantile_levels(text: str) -> tuple[float, ...]:
    try:
        levels = tuple(float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated numbers such as 0.1,0.5,0.9, got {text!r}"
        ) from None
    return levels


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that select and configure a forecaster to ``parser``."""
    group = parser.add_argument_group("forecaster")
    group.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="tsfm-1",
        help="forecaster to run: the TSFM-1 checkpoint, or a reference baseline that needs "
        "no weights (default: %(default)s)",
    )
    group.add_argument(
        "--checkpoint",
        metavar="DIR",
        help=f"TSFM-1 checkpoint directory (default: ${CHECKPOINT_ENV_VAR})",
    )
    group.add_argument(
        "--revision",
        metavar="REV",
        help="fail unless the checkpoint has this revision (tsfm-1 only)",
    )
    group.add_argument(
        "--device",
        default="cpu",
        help="cpu, cuda, cuda:<index> or mps; never changed for you (tsfm-1 only, "
        "default: %(default)s)",
    )
    group.add_argument(
        "--dtype",
        help="floating-point precision supported by the checkpoint (tsfm-1 only, default: "
        "the checkpoint's default)",
    )
    group.add_argument(
        "--batch-size",
        type=_positive_int,
        default=32,
        metavar="N",
        help="series per forward pass (tsfm-1 only, default: %(default)s)",
    )
    group.add_argument(
        "--allow-unpinned",
        action="store_true",
        help="accept a checkpoint revision this package version does not pin (tsfm-1 only)",
    )
    group.add_argument(
        "--season-length",
        type=_positive_int,
        metavar="M",
        help="seasonal period in steps for seasonal-naive (default: from the sampling "
        "frequency, e.g. 24 for hourly data)",
    )


def forecaster_from_args(args: argparse.Namespace) -> Forecaster:
    """Build the forecaster selected by the options of :func:`add_model_arguments`."""
    if args.model == "naive":
        return Naive()
    if args.model == "seasonal-naive":
        return SeasonalNaive(season_length=args.season_length)
    return load_model(
        "tsfm-1",
        checkpoint=args.checkpoint,
        revision=args.revision,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        allow_unpinned=args.allow_unpinned,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="predictai-tsfm",
        description="Forecast time series from CSV files with Predict.ai TSFM-1 or a "
        "reference baseline.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="{forecast,info}")

    forecast = commands.add_parser(
        "forecast",
        help="forecast every series of a CSV file and write the result as CSV",
        description="Read a long-format CSV file (one row per observation), forecast the "
        "next HORIZON steps of every series and write one row per series and step. Rows of "
        "a series must be in time order; timestamps must be regular. Input is validated, "
        "never repaired. Exit codes: 0 ok, 2 bad command line, 3 bad input data, "
        "4 checkpoint or device problem, 5 inference failed.",
    )
    data = forecast.add_argument_group("data")
    data.add_argument("--input", required=True, metavar="CSV", help="input file with a header row")
    data.add_argument(
        "--output", required=True, metavar="CSV", help="file to write the forecasts to"
    )
    data.add_argument(
        "--horizon",
        required=True,
        type=_positive_int,
        metavar="H",
        help="number of steps to forecast after the last observation of each series",
    )
    data.add_argument(
        "--target-col",
        default="target",
        metavar="NAME",
        help="column with the values to forecast (default: %(default)s)",
    )
    data.add_argument(
        "--timestamp-col",
        default="timestamp",
        metavar="NAME",
        help="column with the observation times, ISO 8601 unless --timestamp-format is given "
        "(default: %(default)s)",
    )
    data.add_argument(
        "--no-timestamps",
        action="store_true",
        help="the file has no timestamp column; rows are taken in file order",
    )
    data.add_argument(
        "--id-col",
        metavar="NAME",
        help="column identifying the series of each row; omit it for a single series",
    )
    data.add_argument(
        "--freq",
        metavar="ALIAS",
        help="sampling frequency as a pandas offset alias such as h, 15min, D, MS "
        "(default: inferred from the timestamps)",
    )
    data.add_argument(
        "--timestamp-format",
        metavar="FMT",
        help="strftime format of the timestamps, e.g. '%%d/%%m/%%Y %%H:%%M'",
    )
    data.add_argument(
        "--quantiles",
        type=_quantile_levels,
        metavar="LEVELS",
        help="comma-separated quantile levels to write, e.g. 0.1,0.5,0.9 (default: the "
        "forecaster's default levels)",
    )
    data.add_argument(
        "--context-length",
        type=_context_length,
        metavar="N|max",
        help="use only the most recent N observations of each series, or as many as the "
        "forecaster allows (default: all; too long a history is an error, not truncated)",
    )
    data.add_argument("--overwrite", action="store_true", help="replace OUTPUT if it exists")
    data.add_argument("--quiet", action="store_true", help="print errors only")
    add_model_arguments(forecast)

    info = commands.add_parser(
        "info",
        help="print version, release status and environment (useful in bug reports)",
        description="Print the package version, the TSFM-1 release status, the Python "
        "environment and, if a checkpoint is given, its manifest and file verification.",
    )
    info.add_argument(
        "--checkpoint",
        metavar="DIR",
        help=f"checkpoint directory to inspect (default: ${CHECKPOINT_ENV_VAR}, if set)",
    )
    return parser


def _installed(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "not installed"


def _cmd_info(args: argparse.Namespace) -> int:
    record = release_record()
    print(f"predictai-tsfm {__version__}")
    print(f"model: {record.display_name} ({record.model_id})")
    if record.status == "pending":
        print("release status: pending (no checkpoint revision has been released)")
    else:
        print(f"release status: released (default revision {record.default_revision})")
    implementations = ", ".join(available_implementations()) or "none"
    print(f"implementations in this package: {implementations}")
    print(f"python: {platform.python_version()} ({platform.python_implementation()})")
    print(f"platform: {platform.platform()}")
    versions = ", ".join(
        f"{name} {_installed(name)}"
        for name in ("numpy", "pandas", "torch", "safetensors", "matplotlib")
    )
    print(f"packages: {versions}")
    location = args.checkpoint or os.environ.get(CHECKPOINT_ENV_VAR)
    if not location:
        print("checkpoint: none given")
        return EXIT_OK
    directory = Path(location).expanduser()
    print(f"checkpoint: {directory}")
    manifest = read_manifest(directory)
    print(f"  model: {manifest.model_id}, revision: {manifest.revision}")
    print(f"  implementation: {manifest.implementation}, digest: {manifest.digest}")
    pinned = "yes" if manifest.revision in record.revisions else "no"
    print(f"  pinned by this package version: {pinned}")
    verify_files(directory, manifest)
    print(f"  files: {len(manifest.files)} verified against the manifest")
    return EXIT_OK


def _cmd_forecast(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    output = Path(args.output)
    if output.resolve() == Path(args.input).resolve():
        parser.error("--output must not be the input file")
    if output.exists() and not args.overwrite:
        parser.error(f"{output} exists; pass --overwrite to replace it")
    timestamp_col = None if args.no_timestamps else args.timestamp_col

    series = read_csv(
        args.input,
        timestamp_col=timestamp_col,
        target_col=args.target_col,
        id_col=args.id_col,
        freq=args.freq,
        timestamp_format=args.timestamp_format,
    )
    used = {timestamp_col, args.target_col, args.id_col}
    unused = [column for column in csv_columns(args.input) if column not in used]
    if unused and not args.quiet:
        print(f"note: columns not read: {', '.join(unused)}", file=sys.stderr)

    forecaster = forecaster_from_args(args)
    forecast = forecaster.forecast(
        series,
        args.horizon,
        quantile_levels=args.quantiles,
        context_length=args.context_length,
    )

    frame = forecast.to_dataframe()
    if args.id_col is None:
        frame = frame.drop(columns="series_id")
    else:
        frame = frame.rename(columns={"series_id": args.id_col})
    if timestamp_col is not None and "timestamp" in frame.columns:
        frame = frame.rename(columns={"timestamp": timestamp_col})
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    if not args.quiet:
        levels = ", ".join(f"{level:g}" for level in forecast.quantile_levels)
        print(
            f"Wrote {len(frame)} rows ({forecast.n_series} series x {forecast.horizon} steps) "
            f"to {output}\n"
            f"forecaster: {forecast.model}\n"
            f"point statistic: {forecast.point_statistic}; quantile levels: {levels}"
        )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            return _cmd_info(args)
        return _cmd_forecast(args, parser)
    except TSFMError as error:
        print(f"error: {error}", file=sys.stderr)
        return exit_code_for(error)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
