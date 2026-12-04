"""Bring your own CSV: read, validate, forecast and save.

The Python equivalent of the ``predictai-tsfm forecast`` command. Run it on the bundled
synthetic file, then point it at your own data:

    python examples/forecast_csv.py --model seasonal-naive
    python examples/forecast_csv.py --input my.csv --timestamp-col date --target-col sales \
        --id-col store --horizon 14 --output forecast.csv

The file must have one row per observation, rows of a series in time order, and regular
timestamps. Nothing is repaired: an unsorted, duplicated or irregular timestamp is an error
that names the series and the row.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import predictai_tsfm as tsfm
from predictai_tsfm.cli import add_model_arguments, forecaster_from_args

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=HERE / "data" / "hourly_synthetic.csv", type=Path)
    parser.add_argument("--timestamp-col", default="timestamp")
    parser.add_argument("--target-col", default="target")
    parser.add_argument("--id-col", default=None, help="omit for a file with one series")
    parser.add_argument("--freq", default=None, help="pandas offset alias; inferred if omitted")
    parser.add_argument("--horizon", default=24, type=int)
    parser.add_argument("--output", default=HERE / "outputs" / "forecast_csv.csv", type=Path)
    add_model_arguments(parser)
    args = parser.parse_args(argv)

    # 1. Read and validate. Identifiers stay text; series keep their order in the file.
    series = tsfm.read_csv(
        args.input,
        timestamp_col=args.timestamp_col,
        target_col=args.target_col,
        id_col=args.id_col,
        freq=args.freq,
    )
    print(f"read {len(series)} series from {args.input}")
    for item in series:
        print(f"  {item!r}, missing values: {item.n_missing}")

    # 2. Forecast. The same call works for TSFM-1 and for the baselines. History is never
    #    cut implicitly: "max" asks for as many recent observations as the forecaster reads.
    forecaster = forecaster_from_args(args)
    forecast = forecaster.forecast(series, args.horizon, context_length="max")

    # 3. Save one row per series and step, in the units of the input.
    table = forecast.to_dataframe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"forecaster: {forecast.model}; point column: {forecast.point_statistic}")
    print(f"wrote {len(table)} rows to {args.output}")
    print(table.head(3).to_string(index=False, float_format="{:.2f}".format))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except tsfm.TSFMError as error:
        sys.exit(f"error: {error}")
