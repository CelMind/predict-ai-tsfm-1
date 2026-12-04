"""Forecast several independent series of different lengths in one call.

    python examples/batch_forecast.py --model seasonal-naive

Each series is forecast from its own history only; a batch is not a multivariate model.
The result has one row per input series, in input order, under the same identifiers.

Memory: TSFM-1 processes ``--batch-size`` series per forward pass, so peak memory grows with
the batch size times the longest history in a batch. If a device runs out of memory, lower
``--batch-size`` or pass a ``context_length``; neither changes which series are forecast.
The baselines ignore the batch size.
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
    parser.add_argument("--horizon", default=14, type=int)
    parser.add_argument("--output", default=HERE / "outputs" / "batch_forecast.csv", type=Path)
    add_model_arguments(parser)
    args = parser.parse_args(argv)

    stores = tsfm.read_csv(
        HERE / "data" / "daily_sales_synthetic.csv",
        timestamp_col="date",
        target_col="units",
        id_col="store",
    )
    # Histories may differ in length: here one store only has its last 60 days.
    series = tsfm.SeriesCollection(
        item.tail(60) if item.id == "airport" else item for item in stores
    )
    print("input :", {item.id: len(item) for item in series})

    forecaster = forecaster_from_args(args)
    forecast = forecaster.forecast(series, args.horizon, context_length="max")

    assert forecast.ids == series.ids  # identities and order are preserved
    print("output:", dict.fromkeys(forecast.ids, forecast.horizon))
    print(f"forecaster: {forecast.model}")
    for row, series_id in enumerate(forecast.ids):
        first = forecast.timestamps[row][0].date()
        print(f"  {series_id:8s} first step {first}  point {forecast.point[row, 0]:8.2f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    forecast.to_dataframe().to_csv(args.output, index=False)
    print(f"wrote {forecast.n_series * forecast.horizon} rows to {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except tsfm.TSFMError as error:
        sys.exit(f"error: {error}")
