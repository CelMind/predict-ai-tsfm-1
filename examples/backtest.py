"""Chronological backtest of a forecaster against the naive and seasonal-naive baselines.

    python examples/backtest.py --model seasonal-naive

For each of the last ``--windows`` windows the forecaster sees only the observations before
the window and is scored on the observations inside it. Reported per forecaster:

* MASE: point error relative to the in-sample seasonal-naive error (below 1 is better than it);
* SQL: the same scaling applied to the quantile (pinball) loss;
* coverage: share of outcomes inside the nominal 80 % interval (close to 0.80 is calibrated);
* relative / skill: geometric mean over series of MASE divided by the seasonal-naive MASE,
  and one minus that.

The data are synthetic, so the numbers demonstrate the procedure, not real-world accuracy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

import predictai_tsfm as tsfm
from predictai_tsfm.cli import add_model_arguments, forecaster_from_args

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizon", default=14, type=int)
    parser.add_argument("--windows", default=4, type=int)
    parser.add_argument("--output", default=HERE / "outputs" / "backtest_windows.csv", type=Path)
    add_model_arguments(parser)
    args = parser.parse_args(argv)

    series = tsfm.read_csv(
        HERE / "data" / "daily_sales_synthetic.csv",
        timestamp_col="date",
        target_col="units",
        id_col="store",
    )
    forecasters = {"naive": tsfm.Naive(), "seasonal-naive": tsfm.SeasonalNaive()}
    chosen = forecaster_from_args(args)
    if args.model == "tsfm-1":
        forecasters[chosen.name] = chosen

    results = {
        name: tsfm.backtest(
            forecaster,
            series,
            horizon=args.horizon,
            n_windows=args.windows,
            context_length="max",
        )
        for name, forecaster in forecasters.items()
    }

    first = next(iter(results.values())).windows
    print(
        f"{len(series)} series, {args.windows} windows of {args.horizon} steps, "
        f"first forecast starts {first['forecast_start'].min().date()}"
    )
    scores = pd.DataFrame({name: result.summary()["mean"] for name, result in results.items()}).T[
        ["mase", "sql", "coverage"]
    ]
    comparison = tsfm.compare(results, baseline="seasonal-naive", metric="mase")
    table = scores.join(comparison[["relative", "skill", "n_series", "n_excluded"]])
    print(table.round(3).to_string())

    windows = pd.concat(
        [result.windows.assign(model=name) for name, result in results.items()],
        ignore_index=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    windows.to_csv(args.output, index=False)
    print(f"wrote {len(windows)} window scores to {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except tsfm.TSFMError as error:
        sys.exit(f"error: {error}")
