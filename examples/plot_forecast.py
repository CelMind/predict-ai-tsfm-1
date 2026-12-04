"""Plot a forecast against held-out observations.

    pip install ".[plot]"
    python examples/plot_forecast.py --model seasonal-naive

The last ``--horizon`` observations of the bundled synthetic hourly series are held out,
the rest is forecast, and the figure shows the four things a reader needs to tell apart:
the observed history, the forecast boundary, the forecast with its prediction interval, and
the held-out values. The legend names the forecaster that produced the numbers.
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
    parser.add_argument("--horizon", default=48, type=int)
    parser.add_argument("--output", default=HERE / "outputs" / "plot_forecast.png", type=Path)
    add_model_arguments(parser)
    args = parser.parse_args(argv)

    try:
        import matplotlib

        matplotlib.use("Agg")  # write a file; no display needed
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("error: this example needs Matplotlib: pip install '.[plot]'")

    series = tsfm.read_csv(HERE / "data" / "hourly_synthetic.csv")[0]
    history = series.head(len(series) - args.horizon)
    held_out = series.values[-args.horizon :]

    forecaster = forecaster_from_args(args)
    forecast = forecaster.forecast(history, args.horizon, context_length="max")

    ax = tsfm.plot_forecast(
        history,
        forecast,
        actual=held_out,
        max_history=7 * 24,
        title="Synthetic hourly series (examples/data/hourly_synthetic.csv)",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(args.output, dpi=150)
    plt.close(ax.figure)

    lower, upper = forecast.interval(0.8)
    inside = ((lower[0] <= held_out) & (held_out <= upper[0])).mean()
    print(f"forecaster: {forecast.model}")
    print(f"held-out values inside the 80% interval: {inside:.0%} of {args.horizon}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except tsfm.TSFMError as error:
        sys.exit(f"error: {error}")
