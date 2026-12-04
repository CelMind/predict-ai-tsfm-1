"""Generate the synthetic sample data used by the examples, the notebook and the smoke benchmark.

Both files are produced by the seeded formulas below and nothing else. They are not real
measurements, are free to redistribute with this repository, and are not evidence of
forecast accuracy on real data.

    python examples/data/make_sample_data.py          # rewrite the files
    python examples/data/make_sample_data.py --check  # verify the committed files
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 20261126


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    noise = np.empty(n)
    state = 0.0
    for i, shock in enumerate(rng.normal(0.0, sigma, n)):
        state = phi * state + shock
        noise[i] = state
    return noise


def hourly_synthetic() -> pd.DataFrame:
    """One hourly series, four weeks from Monday 2026-03-02 (672 rows).

    level 500 + daily cycle (two harmonics) + weekend drop + slow trend + AR(1) noise.
    """
    rng = np.random.default_rng(SEED)
    index = pd.date_range("2026-03-02", periods=24 * 28, freq="h")
    hour = index.hour.to_numpy()
    weekend = index.day_of_week.to_numpy() >= 5
    daily = 60 * np.sin(2 * np.pi * (hour - 9) / 24) + 25 * np.sin(4 * np.pi * (hour - 3) / 24)
    values = (
        500
        + daily
        - 45 * weekend
        + 0.05 * np.arange(index.size)
        + _ar1(rng, index.size, phi=0.7, sigma=6.0)
    )
    return pd.DataFrame(
        {"timestamp": index.strftime("%Y-%m-%d %H:%M:%S"), "target": np.round(values, 2)}
    )


def daily_sales_synthetic() -> pd.DataFrame:
    """Four daily series ("stores"), 26 weeks from Monday 2025-09-01 (728 rows).

    Each store: level * weekly profile * (1 + trend) with multiplicative noise, floored at 0.
    Rows are ordered by date, then store, so the series are interleaved in the file.
    """
    rng = np.random.default_rng(SEED + 1)
    index = pd.date_range("2025-09-01", periods=7 * 26, freq="D")
    weekday = index.day_of_week.to_numpy()
    profile = np.array([0.90, 0.85, 0.90, 1.00, 1.20, 1.45, 1.10])
    stores = {
        "north": (120.0, 0.0010),
        "harbour": (80.0, -0.0005),
        "central": (200.0, 0.0020),
        "airport": (45.0, 0.0000),
    }
    frames = []
    for name, (level, trend) in stores.items():
        noise = rng.normal(1.0, 0.07, index.size)
        units = level * profile[weekday] * (1 + trend * np.arange(index.size)) * noise
        frames.append(
            pd.DataFrame(
                {
                    "date": index.strftime("%Y-%m-%d"),
                    "store": name,
                    "units": np.round(np.maximum(units, 0.0), 1),
                    "_order": np.arange(index.size),
                }
            )
        )
    table = pd.concat(frames).sort_values(["_order"], kind="stable")
    return table.drop(columns="_order").reset_index(drop=True)


FILES = {
    "hourly_synthetic.csv": hourly_synthetic,
    "daily_sales_synthetic.csv": daily_sales_synthetic,
}


def render(frame: pd.DataFrame) -> str:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="verify the committed files instead of writing"
    )
    args = parser.parse_args()
    stale = []
    for name, build in FILES.items():
        path = HERE / name
        text = render(build())
        if args.check:
            if not path.is_file() or path.read_text() != text:
                stale.append(name)
        else:
            path.write_text(text)
            print(f"wrote {path} ({len(text.splitlines()) - 1} rows)")
    if stale:
        print(f"out of date: {', '.join(stale)}; run without --check", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
