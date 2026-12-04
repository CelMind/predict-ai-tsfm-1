"""Measure load time, forecast latency and peak memory of a forecaster.

    python benchmarks/measure_runtime.py --model seasonal-naive
    python benchmarks/measure_runtime.py --checkpoint DIR --device cuda --n-series 64 \
        --context 2048 --horizon 96 --batch-size 32

What is timed
    ``load_seconds``: one cold ``load_model`` call (file verification, network construction,
    weight loading, device placement). Not measured for baselines.
    ``forecast_seconds``: ``forecast()`` end to end for the whole batch of series: input
    validation, preprocessing, inference and conversion of the result to NumPy on the host.
    Because the result is copied to host memory before the clock stops, pending accelerator
    work is included; no separate synchronisation call is needed. ``--warmup`` untimed calls
    come first, then ``--repeats`` timed calls; the median, minimum and maximum are reported.

Memory
    ``peak_rss_bytes`` is the high-water mark of the resident memory of the whole Python
    process (interpreter and libraries included), so compare runs rather than reading it as
    the model's footprint. On CUDA, ``peak_cuda_bytes`` is the peak of memory allocated by
    PyTorch tensors during the timed calls.

The inputs are seeded random walks. Latency does not depend on their values for a network
of fixed size, but it does depend on every setting recorded in the output: report them all.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

import predictai_tsfm as tsfm
from predictai_tsfm.cli import add_model_arguments, forecaster_from_args


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:  # not available on Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)  # macOS: bytes; Linux: KiB


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-series", default=8, type=int)
    parser.add_argument("--context", default=512, type=int, help="observations per series")
    parser.add_argument("--horizon", default=24, type=int)
    parser.add_argument("--warmup", default=2, type=int)
    parser.add_argument("--repeats", default=10, type=int)
    parser.add_argument("--freq", default="h")
    parser.add_argument("--output", default=None, type=Path, help="write the report as JSON")
    add_model_arguments(parser)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(0)
    series = np.cumsum(rng.normal(size=(args.n_series, args.context)), axis=1)

    started = time.perf_counter()
    forecaster = forecaster_from_args(args)
    load_seconds = time.perf_counter() - started

    cuda = isinstance(forecaster, tsfm.TSFMModel) and forecaster.device.startswith("cuda")
    for _ in range(args.warmup):
        forecaster.forecast(series, args.horizon, freq=args.freq)
    if cuda:
        import torch

        torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        forecaster.forecast(series, args.horizon, freq=args.freq)
        timings.append(time.perf_counter() - started)

    report: dict[str, Any] = {
        "forecaster": forecaster.name,
        "settings": {
            "n_series": args.n_series,
            "context": args.context,
            "horizon": args.horizon,
            "batch_size": getattr(forecaster, "batch_size", None),
            "device": getattr(forecaster, "device", None),
            "dtype": getattr(forecaster, "dtype", None),
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "load_seconds": round(load_seconds, 4) if args.model == "tsfm-1" else None,
        "forecast_seconds": {
            "median": round(statistics.median(timings), 6),
            "min": round(min(timings), 6),
            "max": round(max(timings), 6),
        },
        "peak_rss_bytes": _peak_rss_bytes(),
        "peak_cuda_bytes": None,
        "timing_boundary": "forecast() end to end, including validation, preprocessing and "
        "the copy of the result to host memory",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "numpy": _version("numpy"),
            "pandas": _version("pandas"),
            "torch": _version("torch"),
            "predictai-tsfm": tsfm.__version__,
        },
    }
    if cuda:
        import torch

        report["peak_cuda_bytes"] = int(torch.cuda.max_memory_allocated())
        report["environment"]["gpu"] = torch.cuda.get_device_name()

    text = json.dumps(report, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except tsfm.TSFMError as error:
        sys.exit(f"error: {error}")
