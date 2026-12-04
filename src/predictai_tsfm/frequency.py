"""Default seasonal periods for common sampling frequencies.

The seasonal period ``m`` is used by the seasonal-naive baseline and as the scaling period of
MASE and SQL. The defaults below are a convention of this package, not a property of any model;
pass ``season_length`` explicitly whenever your data has a different dominant cycle.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["default_season_length"]

_MONTHLY = (
    pd.offsets.MonthBegin,
    pd.offsets.MonthEnd,
    pd.offsets.BusinessMonthBegin,
    pd.offsets.BusinessMonthEnd,
)
_QUARTERLY = (
    pd.offsets.QuarterBegin,
    pd.offsets.QuarterEnd,
    pd.offsets.BQuarterBegin,
    pd.offsets.BQuarterEnd,
)
_YEARLY = (
    pd.offsets.YearBegin,
    pd.offsets.YearEnd,
    pd.offsets.BYearBegin,
    pd.offsets.BYearEnd,
)


def _divide(cycle: int, n: int) -> int | None:
    """Steps of size ``n`` in a cycle of ``cycle`` base units, when that is a whole number."""
    return cycle // n if n > 0 and cycle % n == 0 else None


def default_season_length(freq: str | pd.offsets.BaseOffset | None) -> int | None:
    """Return this package's default seasonal period for a sampling frequency.

    ============================  =======================================  ================
    Frequency                     Seasonal period                          Example
    ============================  =======================================  ================
    minutes (``min``)             steps per day, when a whole number       ``15min`` -> 96
    hours (``h``)                 steps per day, when a whole number       ``h`` -> 24
    daily (``D``)                 7                                        ``D`` -> 7
    business daily (``B``)        5                                        ``B`` -> 5
    weekly (``W``)                1 (no seasonal period assumed)           ``W-SUN`` -> 1
    monthly (``MS``, ``ME``)      steps per year, when a whole number      ``MS`` -> 12
    quarterly (``QS``, ``QE``)    steps per year, when a whole number      ``QS`` -> 4
    yearly (``YS``, ``YE``)       1 (no seasonal period assumed)           ``YS`` -> 1
    ============================  =======================================  ================

    Args:
        freq: A pandas offset alias such as ``"h"`` or ``"15min"``, an offset object, or ``None``.

    Returns:
        The default seasonal period, or ``None`` when ``freq`` is ``None`` or has no default
        here (seconds and finer, multiples of days, steps that do not divide a day or a year).
        A caller that needs a period must then be given one explicitly.
    """
    if freq is None:
        return None
    offset = pd.tseries.frequencies.to_offset(freq)
    n = int(offset.n)
    if isinstance(offset, pd.offsets.Minute):
        return _divide(24 * 60, n)
    if isinstance(offset, pd.offsets.Hour):
        return _divide(24, n)
    if isinstance(offset, pd.offsets.Day):
        return 7 if n == 1 else None
    if isinstance(offset, pd.offsets.BusinessDay):
        return 5 if n == 1 else None
    if isinstance(offset, pd.offsets.Week):
        return 1
    if isinstance(offset, _MONTHLY):
        return _divide(12, n)
    if isinstance(offset, _QUARTERLY):
        return _divide(4, n)
    if isinstance(offset, _YEARLY):
        return 1
    return None
