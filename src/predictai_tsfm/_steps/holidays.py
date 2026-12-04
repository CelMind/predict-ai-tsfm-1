"""Rule-based national public holiday calendars."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

A, B, C = 1, 2, 3

CNY: dict[int, tuple[int, int]] = {
    2005: (2, 9),
    2006: (1, 29),
    2007: (2, 18),
    2008: (2, 7),
    2009: (1, 26),
    2010: (2, 14),
    2011: (2, 3),
    2012: (1, 23),
    2013: (2, 10),
    2014: (1, 31),
    2015: (2, 19),
    2016: (2, 8),
    2017: (1, 28),
    2018: (2, 16),
    2019: (2, 5),
    2020: (1, 25),
    2021: (2, 12),
    2022: (2, 1),
    2023: (1, 22),
    2024: (2, 10),
    2025: (1, 29),
    2026: (2, 17),
    2027: (2, 6),
    2028: (1, 26),
    2029: (2, 13),
    2030: (2, 3),
}

MON, TUE, WED, THU, FRI, SAT, SUN = range(7)
Rule = tuple[int, str, int, int, int, int, int]


def _r(
    cls: int, kind: str, a: int = 0, b: int = 0, c: int = 0, y0: int = 0, y1: int = 9999
) -> Rule:
    return (cls, kind, a, b, c, y0, y1)


_EVES = (_r(C, "fixed", 12, 24), _r(C, "fixed", 12, 31))
_XMAS = (_r(A, "fix", 12, 25), *_EVES)
_XMAS2 = (_r(A, "fix", 12, 25), _r(A, "fix", 12, 26), *_EVES)
_EASTER_MON = (_r(A, "easter", 1),)
_GOOD_FRI = (_r(A, "easter", -2),)
_ASC_WHIT = (_r(A, "easter", 39), _r(A, "easter", 50))

RULES: dict[str, tuple[Rule, ...]] = {
    "US": (
        _r(A, "fix", 1, 1),
        _r(A, "last", 5, MON),
        _r(A, "fix", 7, 4),
        _r(A, "nth", 9, MON, 1),
        _r(A, "nth", 11, THU, 4),
        *_XMAS,
        _r(B, "nth", 1, MON, 3),
        _r(B, "nth", 2, MON, 3),
        _r(B, "fix", 6, 19, 0, 2021),
        _r(B, "nth", 10, MON, 2),
        _r(B, "fix", 11, 11),
    ),
    "CA": (
        _r(A, "fix", 1, 1),
        *_GOOD_FRI,
        _r(A, "fix", 7, 1),
        _r(A, "nth", 9, MON, 1),
        *_XMAS,
        _r(B, "onbefore", 5, 24, MON),
        _r(B, "nth", 8, MON, 1),
        _r(B, "nth", 10, MON, 2),
        _r(B, "fix", 11, 11),
        _r(B, "fix", 12, 26),
    ),
    "GB": (
        _r(A, "fix", 1, 1),
        *_GOOD_FRI,
        *_EASTER_MON,
        _r(A, "nth", 5, MON, 1),
        _r(A, "last", 5, MON),
        _r(A, "last", 8, MON),
        *_XMAS2,
    ),
    "IE": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 3, 17),
        *_EASTER_MON,
        _r(A, "nth", 5, MON, 1),
        _r(A, "nth", 6, MON, 1),
        _r(A, "nth", 8, MON, 1),
        _r(A, "last", 10, MON),
        *_XMAS2,
        _r(B, "easter", -2),
        _r(B, "nth", 2, MON, 1, 2023),
    ),
    "DE": (
        _r(A, "fix", 1, 1),
        *_GOOD_FRI,
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        *_ASC_WHIT,
        _r(A, "fix", 10, 3),
        *_XMAS2,
        _r(B, "fix", 1, 6),
        _r(B, "easter", 60),
        _r(B, "fix", 8, 15),
        _r(B, "fix", 10, 31),
        _r(B, "fix", 11, 1),
    ),
    "FR": (
        _r(A, "fix", 1, 1),
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 5, 8),
        *_ASC_WHIT,
        _r(A, "fix", 7, 14),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 11, 1),
        _r(A, "fix", 11, 11),
        *_XMAS,
    ),
    "ES": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 6),
        *_GOOD_FRI,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 10, 12),
        _r(A, "fix", 11, 1),
        _r(A, "fix", 12, 6),
        _r(A, "fix", 12, 8),
        *_XMAS,
        _r(B, "easter", -3),
    ),
    "PT": (
        _r(A, "fix", 1, 1),
        *_GOOD_FRI,
        _r(A, "fix", 4, 25),
        _r(A, "fix", 5, 1),
        _r(A, "fix", 6, 10),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 10, 5),
        _r(A, "fix", 11, 1),
        _r(A, "fix", 12, 1),
        _r(A, "fix", 12, 8),
        *_XMAS,
        _r(B, "easter", 60),
        _r(B, "easter", -47),
    ),
    "IT": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 6),
        *_EASTER_MON,
        _r(A, "fix", 4, 25),
        _r(A, "fix", 5, 1),
        _r(A, "fix", 6, 2),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 11, 1),
        _r(A, "fix", 12, 8),
        *_XMAS2,
    ),
    "NL": (
        _r(A, "fix", 1, 1),
        *_EASTER_MON,
        _r(A, "fix", 4, 27, 0, 2014),
        _r(A, "fix", 4, 30, 0, 0, 2013),
        *_ASC_WHIT,
        *_XMAS2,
        _r(B, "easter", -2),
        _r(B, "fix", 5, 5),
    ),
    "BE": (
        _r(A, "fix", 1, 1),
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        *_ASC_WHIT,
        _r(A, "fix", 7, 21),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 11, 1),
        _r(A, "fix", 11, 11),
        *_XMAS,
    ),
    "AT": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 6),
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        *_ASC_WHIT,
        _r(A, "easter", 60),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 10, 26),
        _r(A, "fix", 11, 1),
        _r(A, "fix", 12, 8),
        *_XMAS2,
    ),
    "CH": (
        _r(A, "fix", 1, 1),
        *_GOOD_FRI,
        *_EASTER_MON,
        *_ASC_WHIT,
        _r(A, "fix", 8, 1),
        *_XMAS2,
        _r(B, "fix", 1, 2),
        _r(B, "fix", 5, 1),
    ),
    "SE": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 6),
        *_GOOD_FRI,
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "easter", 39),
        _r(A, "fix", 6, 6),
        *_XMAS2,
        _r(B, "onbefore", 6, 25, FRI),
        _r(B, "fix", 12, 24),
        _r(B, "fix", 12, 31),
    ),
    "NO": (
        _r(A, "fix", 1, 1),
        _r(A, "easter", -3),
        *_GOOD_FRI,
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 5, 17),
        *_ASC_WHIT,
        *_XMAS2,
    ),
    "DK": (
        _r(A, "fix", 1, 1),
        _r(A, "easter", -3),
        *_GOOD_FRI,
        *_EASTER_MON,
        *_ASC_WHIT,
        *_XMAS2,
        _r(B, "easter", 26, 0, 0, 0, 2023),
        _r(B, "fix", 6, 5),
    ),
    "FI": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 6),
        *_GOOD_FRI,
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "easter", 39),
        _r(A, "fix", 12, 6),
        *_XMAS2,
        _r(B, "onbefore", 6, 25, FRI),
        _r(B, "fix", 12, 24),
    ),
    "PL": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 6, 0, 2011),
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 5, 3),
        _r(A, "easter", 60),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 11, 1),
        _r(A, "fix", 11, 11),
        *_XMAS2,
    ),
    "CZ": (
        _r(A, "fix", 1, 1),
        _r(A, "easter", -2, 0, 0, 2016),
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 5, 8),
        _r(A, "fix", 7, 5),
        _r(A, "fix", 7, 6),
        _r(A, "fix", 9, 28),
        _r(A, "fix", 10, 28),
        _r(A, "fix", 11, 17),
        _r(A, "fix", 12, 24),
        *_XMAS2,
    ),
    "SK": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 6),
        *_GOOD_FRI,
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 5, 8),
        _r(A, "fix", 7, 5),
        _r(A, "fix", 8, 29),
        _r(A, "fix", 9, 1),
        _r(A, "fix", 9, 15),
        _r(A, "fix", 11, 1),
        _r(A, "fix", 11, 17),
        _r(A, "fix", 12, 24),
        *_XMAS2,
    ),
    "HU": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 3, 15),
        _r(A, "easter", -2, 0, 0, 2017),
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "easter", 50),
        _r(A, "fix", 8, 20),
        _r(A, "fix", 10, 23),
        _r(A, "fix", 11, 1),
        *_XMAS2,
    ),
    "SI": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 2),
        _r(A, "fix", 2, 8),
        *_EASTER_MON,
        _r(A, "fix", 4, 27),
        _r(A, "fix", 5, 1),
        _r(A, "fix", 5, 2),
        _r(A, "fix", 6, 25),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 10, 31),
        _r(A, "fix", 11, 1),
        *_XMAS2,
    ),
    "LU": (
        _r(A, "fix", 1, 1),
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 5, 9, 0, 2019),
        *_ASC_WHIT,
        _r(A, "fix", 6, 23),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 11, 1),
        *_XMAS2,
    ),
    "EE": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 2, 24),
        *_GOOD_FRI,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 6, 23),
        _r(A, "fix", 6, 24),
        _r(A, "fix", 8, 20),
        _r(A, "fix", 12, 24),
        *_XMAS2,
    ),
    "LV": (
        _r(A, "fix", 1, 1),
        *_GOOD_FRI,
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 5, 4),
        _r(A, "fix", 6, 23),
        _r(A, "fix", 6, 24),
        _r(A, "fix", 11, 18),
        _r(A, "fix", 12, 24),
        *_XMAS2,
        _r(A, "fix", 12, 31),
    ),
    "LT": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 2, 16),
        _r(A, "fix", 3, 11),
        *_EASTER_MON,
        _r(A, "fix", 5, 1),
        _r(A, "fix", 6, 24),
        _r(A, "fix", 7, 6),
        _r(A, "fix", 8, 15),
        _r(A, "fix", 11, 1),
        _r(A, "fix", 11, 2, 0, 2020),
        _r(A, "fix", 12, 24),
        *_XMAS2,
    ),
    "BR": (
        _r(A, "fix", 1, 1),
        *_GOOD_FRI,
        _r(A, "fix", 4, 21),
        _r(A, "fix", 5, 1),
        _r(A, "fix", 9, 7),
        _r(A, "fix", 10, 12),
        _r(A, "fix", 11, 2),
        _r(A, "fix", 11, 15),
        *_XMAS,
        _r(B, "easter", -48),
        _r(B, "easter", -47),
        _r(B, "easter", 60),
    ),
    "MX": (
        _r(A, "fix", 1, 1),
        _r(A, "nth", 2, MON, 1),
        _r(A, "nth", 3, MON, 3),
        _r(A, "fix", 5, 1),
        _r(A, "fix", 9, 16),
        _r(A, "nth", 11, MON, 3),
        *_XMAS,
        _r(B, "easter", -3),
        _r(B, "easter", -2),
    ),
    "AU": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 26),
        *_GOOD_FRI,
        *_EASTER_MON,
        _r(A, "fix", 4, 25),
        *_XMAS2,
    ),
    "NZ": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 2),
        _r(A, "fix", 2, 6),
        *_GOOD_FRI,
        *_EASTER_MON,
        _r(A, "fix", 4, 25),
        _r(A, "nth", 6, MON, 1),
        _r(A, "nth", 10, MON, 4),
        *_XMAS2,
    ),
    "JP": (
        _r(A, "fix", 1, 1),
        _r(A, "fix", 1, 2),
        _r(A, "fix", 1, 3),
        _r(A, "nth", 1, MON, 2),
        _r(A, "fix", 2, 11),
        _r(A, "fix", 4, 29),
        _r(A, "fix", 5, 3),
        _r(A, "fix", 5, 4),
        _r(A, "fix", 5, 5),
        _r(A, "nth", 7, MON, 3),
        _r(A, "nth", 9, MON, 3),
        _r(A, "nth", 10, MON, 2),
        _r(A, "fix", 11, 3),
        _r(A, "fix", 11, 23),
        _r(B, "fix", 2, 23, 0, 2020),
        _r(B, "fix", 3, 21),
        _r(B, "fix", 8, 11, 0, 2016),
        _r(B, "fix", 9, 23),
    ),
    "CN": (
        _r(A, "fix", 1, 1),
        _r(A, "cny", -1),
        _r(A, "cny", 0),
        _r(A, "cny", 1),
        _r(A, "cny", 2),
        _r(A, "fix", 5, 1),
        _r(A, "fix", 10, 1),
        _r(A, "fix", 10, 2),
        _r(A, "fix", 10, 3),
        _r(B, "cny", 3),
        _r(B, "cny", 4),
        _r(B, "cny", 5),
        _r(B, "fix", 4, 5),
        _r(B, "fix", 5, 2),
        _r(B, "fix", 5, 3),
        _r(B, "fix", 10, 4),
        _r(B, "fix", 10, 5),
        _r(B, "fix", 10, 6),
        _r(B, "fix", 10, 7),
    ),
}

OBSERVED: dict[str, str] = {
    "US": "us",
    "CA": "next",
    "GB": "next",
    "IE": "next",
    "AU": "next",
    "NZ": "next",
    "ES": "sun",
    "JP": "sun",
}
COUNTRIES: tuple[str, ...] = tuple(RULES)
FIX, NTH, LAST, EASTER, MOVED = 1, 2, 3, 4, 5
_KIND: dict[str, int] = {
    "fix": FIX,
    "fixed": FIX,
    "nth": NTH,
    "last": LAST,
    "easter": EASTER,
    "onbefore": MOVED,
    "cny": MOVED,
}


def easter(year: int) -> np.datetime64:
    """Return Gregorian Easter Sunday for ``year``."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month = (h + el - 7 * m + 114) // 31
    day = (h + el - 7 * m + 114) % 31 + 1
    return np.datetime64(f"{year:04d}-{month:02d}-{day:02d}", "D")


def _day(year: int, month: int, day: int) -> int:
    return int(np.datetime64(f"{year:04d}-{month:02d}-{day:02d}", "D").astype(np.int64))


def _weekday(day: int) -> int:
    return (day + 3) % 7


def _date_of(rule: Rule, year: int) -> int | None:
    _, kind, a, b, c, y0, y1 = rule
    if not y0 <= year <= y1:
        return None
    if kind in ("fix", "fixed"):
        return _day(year, a, b)
    if kind == "nth":
        first = _day(year, a, 1)
        return first + (b - _weekday(first)) % 7 + 7 * (c - 1)
    if kind == "last":
        end = _day(year + (a == 12), a % 12 + 1, 1) - 1
        return end - (_weekday(end) - b) % 7
    if kind == "onbefore":
        d = _day(year, a, b)
        return d - (_weekday(d) - c) % 7
    if kind == "easter":
        return int(easter(year).astype(np.int64)) + a
    if kind == "cny":
        return _day(year, *CNY[year]) + a if year in CNY else None
    raise ValueError(f"unknown holiday rule {kind!r}")


@lru_cache(maxsize=512)
def _table(country: str, first_day: int, n_days: int) -> tuple[np.ndarray, np.ndarray]:
    if "+" in country:
        parts = [_table(c, first_day, n_days) for c in country.split("+")]
        shared = np.all([p[0] > 0 for p in parts], axis=0)
        same = np.all([p[1] == parts[0][1] for p in parts], axis=0)
        cls_of = np.where(shared, np.max([p[0] for p in parts], axis=0), 0).astype(np.int8)
        kind_of = np.where(shared, np.where(same, parts[0][1], MOVED), 0).astype(np.int8)
        cls_of.setflags(write=False)
        kind_of.setflags(write=False)
        return cls_of, kind_of
    rules = RULES[country]
    how = OBSERVED.get(country)
    cls_of = np.zeros(int(n_days), dtype=np.int8)
    kind_of = np.zeros(int(n_days), dtype=np.int8)
    y_first = (
        int(np.datetime64(int(first_day) - 7, "D").astype("datetime64[Y]").astype(np.int64)) + 1970
    )
    y_last = (
        int(
            np.datetime64(int(first_day) + int(n_days) + 7, "D")
            .astype("datetime64[Y]")
            .astype(np.int64)
        )
        + 1970
    )
    found: dict[int, tuple[int, int]] = {}
    for year in range(y_first, y_last + 1):
        moved: list[tuple[int, int]] = []
        for rule in rules:
            d = _date_of(rule, year)
            if d is None:
                continue
            cls, kind, wd = int(rule[0]), _KIND[rule[1]], _weekday(d)
            if rule[1] == "fix" and wd >= SAT:
                if how == "us":
                    d, kind = d + (-1 if wd == SAT else 1), MOVED
                elif how == "next" or (how == "sun" and wd == SUN):
                    moved.append((d, cls))
                    continue
            if d not in found or cls < found[d][0]:
                found[d] = (cls, kind)
        for d, cls in sorted(moved):
            d += 1
            while _weekday(d) >= SAT or d in found:
                d += 1
            found[d] = (cls, MOVED)
    for d, (cls, kind) in found.items():
        if 0 <= d - first_day < n_days:
            cls_of[d - first_day], kind_of[d - first_day] = cls, kind
    cls_of.setflags(write=False)
    kind_of.setflags(write=False)
    return cls_of, kind_of


def holiday_classes(country: str, first_day: int, n_days: int) -> np.ndarray:
    """Return holiday class array (0 = none, 1 = A, 2 = B, 3 = C) over ``n_days``."""
    return _table(country, int(first_day), int(n_days))[0]


def holiday_rules(country: str, first_day: int, n_days: int) -> np.ndarray:
    """Return holiday rule-kind array over ``n_days``."""
    return _table(country, int(first_day), int(n_days))[1]
