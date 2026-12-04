"""Guarded special-date and national-holiday level adjustments."""

from __future__ import annotations

import dataclasses
import itertools
import math
import warnings
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from predictai_tsfm._architecture import interval_seconds
from predictai_tsfm._steps import holidays as hol
from predictai_tsfm._steps.holidays import COUNTRIES, easter, holiday_classes, holiday_rules

if TYPE_CHECKING:
    from predictai_tsfm._steps import StepForecaster, StepSeries

WEEKS = 4
MIN_ABS, K_SIGMA, MIN_EACH = 0.08, 3.0, 0.04
MIN_OCC = 2
NEAR_DAYS = 3
PERIOD_DAYS = 7
MAX_SPAN = 16
SHARE_WEEKEND_FIRST, SHARE_WEEKEND_LATER = 0.0, 0.5
MONTH_START = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365)
MIN_DAYS = 500
MIN_POSITIVE = 0.99
RHO_DEFAULT, RHO_MIN_DAYS = 0.5, 3
AFTER_MIN = 0.05
DEPTH_DAYS, DEPTH_RANGE = 5, (0.5, 2.0)
DEPTH_PRIOR = 0.03
DEPTH_HOLD, DEPTH_FADE = 3, 0.7
BT_ITEMS, BT_DAYS, BT_SPAN, BT_MIN_UNITS = 16, 6, 730, 4
BT_Z, BT_MAX_RATIO, BT_SD_FLOOR = 1.64, 0.95, 0.2
BT_PRIME_UNITS, BT_PRIME_ITEMS = 64, 64
BT_SURE_UNITS, BT_SURE_Z = 16, 3.0
MIN_DAYS_COUNTRY, POOLED_MIN_OCC, POOLED_SHARE = 150, 2, 0.75
COUNTRY_MIN_OCC, COUNTRY_STRANGER, COUNTRY_ITEMS, COUNTRY_AGREE = 3, 0.5, 32, 0.75
COUNTRY_QUORUM = 1.0 / 3.0
COUNTRY_SEEN, COUNTRY_TAIL, COUNTRY_P = 0.7, 0.05, 0.01
COUNTRY_MARGIN, COUNTRY_NEAR = 1.0, 4
TIPPED_SHARE = 0.5
POOLED_FLATTEN = True
GAP_AFTER = 1
WK, SAT, SUN = 0, 1, 2


@lru_cache(maxsize=256)
def calendar(
    first_day: int, n_days: int, country: str | None = None
) -> tuple[tuple[tuple[tuple[Any, ...], ...], ...], np.ndarray]:
    """Build calendar key sets and weekday kinds over ``n_days`` starting at ``first_day``."""
    hol_arr = holiday_classes(country, first_day, n_days) if country else None
    days = np.arange(first_day, first_day + n_days).astype("datetime64[D]")
    months = days.astype("datetime64[M]")
    year = days.astype("datetime64[Y]").astype(np.int64) + 1970
    month = months.astype(np.int64) % 12 + 1
    dom = (days - months.astype("datetime64[D]")).astype(np.int64) + 1
    in_month = (
        (months + np.timedelta64(1, "M")).astype("datetime64[D]") - months.astype("datetime64[D]")
    ).astype(np.int64)
    wd = (days.astype(np.int64) + 3) % 7
    kind = np.where(wd == 5, SAT, np.where(wd == 6, SUN, WK)).astype(np.int8)
    sunday = {int(y): int(easter(int(y)).astype(np.int64)) for y in np.unique(year)}
    keys: list[tuple[tuple[Any, ...], ...]] = []
    for i in range(n_days):
        mo, d, w = int(month[i]), int(dom[i]), int(wd[i])
        k: list[tuple[Any, ...]] = [("fix", mo, d), ("nth", mo, w, (d - 1) // 7 + 1)]
        if d + 7 > int(in_month[i]):
            k.append(("last", mo, w))
        off = first_day + i - sunday[int(year[i])]
        if -3 <= off <= 60:
            k.append(("easter", off))
        if hol_arr is not None and hol_arr[i]:
            k.append(("hol", int(hol_arr[i])))
        keys.append(tuple(k))
    return tuple(keys), kind


def _at_least(n: int, k: int, p: float) -> float:
    return float(
        sum(math.comb(n, j) * p**j * (1.0 - p) ** (n - j) for j in range(max(0, k), n + 1))
    )


class DayTable:
    """Per-day deviation table and recurring special-date estimator for one target channel."""

    def __init__(
        self, y: np.ndarray, dates: np.ndarray, steps_per_day: int, country: str | None = None
    ) -> None:
        T = int(y.shape[0])
        day = dates.astype("datetime64[D]")
        d_int = day.astype(np.int64)
        self.first = int(d_int[0])
        self.di = d_int - self.first
        if self.di.size > 1 and bool(np.any(np.diff(self.di) < 0)):
            raise ValueError("timestamps go backwards")
        sec = (dates.astype("datetime64[s]") - day.astype("datetime64[s]")).astype(np.int64)
        self.per_day = max(1, int(steps_per_day))
        self.bins = int(min(24, self.per_day))
        self.bi = np.minimum(sec * self.bins // 86400, self.bins - 1)
        self.T, self.n_days, self.last_day = T, int(self.di[-1]) + 1, int(self.di[T - 1])
        self.starts = np.searchsorted(self.di, np.arange(self.n_days + 1))
        ok = np.isfinite(y)
        flat = (self.di[:T] * self.bins + self.bi[:T])[ok]
        size = self.n_days * self.bins
        tot = np.bincount(flat, weights=y[ok], minlength=size).reshape(self.n_days, self.bins)
        cnt = np.bincount(flat, minlength=size).reshape(self.n_days, self.bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        around = np.full((2 * WEEKS, self.n_days, self.bins), np.nan)
        for k in range(1, WEEKS + 1):
            if 7 * k < self.n_days:
                around[2 * k - 2, 7 * k :] = mean[: -7 * k]
                around[2 * k - 1, : -7 * k] = mean[7 * k :]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            level = np.nanmedian(around, axis=0)
        level[np.isfinite(around).sum(axis=0) < 3] = np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            self.dev = np.where(
                (mean > 0) & (level > 0), np.clip(np.log(mean / level), -1.5, 1.5), np.nan
            )
        enough = np.isfinite(self.dev).sum(axis=1) >= max(1, self.bins // 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.day_dev = np.where(enough, np.nanmean(self.dev, axis=1), np.nan)
        self.country = country
        self.keys, self.kind = calendar(self.first, self.n_days, country)
        v = self.day_dev[np.isfinite(self.day_dev)]
        if v.size >= 60:
            low, high = np.percentile(v, [16.0, 84.0])
            self.sigma = float(1.4826 * np.median(np.abs(v - np.median(v))))
            self.width = float(max(self.sigma, 0.5 * (high - low)))
        else:
            self.sigma = self.width = float("nan")
        self._fits: dict[int, dict[Any, Any]] = {}

    def best_country(self) -> tuple[str | None, float]:
        """Infer national holiday calendar from historical weekday deviations."""
        if not (np.isfinite(self.sigma) and self.sigma > 0):
            return None, 0.0
        last = self.last_day + 1
        weekday = self.kind[:last] == WK
        seen = np.isfinite(self.day_dev[:last]) & weekday
        ordinary = self.day_dev[:last][seen]
        scores: dict[str, float] = {}
        for c in COUNTRIES:
            listed = weekday & (holiday_classes(c, self.first, self.n_days)[:last] == hol.A)
            days = np.flatnonzero(seen & listed)
            if days.size < COUNTRY_SEEN * int(listed.sum()):
                continue
            s = self._pooled([int(d) for d in days])
            if s is None or s["n"] < COUNTRY_MIN_OCC:
                continue
            side = float(np.sign(np.median(self.day_dev[days])))
            bar = float(np.quantile(side * ordinary, 1.0 - COUNTRY_TAIL))
            hits = int(np.sum(side * self.day_dev[days] >= bar))
            if _at_least(int(days.size), hits, COUNTRY_TAIL) > COUNTRY_P / len(COUNTRIES):
                continue
            x = self.day_dev[days]
            med = float(np.median(x))
            kept = (np.sign(x) == np.sign(med)) & (np.abs(x) >= max(MIN_EACH, self.width))
            scores[c] = float(np.sum(np.clip(x / med, -1.0, 1.5))) - COUNTRY_STRANGER * float(
                np.sum(~kept)
            )
        if not scores:
            return None, 0.0
        top = max(scores.values())
        near = sorted(
            (c for c, v in scores.items() if v >= top - COUNTRY_MARGIN), key=lambda c: -scores[c]
        )[:COUNTRY_NEAR]
        return "+".join(sorted(near)), top

    def _pooled(self, days: list[int]) -> dict[str, Any] | None:
        n = len(days)
        if n < POOLED_MIN_OCC:
            return None
        x = self.day_dev[days]
        med = float(np.median(x))
        least = max(MIN_EACH, self.width)
        agree = (np.sign(x) == np.sign(med)) & (np.abs(x) >= least)
        if abs(med) < max(MIN_ABS, K_SIGMA * self.sigma) or float(np.mean(agree)) < POOLED_SHARE:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            profile = np.nanmedian(self.dev[days], axis=0)
        profile = np.where(np.isfinite(profile), profile, med)
        if self.bins >= 12:
            profile = (np.roll(profile, 1) + profile + np.roll(profile, -1)) / 3.0
        spread = (
            1.4826 * float(np.median(np.abs(x - med)))
            if n >= 3
            else abs(float(x[0] - x[-1])) / 1.128
        )
        spread = max(spread, self.width)
        keep = med * med / (med * med + (np.pi / 2.0) * spread * spread / n)
        return {"n": n, "effect": med * keep, "profile": profile * keep}

    def _special(self, days: list[int], side: float = 0.0) -> dict[str, Any] | None:
        n = len(days)
        if n < (1 if side else MIN_OCC):
            return None
        x = self.day_dev[days]
        med = float(np.median(x))
        if not bool(np.all(np.sign(x) == np.sign(med))):
            return None
        least = max(MIN_EACH, self.width)
        if side:
            if np.sign(med) != np.sign(side) or abs(med) < least:
                return None
        elif abs(med) < max(MIN_ABS, K_SIGMA * self.sigma) or float(np.min(np.abs(x))) < least:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            profile = np.nanmedian(self.dev[days], axis=0)
        profile = np.where(np.isfinite(profile), profile, med)
        if self.bins >= 12:
            profile = (np.roll(profile, 1) + profile + np.roll(profile, -1)) / 3.0
        spread = (
            1.4826 * float(np.median(np.abs(x - med)))
            if n >= 3
            else abs(float(x[0] - x[-1])) / 1.128
        )
        spread = max(spread, self.width)
        keep = med * med / (med * med + (np.pi / 2.0) * spread * spread / n)
        return {"n": n, "effect": med * keep, "profile": profile * keep}

    @staticmethod
    def _seasons(out: dict[Any, Any]) -> set[tuple[Any, ...]]:
        season: set[tuple[Any, ...]] = set()
        for family, ring in (("fix", 365), ("easter", 0)):
            place = {
                (MONTH_START[k[1] - 1] + k[2] - 1 if ring else k[1]): k
                for k in out
                if isinstance(k, tuple)
                and k[0] == family
                and not (ring and (k[1], k[2]) == (2, 29))
            }
            pts = sorted(p for p, k in place.items() if abs(out[k]["effect"]) >= MIN_ABS)
            if not pts:
                continue
            groups = [[pts[0]]]
            for p in pts[1:]:
                if p - groups[-1][-1] <= NEAR_DAYS:
                    groups[-1].append(p)
                else:
                    groups.append([p])
            if ring and len(groups) > 1 and pts[0] + ring - pts[-1] <= NEAR_DAYS:
                groups[0] = groups.pop() + groups[0]
            inside: set[int] = set()
            for g in groups:
                span = ((g[-1] - g[0]) % ring if ring else g[-1] - g[0]) + 1
                if span > MAX_SPAN or (ring and len(groups) == 1 and len(g) > MAX_SPAN):
                    inside.update((g[0] + j) % ring if ring else g[0] + j for j in range(span))
            for p, k in place.items():
                if p in inside:
                    season.add(k)
                elif (
                    ring
                    and inside
                    and min(min((p - q) % ring, (q - p) % ring) for q in inside) <= 7 * WEEKS
                ):
                    del out[k]
        for k in season:
            del out[k]
        return season

    def _between(self, out: dict[Any, Any], occ: dict[tuple[Any, ...], list[int]]) -> None:
        fixed = {
            MONTH_START[k[1] - 1] + k[2] - 1: v
            for k, v in out.items()
            if isinstance(k, tuple) and k[0] == "fix" and (k[1], k[2]) != (2, 29)
        }
        offsets = {k[1]: v for k, v in out.items() if isinstance(k, tuple) and k[0] == "easter"}
        added: dict[tuple[Any, ...], dict[str, Any]] = {}
        for found, ring in ((fixed, 365), (offsets, 0)):

            def at(p: int, ring_sz: int = ring) -> int:
                return p % ring_sz if ring_sz else p

            places = {at(q + step) for q in found for step in range(1, PERIOD_DAYS)} - set(found)
            for p in sorted(places):
                if not ring and not -3 <= p <= 60:
                    continue
                db = next((j for j in range(1, PERIOD_DAYS) if at(p - j) in found), None)
                da = next((j for j in range(1, PERIOD_DAYS) if at(p + j) in found), None)
                if db is None or da is None or db + da > PERIOD_DAYS:
                    continue
                before, after = found[at(p - db)], found[at(p + da)]
                if before["effect"] * after["effect"] <= 0:
                    continue
                if ring:
                    month = max(m for m in range(12) if MONTH_START[m] <= p)
                    key: tuple[Any, ...] = ("fix", month + 1, p - MONTH_START[month] + 1)
                else:
                    key = ("easter", p)
                days = occ.get(key, [])
                if days:
                    s = self._special(days, side=before["effect"])
                elif max(db, da) <= NEAR_DAYS:
                    s = {"n": 0, "effect": 0.0, "profile": np.zeros(self.bins), "unknown": True}
                else:
                    s = None
                if s is not None:
                    added[key] = {
                        **s,
                        "between": True,
                        "key": key,
                        "last": days[-1] if days else -1,
                    }
        out.update(added)

    def fit(self, upto: int | None = None) -> dict[Any, Any]:
        """Fit recurring special-date effects from history before ``upto``."""
        last = self.last_day + 1 if upto is None else min(int(upto), self.last_day + 1)
        if last in self._fits:
            return self._fits[last]
        out: dict[Any, Any] = {
            "rho": {SAT: RHO_DEFAULT, SUN: RHO_DEFAULT},
            "period": np.zeros(self.n_days, dtype=bool),
            "after": (np.zeros(self.bins), np.zeros(self.bins)),
        }
        self._fits[last] = out
        if not (np.isfinite(self.sigma) and self.sigma > 0):
            return out
        seen = np.isfinite(self.day_dev[:last])
        occ: dict[tuple[Any, ...], list[int]] = {}
        for day in np.flatnonzero(seen):
            weekday = self.kind[day] == WK
            for k in self.keys[day]:
                if weekday or k[0] == "easter":
                    occ.setdefault(k, []).append(int(day))
        for key, days in occ.items():
            if key[0] in ("fix", "easter"):
                s = self._special(days)
                if s is not None:
                    out[key] = {**s, "key": key, "last": days[-1]}
        rest = {k: out.pop(k) for k in ("rho", "period", "after")}
        self._between(out, occ)
        season = self._seasons(out)
        marked = np.array(
            [any(k in out for k in ks if k[0] in ("fix", "easter")) for ks in self.keys], dtype=bool
        )
        others = np.convolve(marked, np.ones(2 * NEAR_DAYS + 1), mode="same") - marked
        out.update(rest)
        out["period"] = others > 0.5
        near = marked | out["period"]
        if season:
            inside = np.array([any(k in season for k in ks) for ks in self.keys], dtype=float)
            near |= np.convolve(inside, np.ones(2 * 7 * WEEKS + 1), mode="same") > 0.5
        for key, days in occ.items():
            if key[0] in ("nth", "last"):
                far = [d for d in days if not near[d]]
                s = self._special(far)
                if s is not None:
                    out[key] = {**s, "key": key, "last": far[-1]}
        pooled = False
        if self.country:
            rule = holiday_rules(self.country, self.first, self.n_days)
            names = {
                hol.FIX: ("fix",),
                hol.NTH: ("nth",),
                hol.LAST: ("last",),
                hol.EASTER: ("easter",),
            }
            out["settled"] = {
                int(d)
                for d in np.flatnonzero(rule)
                if any(
                    len(occ.get(k, ())) >= MIN_OCC
                    for k in self.keys[d]
                    if k[0] in names.get(int(rule[d]), ())
                )
            }
        for key, days in occ.items():
            if key[0] == "hol":
                bare = [
                    d for d in days if d not in out["settled"] and self.effect_of(d, out) is None
                ]
                s = self._pooled(bare)
                if s is not None:
                    out[key], pooled = {**s, "key": key, "last": bare[-1]}, True
        if pooled:
            carried = np.array(
                [self.effect_of(d, out) is not None for d in range(self.n_days)], dtype=bool
            )
            listed = (
                np.array(
                    [any(k[0] == "hol" and k in out for k in ks) for ks in self.keys], dtype=bool
                )
                & carried
            )
            out["period"] = out["period"] | (
                np.convolve(carried, np.ones(2 * NEAR_DAYS + 1), mode="same") - carried > 0.5
            )
            assert self.country is not None
            more = holiday_classes(self.country, self.first, self.n_days + PERIOD_DAYS)[
                self.n_days :
            ]
            ahead = np.array(
                [
                    c > 0 and ("hol", int(c)) in out and (self.first + self.n_days + j + 3) % 7 < 5
                    for j, c in enumerate(more)
                ],
                dtype=bool,
            )
            far_arr, sure = np.concatenate([carried, ahead]), np.concatenate([listed, ahead])
            gaps: set[int] = set()
            for a, b in itertools.pairwise(np.flatnonzero(far_arr)):
                if 1 < b - a <= PERIOD_DAYS and (sure[a] or sure[b]):
                    gaps.update(range(int(a) + 1, int(b)))
            for d in np.flatnonzero(sure):
                gaps.update(int(d) + j for j in range(1, GAP_AFTER + 1))
                if (self.first + int(d) + 3) % 7 == 1:
                    gaps.add(int(d) - 1)
            for d_idx in sorted(gaps):
                if 0 <= d_idx < self.n_days and not carried[d_idx]:
                    out[("gap", d_idx)] = {
                        "n": 0,
                        "effect": 0.0,
                        "profile": np.zeros(self.bins),
                        "unknown": True,
                        "between": True,
                        "key": ("gap", d_idx),
                        "last": -1,
                    }
        if self.country:
            classes = holiday_classes(self.country, self.first, self.n_days)
            for d_f in range(last, self.n_days):
                if (
                    classes[d_f]
                    and self.kind[d_f] == WK
                    and d_f not in out["settled"]
                    and self.effect_of(d_f, out) is None
                ):
                    out[("gap", d_f)] = {
                        "n": 0,
                        "effect": 0.0,
                        "profile": np.zeros(self.bins),
                        "unknown": True,
                        "between": True,
                        "key": ("gap", d_f),
                        "last": -1,
                    }
        for kind in (SAT, SUN):
            num = den = 0.0
            n = 0
            for day in np.flatnonzero(seen & (self.kind[:last] == kind) & out["period"][:last]):
                s = next(
                    (
                        out[k]
                        for k in self.keys[day]
                        if k[0] == "fix" and k in out and not out[k].get("between")
                    ),
                    None,
                )
                if s is not None:
                    e = float(np.mean(s["profile"]))
                    num, den, n = num + e * float(self.day_dev[day]), den + e * e, n + 1
            if n >= RHO_MIN_DAYS and den > 0:
                out["rho"][kind] = float(np.clip(num / den, 0.0, 1.0))
        if last > 1:
            eff = np.full(last, np.nan)
            for day in np.flatnonzero([any(k in out for k in ks) for ks in self.keys[:last]]):
                s = self.effect_of(int(day), out)
                if s is not None:
                    eff[day] = np.inf if s.get("unknown") else float(np.mean(s["profile"]))
            for k in out:
                if isinstance(k, tuple) and k[0] == "gap" and k[1] < last:
                    eff[k[1]] = np.inf
            prev = np.concatenate([[np.nan], eff[:-1]])
            in_period = np.concatenate([[False], out["period"][: last - 1]])
            parts = []
            for flag in (False, True):
                pick = (
                    seen
                    & (self.kind[:last] == WK)
                    & np.isnan(eff)
                    & np.isfinite(prev)
                    & (in_period == flag)
                )
                part = np.zeros(self.bins)
                if int(pick.sum()) >= RHO_MIN_DAYS:
                    e_arr, y_arr = prev[pick], self.dev[:last][pick]
                    num_v = np.nansum(e_arr[:, None] * y_arr, axis=0)
                    den_v = np.sum(
                        np.where(np.isfinite(y_arr), (e_arr * e_arr)[:, None], 0.0), axis=0
                    )
                    part = np.where(den_v > 0, num_v / np.maximum(den_v, 1e-12), 0.0)
                    if self.bins >= 12:
                        part = (np.roll(part, 1) + part + np.roll(part, -1)) / 3.0
                    part = np.clip(part, 0.0, 1.0)
                    if float(np.mean(part)) < AFTER_MIN:
                        part = np.zeros(self.bins)
                parts.append(part)
            out["after"] = (parts[0], parts[1])
        return out

    def effect_of(self, day: int, special: dict[Any, Any]) -> dict[str, Any] | None:
        """Return active special-date record for ``day``, or ``None``."""
        kind = int(self.kind[day])
        best: dict[str, Any] | None = None
        for k in self.keys[day]:
            s = special.get(k) if k[0] in ("fix", "easter") else None
            if s is not None and kind != WK and k[0] == "fix":
                rho = special["rho"][kind] if special["period"][day] else 0.0
                s = (
                    {**s, "profile": s["profile"] * rho, "effect": s["effect"] * rho}
                    if rho > 0
                    else None
                )
            if s is not None and (best is None or abs(s["effect"]) > abs(best["effect"])):
                best = s
        if best is None and kind == WK:
            for k in self.keys[day]:
                s = special.get(k) if k[0] in ("nth", "last") else None
                if s is not None and (best is None or abs(s["effect"]) > abs(best["effect"])):
                    best = s
        if best is None and day not in special.get("settled", ()):
            for k in self.keys[day]:
                s = special.get(k) if k[0] == "hol" else None
                if s is not None and kind != WK:
                    rho = special["rho"][kind] if special["period"][day] else 0.0
                    s = (
                        {**s, "profile": s["profile"] * rho, "effect": s["effect"] * rho}
                        if rho > 0
                        else None
                    )
                if s is not None and (best is None or abs(s["effect"]) > abs(best["effect"])):
                    best = s
        if best is None:
            best = special.get(("gap", day))
        return best

    def factors(
        self, special: dict[Any, Any]
    ) -> tuple[np.ndarray, np.ndarray, int, int, np.ndarray]:
        """Compute history flattening and horizon scaling log-factors."""
        T = self.T
        logf = np.zeros(self.di.shape[0])
        share = np.ones(self.di.shape[0] - T)
        num = den = 0.0
        for day in range(max(0, self.last_day - DEPTH_DAYS + 1), self.last_day + 1):
            lo, hi = int(self.starts[day]), int(self.starts[day + 1])
            whole = (
                self.kind[day] == WK
                and np.isfinite(self.day_dev[day])
                and min(hi, T) - lo >= 0.8 * (hi - lo)
            )
            s = self.effect_of(day, special) if whole else None
            if s is not None:
                e = float(np.mean(s["profile"]))
                num, den = num + e * float(self.day_dev[day]), den + e * e
        depth = (
            1.0 + den / (den + DEPTH_PRIOR) * (float(np.clip(num / den, *DEPTH_RANGE)) - 1.0)
            if den > 0
            else 1.0
        )
        n_hist = n_fut = 0
        before: dict[str, Any] | None = None
        fresh = self.last_day - 2 * 7
        firm: dict[str, list[int]] = {"fix": [], "easter": []}
        stands: dict[tuple[Any, ...], bool] = {}
        for k, s in special.items():
            if isinstance(k, tuple):
                stands[k] = (
                    not s.get("unknown") and int(s["n"]) - int(s.get("last", -1) > fresh) >= MIN_OCC
                )
                if (
                    stands[k]
                    and k[0] in ("fix", "easter")
                    and (k[0] == "easter" or (k[1], k[2]) != (2, 29))
                ):
                    firm[k[0]].append(MONTH_START[k[1] - 1] + k[2] - 1 if k[0] == "fix" else k[1])

        def anchored(k: tuple[Any, ...]) -> bool:
            if (
                stands[k]
                or k[0] not in ("fix", "easter")
                or (k[0] == "fix" and (k[1], k[2]) == (2, 29))
            ):
                return stands[k]
            if k[0] == "easter":
                return any(abs(k[1] - q) <= NEAR_DAYS for q in firm["easter"])
            p = MONTH_START[k[1] - 1] + k[2] - 1
            return any(min((p - q) % 365, (q - p) % 365) <= NEAR_DAYS for q in firm["fix"])

        tipped, y = -1, self.last_day
        if y + 1 < self.n_days and np.isfinite(self.day_dev[y]):
            s0, sy = self.effect_of(y + 1, special), self.effect_of(y, special)
            whole = min(int(self.starts[y + 1]), T) - int(self.starts[y]) >= 0.8 * (
                int(self.starts[y + 1]) - int(self.starts[y])
            )
            if (
                s0 is not None
                and not s0.get("unknown")
                and s0["key"][0] == "hol"
                and whole
                and (sy is None or sy.get("unknown"))
            ):
                e = float(np.mean(s0["profile"]))
                if self.day_dev[y] * e > 0 and abs(self.day_dev[y]) >= max(
                    self.width, TIPPED_SHARE * abs(e)
                ):
                    tipped = y + 1
        for day in range(self.n_days):
            s = self.effect_of(day, special)
            if day == tipped and s is not None:
                s = {**s, "unknown": True}
            lo, hi = int(self.starts[day]), int(self.starts[day + 1])
            ahead = slice(max(lo, T), hi) if max(lo, T) < hi else None
            carried = 1.0 + (depth - 1.0) * DEPTH_FADE ** max(0, day - self.last_day - DEPTH_HOLD)
            if s is None or s.get("unknown"):
                if s is not None and ahead is not None:
                    share[ahead.start - T : hi - T] = 0.0
                elif (
                    s is None and before is not None and self.kind[day] == WK and ahead is not None
                ):
                    tail = special["after"][int(special["period"][day - 1])]
                    if float(np.max(tail)) > 0:
                        logf[ahead] = (
                            tail[self.bi[ahead]] * float(np.mean(before["profile"])) * carried
                        )
                        n_fut += 1
                before = None
                continue
            if day <= self.last_day and not anchored(s["key"]):
                before = None
                continue
            before = s
            if lo < min(hi, T) and (POOLED_FLATTEN or s["key"][0] != "hol"):
                rows = slice(lo, min(hi, T))
                own, usual = self.dev[day][self.bi[rows]], s["profile"][self.bi[rows]]
                logf[rows] = np.where(np.isfinite(own), own, usual)
                n_hist += 1
            if ahead is not None:
                weekend = (
                    1.0
                    if self.kind[day] == WK
                    else SHARE_WEEKEND_FIRST
                    if day - self.last_day <= 1
                    else SHARE_WEEKEND_LATER
                )
                share[ahead.start - T : hi - T] = weekend
                if weekend > 0:
                    logf[ahead] = s["profile"][self.bi[ahead]] * carried
                    n_fut += 1
        return logf[:T], logf[T:], n_fut, n_hist, share


def item_dates(s: StepSeries, horizon: int) -> tuple[np.ndarray, int] | None:
    """Resolve timestamps over history and horizon (in seconds) and steps per day."""
    n = int(s.target.shape[1]) + int(horizon)
    step = s.interval_s or interval_seconds(s.freq)
    if not step or step > 86400.0 or step <= 0:
        return None
    extra = s.extra
    dates = extra.get("dates")
    if dates is not None:
        arr = np.asarray(dates)
        if arr.shape[0] < n:
            return None
        dates_s = arr[:n].astype("datetime64[s]")
    else:
        start = extra.get("start")
        if start is None or abs(step - round(step)) > 1e-6:
            return None
        if hasattr(start, "to_timestamp"):
            start = start.to_timestamp()
        first = np.datetime64(start, "s")
        dates_s = first + (np.arange(n, dtype=np.int64) * round(step)).astype("timedelta64[s]")
    if bool(np.isnat(dates_s).any()):
        return None
    return dates_s, max(1, round(86400.0 / float(step)))


def _pinball(q: np.ndarray, y: np.ndarray, lv: np.ndarray) -> float:
    ok = np.isfinite(y)
    if not ok.any():
        return float("nan")
    d = (y[..., None] - q)[ok]
    return float(np.mean(np.maximum(lv * d, (lv - 1.0) * d)))


class SpecialDatesForecaster:
    """Guarded recurring special-date and national public-holiday level adjuster."""

    def __init__(self, inner: StepForecaster, *, guard: bool = True, holidays: bool = True) -> None:
        self.inner = inner
        self.name = inner.name
        self.guard = bool(guard)
        self.holidays = bool(holidays)
        self._evidence: dict[tuple[Any, ...], float | None] = {}
        self._country: dict[str, str | None] = {}

    @staticmethod
    def _tables(
        s: StepSeries, horizon: int, country: str | None = None, probe: bool = False
    ) -> list[DayTable] | None:
        step = s.interval_s or interval_seconds(s.freq)
        least = MIN_DAYS_COUNTRY if country or probe else MIN_DAYS
        if (
            not step
            or step <= 0
            or step > 86400.0
            or s.target.shape[1] * float(step) < least * 86400.0
        ):
            return None
        obs = s.target[np.isfinite(s.target)]
        if not obs.size or float(np.mean(obs > 0)) < MIN_POSITIVE:
            return None
        got = item_dates(s, horizon)
        if got is None:
            return None
        dates, per_day = got
        return [
            DayTable(np.asarray(s.target[v], dtype=np.float64), dates, per_day, country)
            for v in range(s.target.shape[0])
        ]

    def _countries(self, series: Sequence[StepSeries], horizon: int) -> list[str | None]:
        firsts: dict[str, int] = {}
        for i, s in enumerate(series):
            j = firsts.get(str(s.item_id))
            if j is None or s.target.shape[1] < series[j].target.shape[1]:
                firsts[str(s.item_id)] = i
        ids = list(firsts)

        def ask(k: str) -> str | None:
            tb = self._tables(series[firsts[k]], horizon, probe=True)
            return tb[0].best_country()[0] if tb is not None else None

        pick = (
            ids
            if len(ids) <= COUNTRY_ITEMS
            else [ids[j] for j in np.linspace(0, len(ids) - 1, COUNTRY_ITEMS).astype(int)]
        )
        votes = {k: ask(k) for k in pick}
        named = [c for c in votes.values() if c is not None]
        count: dict[str, int] = {}
        for c in named:
            for part in c.split("+"):
                count[part] = count.get(part, 0) + 1
        top = max(sorted(count), key=lambda c: count[c]) if count else None
        if (
            top is not None
            and count[top] >= max(3.0, COUNTRY_QUORUM * len(pick))
            and count[top] >= COUNTRY_AGREE * len(named)
        ):
            for k in ids:
                self._country[k] = top
        else:
            for k in [k for k in ids if k not in votes and self._country.get(k) is None][
                :COUNTRY_ITEMS
            ]:
                votes[k] = ask(k)
            for k, vote_c in votes.items():
                if vote_c is not None:
                    self._country[k] = vote_c
        return [self._country.get(str(s.item_id)) for s in series]

    @staticmethod
    def _apply(
        s: StepSeries, tables: list[DayTable], horizon: int
    ) -> tuple[StepSeries, np.ndarray, int, dict[Any, Any] | None, np.ndarray]:
        tgt = np.array(s.target, dtype=np.float64)
        fut = np.zeros((tgt.shape[0], horizon))
        share = np.ones((tgt.shape[0], horizon))
        touched = moved = 0
        first: dict[Any, Any] | None = None
        for v, tb in enumerate(tables):
            special = tb.fit()
            hist, ahead, n_fut, n_hist, part = tb.factors(special)
            tgt[v] = tgt[v] / np.exp(hist)
            fut[v], share[v] = ahead[:horizon], part[:horizon]
            touched, moved = touched + n_fut, moved + n_hist
            first = special if first is None else first
        return (dataclasses.replace(s, target=tgt) if moved else s), fut, touched, first, share

    def _sure(self) -> bool | None:
        units = [v for v in self._evidence.values() if v is not None]
        n = len(units)
        if n < BT_SURE_UNITS:
            return None
        mean, sd = float(np.mean(units)), max(BT_SD_FLOOR, float(np.std(units, ddof=1)))
        se = BT_SURE_Z * sd / np.sqrt(n)
        if mean + se < np.log(BT_MAX_RATIO):
            return True
        return False if mean - se > 0.0 else None

    def _helps(
        self,
        series: Sequence[StepSeries],
        tables: list[list[DayTable] | None],
        levels: tuple[float, ...],
    ) -> bool:
        sure = self._sure()
        if sure is not None:
            return sure
        lv = np.asarray(levels, dtype=np.float64)
        idx = [i for i, tb in enumerate(tables) if tb is not None]
        if sum(1 for v in self._evidence.values() if v is not None) >= BT_PRIME_UNITS:
            if len(idx) > BT_ITEMS:
                idx = [idx[j] for j in np.linspace(0, len(idx) - 1, BT_ITEMS).astype(int)]
        else:
            groups: dict[str, list[int]] = {}
            for i in idx:
                groups.setdefault(str(series[i].item_id), []).append(i)
            firsts = [g[0] for g in groups.values()]
            if len(firsts) >= BT_PRIME_ITEMS:
                idx = [
                    firsts[j] for j in np.linspace(0, len(firsts) - 1, BT_PRIME_ITEMS).astype(int)
                ]
            else:
                idx, depth = list(firsts), 1
                while len(idx) < BT_PRIME_ITEMS and any(len(g) > depth for g in groups.values()):
                    idx += [g[depth] for g in groups.values() if len(g) > depth][
                        : BT_PRIME_ITEMS - len(idx)
                    ]
                    depth += 1
        jobs: dict[int, list[tuple[Any, ...]]] = {}
        pending: set[tuple[Any, ...]] = set()
        for i in idx:
            tb_list = tables[i]
            if tb_list is None:
                continue
            s, tb = series[i], tb_list[0]
            special = tb.fit()
            found = 0
            for day in range(tb.last_day - 1, max(-1, tb.last_day - BT_SPAN), -1):
                if found >= BT_DAYS:
                    break
                e = tb.effect_of(day, special) if tb.kind[day] == WK else None
                if e is None or e.get("between"):
                    continue
                lo, hi = int(tb.starts[day]), int(tb.starts[day + 1])
                if hi > tb.T or hi - lo < 0.9 * tb.per_day or lo < 2 * (hi - lo) + 64:
                    continue
                key = (s.item_id, tb.first + day)
                if key not in self._evidence:
                    self._evidence[key] = None
                    past = dataclasses.replace(
                        s,
                        target=s.target[:, :lo],
                        past_cov=None if s.past_cov is None else s.past_cov[:, :lo],
                        known_cov=None if s.known_cov is None else s.known_cov[:, :hi],
                    )
                    earlier = self._tables(past, hi - lo, tb.country)
                    if earlier is not None:
                        adjusted, fut, touched, _, _ = self._apply(past, earlier, hi - lo)
                        if touched:
                            jobs.setdefault(hi - lo, []).append(
                                (
                                    key,
                                    past,
                                    adjusted,
                                    fut,
                                    np.asarray(s.target[:, lo:hi], dtype=np.float64),
                                )
                            )
                            pending.add(key)
                if key in pending or self._evidence[key] is not None:
                    found += 1
        for hb, units_list in jobs.items():
            plain = self.inner.forecast([u[1] for u in units_list], hb, levels)
            stepped = self.inner.forecast([u[2] for u in units_list], hb, levels)
            for (key, _, _, fut, y), q0, q1 in zip(units_list, plain, stepped, strict=True):
                l0, l1 = _pinball(q0, y, lv), _pinball(q1 * np.exp(fut)[:, :, None], y, lv)
                if np.isfinite(l0) and np.isfinite(l1) and l0 > 0 and l1 > 0:
                    self._evidence[key] = float(np.clip(np.log(l1 / l0), -3.0, 3.0))
        units = [v for v in self._evidence.values() if v is not None]
        n = len(units)
        if n < BT_MIN_UNITS:
            return False
        mean, sd = float(np.mean(units)), max(BT_SD_FLOOR, float(np.std(units, ddof=1)))
        return bool(mean + BT_Z * (1.0 + 2.0 / n) * sd / np.sqrt(n) < np.log(BT_MAX_RATIO))

    def forecast(
        self,
        series: Sequence[StepSeries],
        horizon: int,
        levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ) -> list[np.ndarray]:
        """Forecast ``series``, adjusting recurring special dates when supported by history."""
        try:
            plan = self._plan(series, int(horizon), levels)
        except Exception:
            plan = None
        if plan is None:
            return self.inner.forecast(series, horizon, levels)
        items, factors, shares = plan
        paths = self.inner.forecast(items, horizon, levels)
        again = [
            i
            for i, (new, sh) in enumerate(zip(items, shares, strict=True))
            if sh is not None and new is not series[i]
        ]
        bare = (
            dict(
                zip(
                    again,
                    self.inner.forecast([series[i] for i in again], horizon, levels),
                    strict=True,
                )
            )
            if again
            else {}
        )
        out: list[np.ndarray] = []
        for i, (q, f) in enumerate(zip(paths, factors, strict=True)):
            q_arr = np.asarray(q, dtype=np.float64)
            if f is not None:
                q_arr = q_arr * np.exp(f)[:, :, None]
            if i in bare:
                sh = shares[i]
                assert sh is not None
                w = sh[:, :, None]
                q_arr = w * q_arr + (1.0 - w) * bare[i]
            out.append(q_arr)
        return out

    def _plan(
        self, series: Sequence[StepSeries], horizon: int, levels: tuple[float, ...]
    ) -> tuple[list[StepSeries], list[np.ndarray | None], list[np.ndarray | None]] | None:
        countries = self._countries(series, horizon) if self.holidays else [None] * len(series)
        tables = [self._tables(s, horizon, c) for s, c in zip(series, countries, strict=True)]
        with_keys = [
            tb is not None and any(isinstance(k, tuple) for t in tb for k in t.fit())
            for tb in tables
        ]
        if not any(with_keys) or (self.guard and not self._helps(series, tables, levels)):
            return None
        items: list[StepSeries] = []
        factors: list[np.ndarray | None] = []
        shares: list[np.ndarray | None] = []
        for s, tb, has in zip(series, tables, with_keys, strict=True):
            if not has or tb is None:
                items.append(s)
                factors.append(None)
                shares.append(None)
                continue
            new, fut, touched, _, share = self._apply(s, tb, horizon)
            items.append(new)
            factors.append(fut if touched else None)
            shares.append(share if bool((share < 1.0).any()) else None)
        return items, factors, shares
