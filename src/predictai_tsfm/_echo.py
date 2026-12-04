"""Causal autocorrelation period detection and seasonal profile extraction."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

FLOOR = 0.3
RISE = 0.2
MIN_PAIRS = 16
NEAR = 0.05

SPREAD_RANGE = (
    1.0,
    1.0,
    1.1284,
    1.6926,
    2.0588,
    2.3259,
    2.5344,
    2.7044,
    1.7044,
    1.8646,
    2.0027,
    2.1238,
    2.2315,
    2.3282,
    2.4158,
    2.4959,
    1.9805,
)
FEW_CYCLES = (
    math.inf,
    math.inf,
    50.2,
    4.55,
    2.29,
    1.72,
    1.47,
    1.37,
    1.59,
    1.44,
    1.31,
    1.26,
    1.21,
    1.20,
    1.15,
    1.16,
    1.16,
)
MAX_CYCLES = len(SPREAD_RANGE) - 1
SE_MEDIAN = 1.2533
SE_FLOOR = 0.01


def _next_pow2(n: int) -> int:
    return 1 << max(1, (int(n) - 1).bit_length())


@torch.no_grad()
def acf_lags(
    raw: Tensor,
    mask: Tensor,
    n_lags: int = 2,
    max_lag: int = 2048,
    min_lag: int = 2,
    floor: float = FLOOR,
    rise: float = RISE,
    cap: Tensor | None = None,
    with_strength: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Detect dominant periods per row from detrended autocorrelation."""
    B, C, L = raw.shape
    out = torch.zeros(B, C, n_lags, dtype=torch.long, device=raw.device)
    hi = min(int(max_lag), L // 3)
    if n_lags <= 0 or hi < min_lag + 1:
        return (out, out.float()) if with_strength else out
    R = B * C
    x = raw.reshape(R, L).float()
    m = mask.reshape(R, L).float()
    lim = (
        torch.full((R,), hi, device=raw.device, dtype=torch.long)
        if cap is None
        else cap.reshape(R).clamp(max=hi)
    )
    Rp = _next_pow2(R)
    if Rp != R:
        x = torch.cat([x, x.new_zeros(Rp - R, L)])
        m = torch.cat([m, m.new_zeros(Rp - R, L)])
        lim = torch.cat([lim, lim.new_zeros(Rp - R)])
    n = m.sum(-1)
    den = n.clamp(min=1.0)
    t = torch.arange(L, device=raw.device, dtype=torch.float32)
    tc = (t[None] - ((t[None] * m).sum(-1) / den)[:, None]) * m
    xc = (x - ((x * m).sum(-1) / den)[:, None]) * m
    beta = (tc * xc).sum(-1) / (tc * tc).sum(-1).clamp(min=1e-12)
    xc = (xc - beta[:, None] * tc) * m
    sd = ((xc * xc).sum(-1) / den).sqrt()
    live = (sd > 1e-5) & (n >= 3 * min_lag)
    xc = xc / sd.clamp(min=1e-5)[:, None]
    nfft = _next_pow2(2 * L)
    f = torch.fft.rfft(xc, nfft)
    ac = torch.fft.irfft(f.real * f.real + f.imag * f.imag, nfft)[:, : hi + 2]
    fm = torch.fft.rfft(m, nfft)
    cnt = torch.fft.irfft(fm.real * fm.real + fm.imag * fm.imag, nfft)[:, : hi + 2].round()
    rho = ac / cnt.clamp(min=1.0)
    k = torch.arange(hi + 2, device=raw.device)
    ok = (
        (cnt >= MIN_PAIRS)
        & (k[None] >= min_lag)
        & (k[None] <= lim[:, None])
        & (k[None] <= (n / 3.0)[:, None])
        & live[:, None]
    )
    low = torch.cummin(rho, dim=-1).values
    peak = torch.zeros_like(ok)
    peak[:, 1:-1] = (rho[:, 1:-1] >= rho[:, :-2]) & (rho[:, 1:-1] > rho[:, 2:])
    cand = peak & ok & (rho >= floor) & (rho - low >= rise)
    score = torch.where(cand, rho, torch.full_like(rho, -math.inf))
    first = torch.arange(hi + 2, 0, -1, device=raw.device, dtype=torch.float32)

    def shortest_near_best(sc: Tensor) -> tuple[Tensor, Tensor]:
        best = sc.max(-1).values
        have = torch.isfinite(best)
        near = torch.isfinite(sc) & (sc >= (best - NEAR * best.abs())[:, None])
        lag = (near.float() * first[None]).argmax(-1)
        return torch.where(have, lag, torch.zeros_like(lag)), have

    lag_a, _ = shortest_near_best(score)
    lags = [lag_a]
    if n_lags >= 2:
        la = lag_a.clamp(min=1)[:, None]
        r = k[None] % la
        again = (torch.minimum(r, la - r) <= 1) & (lag_a[:, None] > 0)
        lag_b, have_b = shortest_near_best(score.masked_fill(again, -math.inf))
        lag_f, _ = shortest_near_best(score.scatter(-1, lag_a[:, None], -math.inf))
        lags.append(torch.where(have_b, lag_b, lag_f))
        lags += [torch.zeros_like(lag_a)] * (n_lags - 2)
    found = torch.stack(lags, -1)
    if not with_strength:
        return found[:R].reshape(B, C, n_lags)
    strength = torch.where(found > 0, rho.gather(-1, found), torch.zeros_like(rho[:, :1])).clamp(
        0.0, 1.0
    )
    return found[:R].reshape(B, C, n_lags), strength[:R].reshape(B, C, n_lags)


@torch.no_grad()
def causal_lags(
    raw: Tensor,
    mask: Tensor,
    n_lags: int = 2,
    checkpoints: int = 8,
    max_lag: int = 2048,
    with_strength: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Detect dominant periods and autocorrelation strengths on growing context prefixes."""
    B, C, L = raw.shape
    n_cp = max(1, min(int(checkpoints), L))
    cps = torch.tensor(
        sorted({math.ceil(L * i / n_cp) for i in range(1, n_cp + 1)}),
        dtype=torch.long,
        device=raw.device,
    )
    n_cp = int(cps.numel())
    t = torch.arange(L, device=raw.device)
    m = mask[:, :, None, :] & (t[None, None, None, :] < cps[None, None, :, None])
    x = raw[:, :, None, :].expand(B, C, n_cp, L)
    cap = (cps // 3)[None, None, :].expand(B, C, n_cp)
    got = acf_lags(
        x.reshape(B, C * n_cp, L),
        m.reshape(B, C * n_cp, L),
        n_lags,
        max_lag=max_lag,
        cap=cap.reshape(B, C * n_cp),
        with_strength=with_strength,
    )
    assert isinstance(got, tuple)
    return cps, got[0].reshape(B, C, n_cp, n_lags), got[1].reshape(B, C, n_cp, n_lags)


def lags_at(cps: Tensor, lags: Tensor, ends: Tensor) -> Tensor:
    """Return prefix-aligned lag values for forecast origins ``ends``."""
    i = torch.searchsorted(cps, ends.contiguous(), right=True) - 1
    B, C, _n_cp, K = lags.shape
    n = ends.shape[1]
    got = lags.gather(2, i.clamp(min=0)[:, None, :, None].expand(B, C, n, K))
    return torch.where((i >= 0)[:, None, :, None], got, torch.zeros_like(got))


def prefix_at(cps: Tensor, ends: Tensor) -> Tensor:
    """Return prefix length in steps for each origin in ``ends``."""
    i = torch.searchsorted(cps, ends.contiguous(), right=True) - 1
    return torch.where(i >= 0, cps[i.clamp(min=0)], torch.zeros_like(i))


def _sources(
    lag: Tensor, start: Tensor, n_steps: int, tile: bool, cycles: int = 0
) -> tuple[Tensor, Tensor]:
    j = torch.arange(n_steps, device=lag.device)
    if cycles:
        i = torch.arange(int(cycles), device=lag.device)[:, None]
        lg = lag.clamp(min=1)[..., None, None]
        mult = (j // lg + 1) if tile else 1
        return start[:, None, :, None, None, None] + j - (mult + i) * lg, lag[..., None, None] > 0
    lg = lag.clamp(min=1)[..., None]
    mult = (j // lg + 1) if tile else 1
    return start[:, None, :, None, None] + j - mult * lg, lag[..., None] > 0


def _own_sources(start: Tensor, n_steps: int) -> Tensor:
    return start[:, None, :, None] + torch.arange(n_steps, device=start.device)


def _read(raw: Tensor, mask: Tensor, srcs: list[Tensor]) -> list[tuple[Tensor, Tensor]]:
    B, C, L = raw.shape
    shapes = [(B, C, *s.shape[2:]) for s in srcs]
    flats = [s.expand(shape).reshape(B, C, -1) for s, shape in zip(srcs, shapes, strict=True)]
    idx = flats[0] if len(flats) == 1 else torch.cat(flats, -1)
    inside = (idx >= 0) & (idx < L)
    idx = idx.clamp(0, L - 1)
    vals, seen = raw.gather(-1, idx), mask.gather(-1, idx) & inside
    if len(flats) == 1:
        return [(vals.view(shapes[0]), seen.view(shapes[0]))]
    sizes = [f.shape[-1] for f in flats]
    return [
        (v.view(shape), o.view(shape))
        for v, o, shape in zip(
            torch.split(vals, sizes, dim=-1), torch.split(seen, sizes, dim=-1), shapes, strict=True
        )
    ]


def frame_at_steps(frames: dict[str, Any], frame_at: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Gather running mean, std, and validity just before ``frame_at``."""
    raw: Tensor = frames["raw"]
    B, C, _L = raw.shape
    fi = (frame_at - 1).clamp(min=0)[:, None, :].expand(B, C, frame_at.shape[1])
    mu: Tensor = frames["mu"]
    sd: Tensor = frames["sd"]
    ok: Tensor = frames["ok"]
    return (
        mu.gather(-1, fi),
        sd.gather(-1, fi),
        ok.gather(-1, fi) & (frame_at > 0)[:, None, :],
    )


def _standardise(
    vals: Tensor,
    valid: Tensor,
    frame: tuple[Tensor, Tensor, Tensor],
    post: Any,
    clip: float | None,
) -> tuple[Tensor, Tensor]:
    mu, sd, ok = (x.view(*x.shape, *([1] * (vals.dim() - 3))) for x in frame)
    z: Tensor = post((vals - mu) / sd)
    if clip is not None:
        z = z.clamp(-float(clip), float(clip))
    valid = valid & ok
    return z * valid.to(z.dtype), valid


def _linear(
    vals: Tensor, valid: Tensor, frame: tuple[Tensor, Tensor, Tensor], clip: float
) -> Tensor:
    mu, sd, ok = (x.view(*x.shape, *([1] * (vals.dim() - 3))) for x in frame)
    z = (vals - mu) / sd
    if math.isfinite(clip):
        z = z.clamp(-float(clip), float(clip))
    return z * (valid & ok).to(z.dtype)


def _ordered(vals: Tensor, seen: Tensor) -> tuple[Tensor, Tensor]:
    count = seen.sum(-2)
    return torch.where(seen, vals, torch.full_like(vals, float("inf"))).sort(dim=-2).values, count


def _middle(ordered: Tensor, count: Tensor) -> Tensor:
    lo = ((count - 1).clamp(min=0) // 2)[..., None, :]
    hi = (count // 2)[..., None, :]
    med = 0.5 * (ordered.gather(-2, lo) + ordered.gather(-2, hi)).squeeze(-2)
    return torch.where(count > 0, med, torch.zeros_like(med))


def _median(vals: Tensor, seen: Tensor) -> tuple[Tensor, Tensor]:
    ordered, count = _ordered(vals, seen)
    return _middle(ordered, count), count


def _spread(ordered: Tensor, count: Tensor) -> Tensor:
    trim = count // 8
    lo = trim[..., None, :]
    hi = (count - 1 - trim).clamp(min=0)[..., None, :]
    width = (ordered.gather(-2, hi) - ordered.gather(-2, lo)).squeeze(-2)
    expect = ordered.new_tensor(SPREAD_RANGE)[count.clamp(max=MAX_CYCLES)]
    return torch.where(count > 1, width / expect, torch.zeros_like(width))


def _weight(
    med: Tensor,
    sigma: Tensor,
    count: Tensor,
    frame: tuple[Tensor, Tensor, Tensor],
    shrink: float,
) -> Tensor:
    mu, sd = (x.view(*x.shape, *([1] * (med.dim() - 3))) for x in frame[:2])
    se = SE_MEDIAN * sigma / count.clamp(min=1).to(sigma.dtype).sqrt()
    t = (med - mu) / (se + SE_FLOOR * sd).clamp(min=1e-30)
    bar = float(shrink) * med.new_tensor(FEW_CYCLES)[count.clamp(max=MAX_CYCLES)]
    r = (t / bar).clamp(-1e3, 1e3).square().square()
    return r / (r + 1.0)


def _significant(
    ordered: Tensor,
    count: Tensor,
    med: Tensor,
    prof: Tensor,
    frame: tuple[Tensor, Tensor, Tensor],
    post: Any,
    clip: float | None,
    shrink: float,
    prof_lin: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    sigma = _spread(ordered, count)
    weight = _weight(med, sigma, count, frame, shrink)
    sig = prof * weight
    spread, spread_ok = _standardise(
        sigma, count > 1, (torch.zeros_like(frame[0]), frame[1], frame[2]), post, clip
    )
    return sig, spread, spread_ok, (None if prof_lin is None else prof_lin * weight)


@torch.no_grad()
def context_views(
    frames: dict[str, Any],
    mask: Tensor,
    lag: Tensor,
    ends: Tensor,
    patch: int,
    cycles: int = 0,
    clip: float | None = None,
    shrink: float = 0.0,
    linear: float | None = None,
) -> dict[str, Tensor]:
    """Gather self-echo views for every context token."""
    P = int(patch)
    nxt, has = _sources(lag, ends, P, True)
    cur, _ = _sources(lag, ends - P, P, False)
    srcs = [nxt, cur, _own_sources(ends - P, P)]
    has_m: Tensor | None = None
    if cycles:
        pn, has_m = _sources(lag, ends, P, True, cycles)
        pc, _ = _sources(lag, ends - P, P, False, cycles)
        srcs += [pn, pc]
    got = _read(frames["raw"], mask, srcs)
    frame, post = frame_at_steps(frames, ends), frames["post"]
    out: dict[str, Tensor] = {}
    out["next"], out["next_ok"] = _standardise(got[0][0], got[0][1] & has, frame, post, clip)
    out["cur"], out["cur_ok"] = _standardise(got[1][0], got[1][1] & has, frame, post, clip)
    out["own"], out["own_ok"] = _standardise(got[2][0], got[2][1], frame, post, clip)
    if cycles and has_m is not None:
        ordered, count = _ordered(got[3][0], got[3][1] & has_m)
        med = _middle(ordered, count)
        out["prof"], out["prof_ok"] = _standardise(med, count > 0, frame, post, clip)
        out["prof_share"] = count.to(med.dtype) / float(cycles)
        if linear is not None:
            out["prof_lin"] = _linear(med, count > 0, frame, linear)
        if shrink > 0:
            out["sig"], out["spread"], out["spread_ok"], lin = _significant(
                ordered, count, med, out["prof"], frame, post, clip, shrink, out.get("prof_lin")
            )
            if lin is not None:
                out["sig_lin"] = lin
        med, count = _median(got[4][0], got[4][1] & has_m)
        out["pcur"], out["pcur_ok"] = _standardise(med, count > 0, frame, post, clip)
    return out


@torch.no_grad()
def block_views(
    frames: dict[str, Any],
    mask: Tensor,
    lag: Tensor,
    origin: Tensor,
    n_steps: int,
    cycles: int = 0,
    clip: float | None = None,
    shrink: float = 0.0,
    linear: float | None = None,
) -> dict[str, Tensor]:
    """Gather self-echo views for horizon forecast blocks."""
    src, has = _sources(lag, origin, n_steps, True)
    srcs = [src]
    has_m: Tensor | None = None
    if cycles:
        ps, has_m = _sources(lag, origin, n_steps, True, cycles)
        srcs.append(ps)
    got = _read(frames["raw"], mask, srcs)
    frame, post = frame_at_steps(frames, origin), frames["post"]
    out: dict[str, Tensor] = {}
    out["echo"], out["echo_ok"] = _standardise(got[0][0], got[0][1] & has, frame, post, clip)
    if cycles and has_m is not None:
        ordered, count = _ordered(got[1][0], got[1][1] & has_m)
        med = _middle(ordered, count)
        out["prof"], out["prof_ok"] = _standardise(med, count > 0, frame, post, clip)
        out["prof_share"] = count.to(med.dtype) / float(cycles)
        if linear is not None:
            out["prof_lin"] = _linear(med, count > 0, frame, linear)
        if shrink > 0:
            out["sig"], out["spread"], out["spread_ok"], lin = _significant(
                ordered, count, med, out["prof"], frame, post, clip, shrink, out.get("prof_lin")
            )
            if lin is not None:
                out["sig_lin"] = lin
    return out
