"""Causal step-wise ridge regression on known-future covariates."""

from __future__ import annotations

import contextlib
import itertools
import math
from typing import Any

import torch
from torch import Tensor

from predictai_tsfm import _echo as echo_ops

N_NUIS = 6
PER_INPUT = 27
ORDER = (
    0,
    1,
    13,
    2,
    3,
    4,
    5,
    6,
    16,
    19,
    7,
    8,
    20,
    21,
    17,
    18,
    14,
    24,
    11,
    12,
    9,
    10,
    15,
    25,
    26,
    22,
    23,
)
FEWEST = 3
LAGS = (1, 2, 3)
CLIP = 6.0
KNEE = 1.0
WINDOW = 16
MIN_ROWS = 32
ROWS_PER_FEATURE = 3
JITTER = 1e-4
SURE = 3.0
EFFECT_CAP = 10.0
BUDGET = 2**29


def _fp32(t: Tensor) -> contextlib.AbstractContextManager[Any]:
    if t.device.type in ("cuda", "cpu") and torch.is_autocast_enabled(t.device.type):
        return torch.autocast(t.device.type, enabled=False)
    return contextlib.nullcontext()


def calendar_period(rate: Tensor) -> Tensor:
    """Infer calendar cycle length in steps from sampling rate in Hz."""
    day = 86_400.0 * rate.to(torch.float32)
    week, year = 7.0 * day, 365.25 * day
    two = 2.0 - 1e-3
    p = torch.where(
        day >= two,
        day,
        torch.where(week >= two, week, torch.where(year >= two, year, torch.zeros_like(day))),
    )
    return p.round().clamp(max=2.0**30).to(torch.long)


def _median(x: Tensor, seen: Tensor) -> Tensor:
    count = seen.sum(-1)
    ordered = torch.where(seen, x, torch.full_like(x, float("inf"))).sort(dim=-1).values
    mid = ((count - 1).clamp(min=0) // 2)[..., None]
    med = ordered.gather(-1, mid)[..., 0]
    return torch.where(count > 0, med, torch.zeros_like(med))


def _known_rows(known: Tensor, max_inputs: int) -> tuple[Tensor, Tensor]:
    K = int(min(int(max_inputs), int(known.sum(1).max()) if known.numel() else 0))
    order = torch.argsort(known.to(torch.int8), dim=1, descending=True, stable=True)[:, :K]
    return order, known.gather(1, order)


def _features(
    x: Tensor, cs: Tensor, period: Tensor, t: Tensor, line: Tensor
) -> tuple[Tensor, Tensor]:
    B, K, T = x.shape
    C = period.shape[1]
    has = (period > 0).to(x.dtype)[..., None]
    ang = (
        (2.0 * math.pi) * t.to(x.dtype)[None, None, :] / period.clamp(min=1).to(x.dtype)[..., None]
    )
    waves = [f(h * ang) * has for h in (1, 2, 3) for f in (torch.sin, torch.cos)]
    nuis = torch.stack(
        [torch.ones_like(ang), *waves[:4], line.to(x.dtype)[None, None, :].expand(B, C, T)], -1
    )
    w = torch.where(period > 0, period, torch.full_like(period, WINDOW)).clamp(max=T)
    hi = (t + 1)[None, None, :]
    cs_c = cs[:, None].expand(B, C, K, T + 1)

    def running(width: Tensor) -> Tensor:
        lo = (hi - width[..., None]).clamp(min=0)
        return (cs[:, None, :, 1:] - cs_c.gather(-1, lo[:, :, None, :].expand(B, C, K, T))) / (
            hi - lo
        ).to(x.dtype)[:, :, None, :]

    def curve(v: Tensor) -> list[Tensor]:
        return [torch.relu(v), torch.relu(v - KNEE), torch.relu(-v - KNEE), 0.5 * v * v]

    def wide(v: Tensor) -> Tensor:
        return v.expand(B, C, K, T)

    xk = x[:, None]
    wv = [f[:, :, None, :] for f in waves]
    mean = running(w)
    cols = [wide(xk), *(wide(v) for v in curve(xk))]
    cols += [xk * f for f in wv]
    cols += [torch.relu(xk) * f for f in wv[:2]]
    cols += [mean, running((w // 4).clamp(min=2)), running((w // 8).clamp(min=2))]
    cols += curve(mean)
    cols += [mean * f for f in wv[:4]]
    cols += [
        wide(torch.cat([xk[..., :1].expand(B, 1, K, lag), xk[..., : T - lag]], -1)) for lag in LAGS
    ]
    feats = torch.stack(cols, -1)
    return nuis, feats.permute(0, 1, 3, 2, 4).reshape(B, C, T, K * PER_INPUT)


def _surely(beta: Tensor, G: Tensor, n: Tensor, sse: Tensor, keep: Tensor, K: int) -> Tensor:
    lead = beta.shape[:-1]
    b = beta[..., N_NUIS:].reshape(*lead, K, PER_INPUT)
    Gk = G[..., N_NUIS:, N_NUIS:].reshape(*lead, K, PER_INPUT, K, PER_INPUT)
    blocks = torch.diagonal(Gk, dim1=-4, dim2=-2).movedim(-1, -3)
    nn = n.clamp(min=1.0)[..., None]
    mean = (G[..., 0, N_NUIS:].reshape(*lead, K, PER_INPUT) * b).sum(-1) / nn
    var = (torch.einsum("...kp,...kpq,...kq->...k", b, blocks, b) / nn - mean * mean).clamp(min=0.0)
    used = keep[..., N_NUIS:].reshape(*lead, K, PER_INPUT).sum(-1).clamp(min=1.0)
    left = (sse / (n - keep.sum(-1)).clamp(min=1.0)).clamp(min=1e-12)[..., None]
    ratio = nn * var / (left * used)
    bar = 1.0 + SURE * torch.sqrt(2.0 / used)
    r = (ratio / bar).clamp(max=1e3).square().square()
    return r / (r + 1.0)


def _causal_effects(
    y: Tensor,
    seen: Tensor,
    raw: Tensor,
    mask: Tensor,
    future: Tensor | None,
    future_mask: Tensor | None,
    cps: Tensor,
    period: Tensor,
    n_ahead: int,
    order: Tensor,
    kok: Tensor,
    target: Tensor,
    ridge: float,
) -> dict[str, Any]:
    B, C, L = raw.shape
    K = order.shape[1]
    T = L + int(n_ahead)
    dt = raw.dtype
    x_all, m_all = raw.new_zeros(B, C, T), mask.new_zeros(B, C, T)
    x_all[:, :, :L], m_all[:, :, :L] = raw, mask
    if future is not None and future_mask is not None:
        h = min(future.shape[-1], T - L)
        x_all[:, :, L : L + h], m_all[:, :, L : L + h] = (
            future[:, :, :h].to(dt),
            future_mask[:, :, :h],
        )
    idx = order[:, :, None].expand(B, K, T)
    xm = m_all.gather(1, idx) & kok[:, :, None]
    x_seen = x_all.gather(1, idx).clamp(-CLIP, CLIP)
    t = torch.arange(T, device=raw.device)
    R, n_cp = y.shape[1], int(cps.numel())
    usual = _median(x_seen, xm)[:, :, None].expand(B, K, T)
    x = torch.where(xm, x_seen, usual)
    cs = torch.cat([x.new_zeros(B, K, 1), x.cumsum(-1)], -1)
    cs_u = torch.cat([x.new_zeros(B, K, 1), usual.cumsum(-1)], -1)
    line = t.to(dt) / float(max(L - 1, 1)) * 2.0 - 1.0
    F_dim = N_NUIS + K * PER_INPUT
    pen = y.new_zeros(F_dim)
    pen[N_NUIS:] = 1.0
    eye = torch.eye(F_dim, device=raw.device, dtype=dt)
    reg = torch.diag(pen) * float(ridge) + eye * JITTER
    w = (seen & target[:, :, None]).to(dt)
    segs = list(itertools.pairwise([0, *(int(c) for c in cps)]))
    S = segs[0][1] - segs[0][0]
    even = S > 0 and all(b - a == S for a, b in segs)

    def stretches(v: Tensor, m: int = n_cp) -> Tensor:
        return v[:, :, : m * S].reshape(v.shape[0], v.shape[1], m, S, *v.shape[3:])

    def sums(v: Tensor) -> Tensor:
        if even:
            return stretches(v).sum(3).movedim(2, 0)
        return torch.stack([v[:, :, a:b].sum(-1) for a, b in segs])

    n = sums(w).cumsum(0)
    wy = w * y
    yy = sums(wy * y).cumsum(0)
    k_item = kok.sum(1).clamp(min=1)[None, :, None]
    carried = ((n / ROWS_PER_FEATURE - N_NUIS) / k_item).floor().clamp(max=PER_INPUT)
    ok = target[None] & (n >= MIN_ROWS) & (carried >= FEWEST)
    rank = torch.empty(PER_INPUT, dtype=dt, device=raw.device)
    rank[list(ORDER)] = torch.arange(PER_INPUT, dtype=dt, device=raw.device)
    keep = torch.cat(
        [
            y.new_ones(n_cp, B, R, N_NUIS),
            (rank.repeat(K)[None, None, None, :] < carried[..., None]).to(dt),
        ],
        -1,
    )
    scale = n.clamp(min=1.0)[..., None, None]
    eff, fit = y.new_zeros(B, R, n_cp, T), y.new_zeros(B, R, n_cp, T)
    gain = y.new_zeros(n_cp, B, R)
    groups: list[list[int]] = []
    for i in range(n_cp):
        if groups and torch.equal(period[:, :, i], period[:, :, groups[-1][0]]):
            groups[-1].append(i)
        else:
            groups.append([i])
    x2, cs2 = torch.cat([x, usual]), torch.cat([cs, cs_u])
    for group in groups:
        p = period[:, :, group[0]]
        nuis, both = _features(x2, cs2, torch.cat([p, p]), t, line)
        feats, feats_u = both[:B], both[B:]
        Z = torch.cat([nuis[:B], feats], -1)
        Zl = Z[:, :, :L]
        Zw = Zl * w[..., None]
        m = group[-1] + 1
        if even:
            Zs = stretches(Zw, m)
            G = torch.einsum("brstf,brstg->sbrfg", Zs, stretches(Zl, m)).cumsum(0)
            g = torch.einsum("brstf,brst->sbrf", Zs, stretches(y, m)).cumsum(0)
        else:
            upto = segs[:m]
            G = torch.stack(
                [torch.einsum("brtf,brtg->brfg", Zw[:, :, a:b], Zl[:, :, a:b]) for a, b in upto]
            ).cumsum(0)
            g = torch.stack(
                [torch.einsum("brtf,brt->brf", Zw[:, :, a:b], y[:, :, a:b]) for a, b in upto]
            ).cumsum(0)
        whole = len(group) == n_cp
        sel: slice | Tensor = slice(None) if whole else torch.tensor(group, device=raw.device)
        k = keep[sel]
        G, g = G[sel] * k[..., :, None] * k[..., None, :], g[sel] * k
        beta = (
            torch.linalg.solve(G + reg * scale[sel], g[..., None])[..., 0]
            * ok[sel].to(dt)[..., None]
        )
        fit[:, :, sel] = torch.einsum("brtf,ibrf->brit", Z, beta)
        G0, g0 = G[..., :N_NUIS, :N_NUIS], g[..., :N_NUIS]
        beta0 = torch.linalg.solve(G0 + reg[:N_NUIS, :N_NUIS] * scale[sel], g0[..., None])[..., 0]
        sse1 = (
            yy[sel] - 2.0 * (beta * g).sum(-1) + torch.einsum("ibrf,ibrfg,ibrg->ibr", beta, G, beta)
        ).clamp(min=0.0)
        sse0 = (
            yy[sel]
            - 2.0 * (beta0 * g0).sum(-1)
            + torch.einsum("ibrf,ibrfg,ibrg->ibr", beta0, G0, beta0)
        )
        gain[sel] = torch.where(
            ok[sel] & (sse0 > 1e-6 * yy[sel].clamp(min=1e-30)),
            (1.0 - sse1 / sse0.clamp(min=1e-30)).clamp(0.0, 1.0),
            torch.zeros_like(sse0),
        )
        weight = _surely(beta, G, n[sel], sse1, k, K)
        bw = (
            beta[..., N_NUIS:].reshape(len(group), B, R, K, PER_INPUT) * weight[..., None]
        ).reshape(len(group), B, R, -1)
        eff[:, :, sel] = torch.einsum("brtf,ibrf->brit", feats - feats_u, bw)
    oos = y.new_zeros(n_cp, B, R)

    def held(ys: Tensor, ws: Tensor, fits: Tensor, effs: Tensor, good: Tensor) -> Tensor:
        cnt = ws.sum(-1)
        left = (ys - fits) * ws
        bare = left + effs * ws
        left = (left - (left.sum(-1) / cnt.clamp(min=1.0))[..., None]) * ws
        bare = (bare - (bare.sum(-1) / cnt.clamp(min=1.0))[..., None]) * ws
        s1, s0 = (left * left).sum(-1), (bare * bare).sum(-1)
        return torch.where(
            good & (cnt >= MIN_ROWS) & (s0 > 1e-12),
            (1.0 - s1 / s0.clamp(min=1e-12)).clamp(-1.0, 1.0),
            torch.zeros_like(s0),
        )

    if n_cp > 1 and even:

        def after(v: Tensor) -> Tensor:
            un = v[:, :, : n_cp - 1, :L].reshape(v.shape[0], v.shape[1], n_cp - 1, n_cp, S)
            return torch.diagonal(un[:, :, :, 1:], dim1=2, dim2=3).movedim(-1, 2)

        oos[1:] = held(
            stretches(y)[:, :, 1:],
            stretches(w)[:, :, 1:],
            after(fit),
            after(eff),
            ok[: n_cp - 1].permute(1, 2, 0),
        ).permute(2, 0, 1)
    else:
        for i in range(1, n_cp):
            a, b = segs[i]
            oos[i] = held(
                y[:, :, a:b], w[:, :, a:b], fit[:, :, i - 1, a:b], eff[:, :, i - 1, a:b], ok[i - 1]
            )
    return {
        "eff": eff,
        "fit": fit,
        "ok": ok.permute(1, 2, 0),
        "gain": gain.permute(1, 2, 0),
        "oos": oos.permute(1, 2, 0),
        "T": T,
    }


@torch.no_grad()
def causal_effects(
    raw: Tensor,
    mask: Tensor,
    known: Tensor,
    future: Tensor | None,
    future_mask: Tensor | None,
    cps: Tensor,
    period: Tensor,
    n_ahead: int,
    max_inputs: int = 16,
    ridge: float = 0.01,
) -> dict[str, Any] | None:
    """Fit causal ridge regressions of non-known channels on known-future covariates."""
    order, kok = _known_rows(known, max_inputs)
    if order.shape[1] == 0:
        return None
    B, C, L = raw.shape
    gets = ~known & kok.any(1, keepdim=True)
    rows, rok = _known_rows(gets, C)
    if rows.shape[1] == 0:
        return None
    R, n_cp = rows.shape[1], int(cps.numel())
    F_dim = N_NUIS + order.shape[1] * PER_INPUT
    step = max(
        1, int(BUDGET // max(1, n_cp * R * F_dim * F_dim * 3 + R * (L + int(n_ahead)) * F_dim * 4))
    )
    parts: list[dict[str, Any]] = []
    with _fp32(raw):
        for a in range(0, B, step):
            i = slice(a, a + step)
            take = rows[i, :, None].expand(-1, R, L)
            parts.append(
                _causal_effects(
                    raw[i].float().gather(1, take),
                    mask[i].gather(1, take) & rok[i, :, None],
                    raw[i].float(),
                    mask[i],
                    None if future is None else future[i],
                    None if future_mask is None else future_mask[i],
                    cps,
                    period[i].gather(1, rows[i, :, None].expand(-1, R, n_cp)),
                    n_ahead,
                    order[i],
                    kok[i],
                    rok[i],
                    ridge,
                )
            )
    got: dict[str, Any] = (
        parts[0]
        if len(parts) == 1
        else {k: torch.cat([p[k] for p in parts]) for k in ("eff", "fit", "ok", "gain", "oos")}
    )
    T = L + int(n_ahead)
    out: dict[str, Any] = {"T": T}
    for name in ("eff", "fit"):
        full = raw.new_zeros(B, C, n_cp, T, dtype=got[name].dtype)
        out[name] = full.scatter(1, rows[:, :, None, None].expand(B, R, n_cp, T), got[name])
    for name in ("ok", "gain", "oos"):
        full = got[name].new_zeros(B, C, n_cp)
        out[name] = full.scatter(1, rows[:, :, None].expand(B, R, n_cp), got[name])
    return out


def _prefix(cps: Tensor, ends: Tensor) -> Tensor:
    return torch.searchsorted(cps, ends.contiguous(), right=True) - 1


def _take(x: Tensor, i: Tensor, steps: Tensor) -> Tensor:
    B, C, n_cp, T = x.shape
    n, S = steps.shape[1], steps.shape[2]
    flat = (
        (i.clamp(min=0)[:, :, None] * T + steps.clamp(0, T - 1))
        .reshape(B, 1, n * S)
        .expand(B, C, n * S)
    )
    return x.reshape(B, C, n_cp * T).gather(-1, flat).view(B, C, n, S)


def _per_prefix(x: Tensor, i: Tensor) -> Tensor:
    B, C, _n_cp = x.shape
    return x.gather(2, i.clamp(min=0)[:, None, :].expand(B, C, i.shape[1]))


@torch.no_grad()
def context_effects(
    v: dict[str, Any],
    frames: dict[str, Any],
    mask: Tensor,
    cps: Tensor,
    ends: Tensor,
    patch: int,
    clip: float | None,
    linear: float,
) -> dict[str, Tensor]:
    """Gather input-view features for context tokens."""
    P, L = int(patch), int(frames["raw"].shape[-1])
    i = _prefix(cps, ends)
    j = torch.arange(P, device=ends.device)
    nxt, cur = ends[:, :, None] + j, ends[:, :, None] - P + j
    _mu, sd, f_ok = echo_ops.frame_at_steps(frames, ends)
    ok = _per_prefix(v["ok"], i) & (i >= 0)[:, None, :] & f_ok
    okf = ok.to(sd.dtype)[..., None]
    post = frames["post"]

    def squashed(z: Tensor) -> Tensor:
        z_out: Tensor = post(z)
        return z_out if clip is None else z_out.clamp(-float(clip), float(clip))

    cap = min(float(linear), EFFECT_CAP)
    e_next = (_take(v["eff"], i, nxt) / sd[..., None]).clamp(-cap, cap)
    e_cur = (_take(v["eff"], i, cur) / sd[..., None]).clamp(-cap, cap)
    plain = e_next
    inside = ((cur >= 0) & (cur < L))[:, None]
    own_i = (
        cur.clamp(0, L - 1)[:, None]
        .expand(-1, mask.shape[1], -1, -1)
        .reshape(mask.shape[0], mask.shape[1], -1)
    )
    own = frames["raw"].gather(-1, own_i).view(e_cur.shape)
    seen = (mask.gather(-1, own_i).view(e_cur.shape) & inside).to(sd.dtype) * okf
    cnt = seen.sum(-1, keepdim=True).clamp(min=1.0)
    effect = _take(v["eff"], i, cur) / sd[..., None]
    left = (own - _take(v["fit"], i, cur)) / sd[..., None]
    bare = left + effect
    miss, miss0 = squashed(left) * seen, squashed(bare) * seen

    def centred(z: Tensor) -> Tensor:
        return (z - (z * seen).sum(-1, keepdim=True) / cnt) * seen

    left_c, bare_c, effect_c = centred(left), centred(bare), centred(effect)
    agree = (bare_c * effect_c).sum(-1, keepdim=True) / (
        (bare_c * bare_c).sum(-1, keepdim=True) * (effect_c * effect_c).sum(-1, keepdim=True)
        + 1e-12
    ).sqrt()
    okv = ok.to(sd.dtype)
    return {
        "next": squashed(e_next) * okf,
        "plain": plain * okf,
        "cur": squashed(e_cur) * okf,
        "miss": miss,
        "err": miss.abs().sum(-1, keepdim=True) / cnt,
        "err0": miss0.abs().sum(-1, keepdim=True) / cnt,
        "shape": squashed(left_c).abs().sum(-1, keepdim=True) / cnt,
        "shape0": squashed(bare_c).abs().sum(-1, keepdim=True) / cnt,
        "agree": agree.clamp(-1.0, 1.0),
        "gain": (_per_prefix(v["gain"], i) * okv)[..., None],
        "oos": (_per_prefix(v["oos"], i) * okv)[..., None],
        "ok": ok,
    }


@torch.no_grad()
def block_effects(
    v: dict[str, Any],
    frames: dict[str, Any],
    cps: Tensor,
    origin: Tensor,
    n_steps: int,
    clip: float | None,
    linear: float,
) -> dict[str, Tensor]:
    """Gather input-view features for horizon blocks."""
    i = _prefix(cps, origin)
    steps = origin[:, :, None] + torch.arange(int(n_steps), device=origin.device)
    _mu, sd, f_ok = echo_ops.frame_at_steps(frames, origin)
    ok = _per_prefix(v["ok"], i) & (i >= 0)[:, None, :] & f_ok
    okf = ok.to(sd.dtype)[..., None]
    cap = min(float(linear), EFFECT_CAP)
    e = (_take(v["eff"], i, steps) / sd[..., None]).clamp(-cap, cap)
    e = e * (steps < v["T"])[:, None].to(e.dtype)
    z: Tensor = frames["post"](e)
    if clip is not None:
        z = z.clamp(-float(clip), float(clip))
    okv = ok.to(sd.dtype)
    return {
        "eff": z * okf,
        "plain": e * okf,
        "gain": (_per_prefix(v["gain"], i) * okv)[..., None],
        "oos": (_per_prefix(v["oos"], i) * okv)[..., None],
        "ok": ok,
    }
