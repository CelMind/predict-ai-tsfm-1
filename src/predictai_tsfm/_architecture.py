"""Standalone PyTorch implementation of the Predict.ai TSFM-1 Hybrid DHF architecture."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from predictai_tsfm import _echo as echo_ops
from predictai_tsfm import _inview as inview_ops
from predictai_tsfm.errors import IncompatibleCheckpointError
from predictai_tsfm.series import TimeSeries

ROLE_TARGET = 0
ROLE_PAST_COV = 1
ROLE_FUTURE_COV = 2

CHRONOS_LEVELS: tuple[float, ...] = (
    0.01,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.99,
)

_SINH_CLAMP = 60.0
_GATE_GAIN = 1.25
_DAY = 86_400.0
_MONTH = 30.4375 * _DAY
_QUARTER = 91.3125 * _DAY
_YEAR = 365.25 * _DAY
_ALIAS_S: dict[str, float] = {
    "ns": 1e-9,
    "N": 1e-9,
    "us": 1e-6,
    "U": 1e-6,
    "ms": 1e-3,
    "L": 1e-3,
    "s": 1.0,
    "S": 1.0,
    "min": 60.0,
    "T": 60.0,
    "h": 3600.0,
    "H": 3600.0,
    "bh": 3600.0,
    "BH": 3600.0,
    "D": _DAY,
    "B": _DAY,
    "C": _DAY,
    "W": 7 * _DAY,
    "M": _MONTH,
    "ME": _MONTH,
    "MS": _MONTH,
    "BM": _MONTH,
    "BME": _MONTH,
    "BMS": _MONTH,
    "SM": _MONTH / 2,
    "SME": _MONTH / 2,
    "SMS": _MONTH / 2,
    "Q": _QUARTER,
    "QE": _QUARTER,
    "QS": _QUARTER,
    "BQ": _QUARTER,
    "BQE": _QUARTER,
    "BQS": _QUARTER,
    "A": _YEAR,
    "Y": _YEAR,
    "YE": _YEAR,
    "YS": _YEAR,
    "AS": _YEAR,
    "BA": _YEAR,
    "BY": _YEAR,
    "BYE": _YEAR,
    "BAS": _YEAR,
    "BYS": _YEAR,
}
_FREQ_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)?\s*([A-Za-z]+)(?:-[A-Za-z0-9]+)?\s*$")


def interval_seconds(freq: str | None) -> float | None:
    """Convert a pandas frequency alias into approximate seconds per step."""
    if not freq:
        return None
    m = _FREQ_RE.match(str(freq))
    if not m:
        return None
    n = float(m.group(1)) if m.group(1) else 1.0
    alias = m.group(2)
    unit = _ALIAS_S.get(alias) or _ALIAS_S.get(alias.lower()) or _ALIAS_S.get(alias.upper())
    if unit is None or n <= 0:
        return None
    return n * unit


def series_sample_rate(item: TimeSeries) -> float:
    """Return sampling rate in Hz from timestamps or frequency, defaulting to 1.0 Hz."""
    iv = interval_seconds(item.freq)
    if iv is None and item.timestamps is not None and len(item.timestamps) >= 2:
        diffs = np.diff(item.timestamps[-4096:].asi8).astype(np.float64) / 1e9
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if diffs.size:
            iv = float(np.median(diffs))
    if iv is not None and math.isfinite(iv) and iv > 0:
        return 1.0 / iv
    return 1.0


def standardise_context(
    values: Tensor, mask: Tensor, min_obs: int = 8, eps: float = 1e-6
) -> tuple[Tensor, Tensor]:
    """Per-channel float64 standardization over observed steps."""
    v64 = torch.where(mask, values, torch.zeros_like(values)).to(torch.float64)
    m = mask.to(torch.float64)
    n = m.sum(-1).clamp(min=1.0)
    loc64 = v64.sum(-1) / n
    var = (((v64 - loc64[..., None]) * m) ** 2).sum(-1) / n
    sc64 = var.sqrt()
    few = m.sum(-1) < min_obs
    bad = (sc64 < eps) | few | ~torch.isfinite(sc64)
    sc64 = torch.where(bad, torch.ones_like(sc64), sc64)
    loc64 = torch.where(few | ~torch.isfinite(loc64), torch.zeros_like(loc64), loc64)
    z = ((v64 - loc64[..., None]) / sc64[..., None]).to(values.dtype)
    z = torch.where(mask & torch.isfinite(z), z, torch.zeros_like(z))
    loc, sc = loc64.to(values.dtype), sc64.to(values.dtype)
    sc = torch.where(sc > 0, sc, torch.ones_like(sc))
    return z, torch.stack([loc, sc], dim=-1)


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return y.to(x.dtype)


class ResidualBlockMLP(nn.Module):
    """Two-layer SiLU residual MLP with skip projection."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, *, bias: bool = True) -> None:
        super().__init__()
        self.hidden = nn.Linear(d_in, d_hidden, bias=bias)
        self.out = nn.Linear(d_hidden, d_out, bias=bias)
        self.res = nn.Linear(d_in, d_out, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.out(F.silu(self.hidden(x))) + self.res(x)
        return out


class SwiGLU(nn.Module):
    """Gated linear unit feed-forward block."""

    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return out


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_split_rope(
    q: Tensor, k: Tensor, t: Tensor, *, theta: float, rotary_frac: float, in_patch: float
) -> tuple[Tensor, Tensor]:
    hd = q.shape[-1]
    n_rot = int(hd * rotary_frac)
    n_rot -= n_rot % 2
    if n_rot < 2:
        return q, k
    pos = t.float() / in_patch
    half = n_rot // 2
    inv = theta ** (-torch.arange(0, half, device=pos.device, dtype=torch.float32) / half)
    if hd > n_rot:
        inv = torch.cat([inv, torch.zeros(hd // 2 - half, device=pos.device, dtype=torch.float32)])
    ang = pos[..., None] * inv
    ang = torch.cat([ang, ang], dim=-1)
    cos = ang.cos().to(q.dtype)
    sin = ang.sin().to(q.dtype)
    if pos.dim() == 1:
        cos, sin = cos[None, None], sin[None, None]
    else:
        cos, sin = cos[:, None], sin[:, None]
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def _additive_mask(allowed: Tensor, dtype: torch.dtype) -> Tensor:
    out = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
    return out.masked_fill(~allowed, float("-inf"))


class TimeAttention(nn.Module):
    """Causal temporal attention with QK-RMSNorm, split RoPE, and output gate."""

    def __init__(
        self, d: int, head_dim: int, *, theta: float, rotary_frac: float, patch: int
    ) -> None:
        super().__init__()
        self.hd = head_dim
        self.n_heads = max(1, round(d / head_dim))
        inner = self.n_heads * head_dim
        self.theta = theta
        self.rotary_frac = rotary_frac
        self.patch = float(patch)
        self.q_proj = nn.Linear(d, inner, bias=False)
        self.k_proj = nn.Linear(d, inner, bias=False)
        self.v_proj = nn.Linear(d, inner, bias=False)
        self.o_proj = nn.Linear(inner, d, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.gate_proj = nn.Linear(d, inner, bias=False)

    def forward(
        self, x: Tensor, token_mask: Tensor, t_centre: Tensor, attn_allowed: Tensor
    ) -> Tensor:
        B, C, T, D = x.shape
        N = B * C
        xf = x.reshape(N, T, D)
        mf = token_mask.reshape(N, T)
        xf = xf * mf[..., None].to(xf.dtype)
        q = self.q_proj(xf).view(N, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(xf).view(N, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(xf).view(N, T, self.n_heads, self.hd).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = _apply_split_rope(
            q, k, t_centre, theta=self.theta, rotary_frac=self.rotary_frac, in_patch=self.patch
        )
        allowed = attn_allowed
        if allowed.shape[0] not in (1, N):
            allowed = allowed.repeat_interleave(N // allowed.shape[0], dim=0)
        allowed = allowed & mf[:, None, None, :]
        diag = torch.eye(T, dtype=torch.bool, device=x.device)[None, None]
        attn_mask = _additive_mask(allowed | diag, q.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).reshape(N, T, self.n_heads * self.hd)
        o = o * torch.sigmoid(self.gate_proj(xf))
        out: Tensor = self.o_proj(o).view(B, C, T, D)
        return out


class VariateAttention(nn.Module):
    """Cross-variate attention with asymmetric masking and known-future firewall."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.h = heads if d % heads == 0 else 1
        self.hd = d // self.h
        self.qkv_proj = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)

    def forward(self, x: Tensor, role: Tensor, token_mask: Tensor) -> Tensor:
        B, C, T, D = x.shape
        key_ok = token_mask.permute(0, 2, 1)[:, :, None, None, :]
        eye = torch.eye(C, dtype=torch.bool, device=role.device)[None, None, None]
        base = key_ok | eye
        is_k = role == ROLE_FUTURE_COV
        fire = ~is_k[:, None, None, :, None] | is_k[:, None, None, None, :]
        is_t = role == ROLE_TARGET
        q_t = is_t[:, None, None, :, None]
        k_t = is_t[:, None, None, None, :]
        ok = (q_t | ~k_t) & fire
        allowed = base & (ok | eye)
        qkv = self.qkv_proj(x).view(B, C, T, 3, self.h, self.hd).permute(3, 0, 2, 4, 1, 5)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        mask = _additive_mask(allowed, q.dtype)
        o = F.scaled_dot_product_attention(
            q.reshape(B * T, self.h, C, self.hd),
            k.reshape(B * T, self.h, C, self.hd),
            v.reshape(B * T, self.h, C, self.hd),
            attn_mask=mask.reshape(B * T, 1, C, C),
        )
        o = o.view(B, T, self.h, C, self.hd).permute(0, 3, 1, 2, 4).reshape(B, C, T, D)
        o = o * torch.sigmoid(self.gate_proj(x))
        out: Tensor = self.o_proj(o)
        return out


class HybridDHFBlock(nn.Module):
    """One repeated group of two temporal layers, one cross-variate layer, and two SwiGLU FFNs."""

    def __init__(
        self,
        d: int,
        head_dim: int,
        cross_heads: int,
        ffn_hidden: int,
        ms: float,
        *,
        theta: float,
        rotary_frac: float,
        patch: int,
    ) -> None:
        super().__init__()
        self.ms = ms
        self.norm1 = RMSNorm(d)
        self.attn1 = TimeAttention(d, head_dim, theta=theta, rotary_frac=rotary_frac, patch=patch)
        self.norm2 = RMSNorm(d)
        self.ffn1 = SwiGLU(d, ffn_hidden)
        self.norm3 = RMSNorm(d)
        self.attn2 = TimeAttention(d, head_dim, theta=theta, rotary_frac=rotary_frac, patch=patch)
        self.norm4 = RMSNorm(d)
        self.cross = VariateAttention(d, cross_heads)
        self.norm5 = RMSNorm(d)
        self.ffn2 = SwiGLU(d, ffn_hidden)

    def forward(
        self,
        x: Tensor,
        role: Tensor,
        token_mask: Tensor,
        t_centre: Tensor,
        attn_allowed: Tensor,
    ) -> Tensor:
        x = x + self.ms * self.attn1(self.norm1(x), token_mask, t_centre, attn_allowed)
        x = x + self.ms * self.ffn1(self.norm2(x))
        x = x + self.ms * self.attn2(self.norm3(x), token_mask, t_centre, attn_allowed)
        x = x + self.ms * self.cross(self.norm4(x), role, token_mask)
        x = x + self.ms * self.ffn2(self.norm5(x))
        return x


def _monotone_cumsum_gap(raw: Tensor, levels: tuple[float, ...], width_factor: float) -> Tensor:
    m = levels.index(0.5)
    widths = [0.0] * len(levels)
    for i in range(m + 1, len(levels)):
        widths[i] = levels[i] - levels[i - 1]
    for i in range(m):
        widths[i] = levels[i + 1] - levels[i]
    w = torch.tensor(widths, device=raw.device, dtype=raw.dtype)
    inc = width_factor * w * F.softplus(raw)
    median = raw[..., m : m + 1]
    up = torch.cumsum(inc[..., m + 1 :], dim=-1)
    down = torch.flip(torch.cumsum(torch.flip(inc[..., :m], dims=[-1]), dim=-1), dims=[-1])
    big = torch.finfo(raw.dtype).max
    return torch.cat([median - down, median, median + up], dim=-1).clamp(min=-big, max=big)


def _select_levels(q: Tensor, known: tuple[float, ...], levels: tuple[float, ...]) -> Tensor:
    idx: list[int] = []
    for lv in levels:
        j = next((i for i, k in enumerate(known) if abs(k - lv) < 1e-9), None)
        if j is None:
            outs = []
            K = len(known)
            for req in levels:
                if req <= known[0]:
                    outs.append(q[..., 0])
                elif req >= known[-1]:
                    outs.append(q[..., K - 1])
                else:
                    hi = next(i for i in range(1, K) if known[i] >= req)
                    lo = hi - 1
                    w = (req - known[lo]) / (known[hi] - known[lo])
                    outs.append(q[..., lo] * (1.0 - w) + q[..., hi] * w)
            return torch.stack(outs, dim=-1)
        idx.append(j)
    return q[..., idx]


class TSFM1Network(nn.Module):
    """Unified Predict.ai TSFM-1 Hybrid DHF transformer for all five model sizes."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.d = int(config["width"])
        self.repeat = int(config["repeat"])
        self.patch = int(config.get("patch", 16))
        self.head_dim = int(config["head_dim"])
        self.cross_heads = int(config["cross_heads"])
        self.ffn_hidden = int(config["ffn_hidden"])
        self.n_max = int(config.get("max_horizon_patches", 45))
        self.theta = float(config.get("rope_theta", 10000.0))
        self.rotary_frac = float(config.get("rotary_frac", 0.5))
        self.echo_lags = int(config.get("echo_lags", 2))
        self.echo_profile = int(config.get("echo_profile", 8))
        self.echo_shrink = float(config.get("echo_shrink", 3.0))
        self.echo_checkpoints = int(config.get("echo_checkpoints", 8))
        self.echo_max_lag = int(config.get("echo_max_lag", 2048))
        self.input_view = int(config.get("input_view", 16))
        self.input_ridge = float(config.get("input_ridge", 0.01))
        self.target_clip = float(config.get("target_clip", 20.0))
        self.clip_nonnegative = bool(config.get("clip_nonnegative", True))
        self.quantile_cap_k = float(config.get("quantile_cap_k", 10000.0))
        self.mirror_average = bool(config.get("mirror_average", True))
        self.quantile_levels = CHRONOS_LEVELS
        self.K = len(self.quantile_levels)

        ms = 8.0 / float(self.repeat * 5)
        self.tokenizer = ResidualBlockMLP(self.patch * 3, 2 * self.d, self.d, bias=True)
        self.blocks = nn.ModuleList(
            [
                HybridDHFBlock(
                    self.d,
                    self.head_dim,
                    self.cross_heads,
                    self.ffn_hidden,
                    ms,
                    theta=self.theta,
                    rotary_frac=self.rotary_frac,
                    patch=self.patch,
                )
                for _ in range(self.repeat)
            ]
        )
        self.final_norm = RMSNorm(self.d)
        self.offset_embed = nn.Parameter(torch.zeros(self.n_max, self.d))
        self.anchor_norm = RMSNorm(self.d)
        self.anchor_proj = nn.Linear(self.d, self.d, bias=False)

        views = 1 + (self.echo_profile > 0) + (self.echo_shrink > 0)
        echo_in = self.echo_lags * (
            4 * self.patch
            + 2
            + ((3 * self.patch + 4) if self.echo_profile > 0 else 0)
            + (2 * self.patch if self.echo_shrink > 0 else 0)
        )
        self.echo_in = nn.Linear(echo_in, self.d, bias=False)
        self.echo_gate = nn.Linear(self.d, self.echo_lags * views * self.patch, bias=False)
        self.inview_in = nn.Linear(3 * self.patch + 8, self.d, bias=False)
        self.inview_gate = nn.Linear(self.d, self.patch, bias=False)
        self.head = ResidualBlockMLP(self.d, 2 * self.d, self.K * self.patch, bias=False)

    # ------------------------------------------------------------------ causal scaler
    @staticmethod
    def _post(z: Tensor) -> Tensor:
        return torch.asinh(z)

    @staticmethod
    def _unpost(y: Tensor) -> Tensor:
        return torch.sinh(y.clamp(-_SINH_CLAMP, _SINH_CLAMP))

    @staticmethod
    def _binary(x: Tensor, m: Tensor) -> Tensor:
        big = torch.finfo(x.dtype).max
        mb = m.bool()
        lo = torch.where(mb, x, torch.full_like(x, big)).amin(-1)
        hi = torch.where(mb, x, torch.full_like(x, -big)).amax(-1)
        return ((x == lo[..., None]) | (x == hi[..., None]) | ~mb).all(-1)

    def _running(self, x: Tensor, m: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        n = m.cumsum(-1)
        s1 = (x * m).cumsum(-1)
        mu = s1 / n.clamp(min=1.0)
        prev = torch.zeros_like(mu)
        prev[..., 1:] = mu[..., :-1]
        m2 = ((x - prev) * (x - mu) * m).cumsum(-1)
        L = x.shape[-1]
        t = torch.arange(L, device=x.device)
        idx = L - 1 - ((L - 1 - t) // self.patch) * self.patch
        n, mu, m2 = n.index_select(-1, idx), mu.index_select(-1, idx), m2.index_select(-1, idx)
        den = (n - 1.0).clamp(min=1.0)
        sd = (m2 / den).clamp(min=0.0).sqrt().clamp(min=1e-6)
        mu = torch.where(n >= 1.0, mu, torch.zeros_like(mu))
        sd = torch.where(n >= 1.0, sd, torch.ones_like(sd))
        return mu, sd, n

    def _scale_batch(
        self,
        context: Tensor,
        context_mask: Tensor,
        future_cov: Tensor,
        future_cov_mask: Tensor,
        role: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        x = context * context_mask.to(context.dtype)
        m = context_mask.to(x.dtype)
        mu, sd, n = self._running(x, m)
        loc, sc = mu[..., -1], sd[..., -1]
        bypass = self._binary(x, m)
        loc = torch.where(bypass, torch.zeros_like(loc), loc)
        sc = torch.where(bypass, torch.ones_like(sc), sc)
        z_ctx = self._post((x - mu) / sd) * m
        z_ctx = torch.where(bypass[..., None], self._post(x) * m, z_ctx)

        fcm = future_cov_mask.to(x.dtype)
        fc = self._post((future_cov - loc[..., None]) / sc[..., None]) * fcm
        fc = fc * (role == ROLE_FUTURE_COV)[..., None].to(x.dtype)

        known = role == ROLE_FUTURE_COV
        if bool(known.any()):
            fcm_k = fcm * known[..., None].to(x.dtype)
            allx = torch.cat([x, future_cov * fcm_k], -1)
            allm = torch.cat([m, fcm_k], -1)
            nk = allm.sum(-1)
            lock = (allx * allm).sum(-1) / nk.clamp(min=1.0)
            vark = (((allx - lock[..., None]) * allm) ** 2).sum(-1) / (nk - 1.0).clamp(min=1.0)
            sdk = vark.clamp(min=0.0).sqrt().clamp(min=1e-6)
            sdk = torch.where(nk >= 1.0, sdk, torch.ones_like(sdk))
            use = known & (nk >= 1.0) & ~bypass
            z_row = self._post((x - lock[..., None]) / sdk[..., None]) * m
            fc_row = self._post((future_cov - lock[..., None]) / sdk[..., None]) * fcm_k
            z_ctx = torch.where(use[..., None], z_row, z_ctx)
            fc = torch.where(use[..., None], fc_row, fc)

        ok = ((n >= 2.0) & (sd > 1e-5)) | bypass[..., None]
        f_mu = torch.where(bypass[..., None], torch.zeros_like(mu), mu)
        f_sd = torch.where(bypass[..., None], torch.ones_like(sd), sd)
        frames: dict[str, Any] = {
            "raw": x,
            "mu": f_mu,
            "sd": f_sd,
            "ok": ok,
            "post": self._post,
            "unpost": self._unpost,
            "future": future_cov * fcm,
            "future_mask": future_cov_mask,
        }
        scale2 = torch.stack([loc, sc], dim=-1)
        return z_ctx, fc, scale2, frames

    # ------------------------------------------------------------------ tokenizer
    def _step_features(self, vals: Tensor, mask: Tensor, sample_rate: Tensor) -> Tensor:
        v = vals * mask.to(vals.dtype)
        miss = 1.0 - mask.to(vals.dtype)
        interval = 1.0 / sample_rate.clamp(min=1e-9)
        rate = (torch.log10(interval) / 7.0).to(vals.dtype)[:, None, None].expand_as(vals)
        return torch.stack([v, miss, rate], dim=-1)

    def _patchify(
        self, vals: Tensor, mask: Tensor, sample_rate: Tensor, *, left: bool
    ) -> tuple[Tensor, Tensor, Tensor]:
        P = self.patch
        pad = (-vals.shape[-1]) % P
        if pad:
            v = F.pad(vals, (pad, 0) if left else (0, pad))
            m = F.pad(mask, (pad, 0) if left else (0, pad), value=False)
        else:
            v, m = vals, mask
        feats = self._step_features(v, m, sample_rate)
        u = feats.unfold(2, P, P)
        pf = u.reshape(*u.shape[:3], -1)
        pm = m.unfold(2, P, P).any(-1)
        if left:
            pm = pm | pm.cummax(dim=-1).values
        T = pf.shape[2]
        end = (torch.arange(T, device=vals.device) + 1) * P - (pad if left else 0)
        return self.tokenizer(pf), pm, end

    # ------------------------------------------------------------------ self-echo + input view
    @staticmethod
    def _cycles(cps: Tensor, ends: Tensor, lag: Tensor) -> Tensor:
        pre = echo_ops.prefix_at(cps, ends)[:, None, :, None].to(torch.float32)
        c = pre / lag.clamp(min=1).to(torch.float32)
        return torch.where(
            lag > 0, torch.log2(c.clamp(min=1.0)).clamp(max=8.0) / 8.0, torch.zeros_like(c)
        )

    @staticmethod
    def _echo_feats(
        tgt: Tensor, ok_t: Tensor, diff: Tensor | None = None, ok_d: Tensor | None = None
    ) -> Tensor:
        z = torch.zeros_like(tgt)
        if diff is None or ok_d is None:
            diff_v, okd, err = z, z, z[..., :1]
        else:
            okd = ok_d.to(tgt.dtype)
            diff_v = diff
            err = (diff_v.abs() * okd).sum(-1, keepdim=True) / okd.sum(-1, keepdim=True).clamp(
                min=1.0
            )
        has = ok_t.any(-1, keepdim=True).to(tgt.dtype)
        return torch.cat([tgt, ok_t.to(tgt.dtype), diff_v, okd, err, has], -1).flatten(3)

    @staticmethod
    def _profile_feats(
        prof: Tensor,
        ok_p: Tensor,
        share: Tensor,
        rho: Tensor,
        cyc: Tensor,
        diff: Tensor | None = None,
        ok_d: Tensor | None = None,
        sig: Tensor | None = None,
        spread: Tensor | None = None,
    ) -> Tensor:
        if diff is None or ok_d is None:
            diff_v, err = torch.zeros_like(prof), torch.zeros_like(prof[..., :1])
        else:
            okd = ok_d.to(prof.dtype)
            diff_v = diff
            err = (diff_v.abs() * okd).sum(-1, keepdim=True) / okd.sum(-1, keepdim=True).clamp(
                min=1.0
            )
        okf = ok_p.to(prof.dtype)
        behind = (share * okf).sum(-1, keepdim=True) / okf.sum(-1, keepdim=True).clamp(min=1.0)
        parts = [
            prof,
            okf,
            diff_v,
            err,
            behind,
            rho[..., None].to(prof.dtype),
            cyc[..., None].to(prof.dtype),
        ]
        if sig is not None and spread is not None:
            parts += [sig, spread]
        return torch.cat(parts, -1).flatten(3)

    def _prepare_echo_and_inview(
        self,
        frames: dict[str, Any],
        context_mask: Tensor,
        role: Tensor,
        sample_rate: Tensor,
        n_ahead: int,
    ) -> dict[str, Any]:
        cps, lags, rho = echo_ops.causal_lags(
            frames["raw"],
            context_mask,
            self.echo_lags,
            self.echo_checkpoints,
            max_lag=self.echo_max_lag,
            with_strength=True,
        )
        keep = (role != ROLE_FUTURE_COV)[:, :, None, None]
        lags = lags * keep.to(lags.dtype)
        rho = rho * keep.to(rho.dtype)
        plain_clip = float(self._unpost(torch.tensor(self.target_clip, device=context_mask.device)))

        inview: dict[str, Any] | None = None
        known = role == ROLE_FUTURE_COV
        rows = torch.nonzero(known.any(1), as_tuple=False)[:, 0]
        if rows.numel() > 0:
            whole = rows.numel() == known.shape[0]

            def take(t: Tensor) -> Tensor:
                return t if whole else t.index_select(0, rows)

            cal = inview_ops.calendar_period(take(sample_rate))[:, None, None]
            C, n_cp = int(known.shape[1]), int(cps.numel())
            period = torch.where(
                (cal >= 2) & (2 * cal <= int(cps[-1])), cal, torch.zeros_like(cal)
            ).expand(-1, C, n_cp)
            sub = {
                "raw": take(frames["raw"]),
                "mu": take(frames["mu"]),
                "sd": take(frames["sd"]),
                "ok": take(frames["ok"]),
                "post": frames["post"],
            }
            sub_mask = take(context_mask)
            fits = inview_ops.causal_effects(
                sub["raw"],
                sub_mask,
                take(known),
                take(frames["future"]),
                take(frames["future_mask"]),
                cps,
                period,
                n_ahead,
                self.input_view,
                self.input_ridge,
            )
            if fits is not None:
                inview = {
                    "fits": fits,
                    "frames": sub,
                    "mask": sub_mask,
                    "rows": None if whole else rows,
                    "B": int(known.shape[0]),
                }
        return {
            "frames": frames,
            "mask": context_mask,
            "cps": cps,
            "lags": lags,
            "rho": rho,
            "clip": self.target_clip,
            "linear": plain_clip,
            "plain_clip": plain_clip,
            "inview": inview,
        }

    @staticmethod
    def _scatter_items(x: Tensor, iv: dict[str, Any]) -> Tensor:
        if iv["rows"] is None:
            return x
        out = x.new_zeros(iv["B"], *x.shape[1:])
        out[iv["rows"]] = x
        return out

    # ------------------------------------------------------------------ single forecast pass
    def _forecast_pass(
        self,
        context: Tensor,
        context_mask: Tensor,
        future_cov: Tensor,
        future_cov_mask: Tensor,
        role: Tensor,
        sample_rate: Tensor,
        horizon: int,
        levels: tuple[float, ...],
    ) -> tuple[Tensor, Tensor]:
        B, C, _L = context.shape
        P = self.patch
        n_h = -(-horizon // P)

        z_ctx, fc, scale2, frames = self._scale_batch(
            context, context_mask, future_cov, future_cov_mask, role
        )
        x_ctx, m_ctx, end_ctx = self._patchify(z_ctx, context_mask, sample_rate, left=True)
        t_ctx = end_ctx.to(torch.float32) - (P - 1) / 2.0 - 1.0
        T_ctx = x_ctx.shape[2]
        ends_b = end_ctx[None].expand(B, -1)

        is_fc_3d = (role == ROLE_FUTURE_COV)[..., None]
        fc_mask = future_cov_mask & is_fc_3d
        fx, fm, _fend = self._patchify(fc * fc_mask.to(fc.dtype), fc_mask, sample_rate, left=False)
        if fx.shape[2] < n_h:
            pad_n = n_h - fx.shape[2]
            fx = F.pad(fx, (0, 0, 0, pad_n))
            fm = F.pad(fm, (0, pad_n), value=False)
        else:
            fx, fm = fx[:, :, :n_h], fm[:, :, :n_h]

        echo = self._prepare_echo_and_inview(frames, context_mask, role, sample_rate, n_h * P)

        # Context echo + input view
        lag_c = echo_ops.lags_at(echo["cps"], echo["lags"], ends_b)
        vc = echo_ops.context_views(
            frames,
            context_mask,
            lag_c,
            ends_b,
            P,
            self.echo_profile,
            echo["clip"],
            self.echo_shrink,
            echo["linear"],
        )
        own, ok_o = vc["own"][:, :, :, None, :], vc["own_ok"][:, :, :, None, :]
        ok_d = vc["cur_ok"] & ok_o
        diff = (own - vc["cur"]) * ok_d.to(vc["next"].dtype)
        c_feats = self._echo_feats(vc["next"], vc["next_ok"], diff, ok_d)
        ok_pd = vc["pcur_ok"] & ok_o
        pdiff = (own - vc["pcur"]) * ok_pd.to(vc["next"].dtype)
        rho_c = echo_ops.lags_at(echo["cps"], echo["rho"], ends_b)
        c_feats = torch.cat(
            [
                c_feats,
                self._profile_feats(
                    vc["prof"],
                    vc["prof_ok"],
                    vc["prof_share"],
                    rho_c,
                    self._cycles(echo["cps"], ends_b, lag_c),
                    pdiff,
                    ok_pd,
                    vc["sig"],
                    vc["spread"],
                ),
            ],
            -1,
        )
        x_ctx = x_ctx + self.echo_in(c_feats.to(self.echo_in.weight.dtype)).to(x_ctx.dtype)
        if echo["inview"] is not None:
            iv = echo["inview"]
            e_iv = ends_b if iv["rows"] is None else ends_b.index_select(0, iv["rows"])
            iv_c = inview_ops.context_effects(
                iv["fits"],
                iv["frames"],
                iv["mask"],
                echo["cps"],
                e_iv,
                P,
                echo["clip"],
                echo["plain_clip"],
            )
            iv_feats = torch.cat(
                [
                    iv_c["next"],
                    iv_c["cur"],
                    iv_c["miss"],
                    iv_c["err"],
                    iv_c["err0"],
                    iv_c["shape"],
                    iv_c["shape0"],
                    iv_c["agree"],
                    iv_c["gain"],
                    iv_c["oos"],
                    iv_c["ok"][..., None].to(iv_c["next"].dtype),
                ],
                -1,
            )
            emb_c = self.inview_in(iv_feats.to(self.inview_in.weight.dtype)).to(x_ctx.dtype)
            x_ctx = x_ctx + self._scatter_items(emb_c, iv)

        # Answer block slots
        origin = T_ctx - 1
        off = self.offset_embed[
            torch.arange(n_h, device=x_ctx.device).clamp(max=self.n_max - 1)
        ].to(x_ctx.dtype)
        anchor = self.anchor_proj(self.anchor_norm(x_ctx[:, :, origin]))
        slots = off[None, None].expand(B, C, n_h, self.d) + anchor[:, :, None, :]
        use_fc = (role == ROLE_FUTURE_COV)[:, :, None, None] & fm[..., None]
        slots = torch.where(use_fc, fx + off[None, None], slots)

        # Answer block echo + input view
        e_orig = ends_b[:, origin : origin + 1]
        lag_b = echo_ops.lags_at(echo["cps"], echo["lags"], e_orig)
        vb = echo_ops.block_views(
            frames,
            context_mask,
            lag_b,
            e_orig,
            n_h * P,
            self.echo_profile,
            echo["clip"],
            self.echo_shrink,
            echo["linear"],
        )
        rho_b = echo_ops.lags_at(echo["cps"], echo["rho"], e_orig)
        cyc_b = self._cycles(echo["cps"], e_orig, lag_b)
        K_lag = lag_b.shape[-1]

        def to_tokens(arr: Tensor) -> Tensor:
            return arr[:, :, 0, :, : n_h * P].reshape(B, C, K_lag, n_h, P).transpose(2, 3)

        b_tgt, b_ok = to_tokens(vb["echo"]), to_tokens(vb["echo_ok"])
        b_prof, b_okp = to_tokens(vb["prof"]), to_tokens(vb["prof_ok"])
        b_sig = to_tokens(vb["sig"])
        b_feats = torch.cat(
            [
                self._echo_feats(b_tgt, b_ok),
                self._profile_feats(
                    b_prof,
                    b_okp,
                    to_tokens(vb["prof_share"]),
                    rho_b.expand(B, C, n_h, K_lag),
                    cyc_b.expand(B, C, n_h, K_lag),
                    sig=b_sig,
                    spread=to_tokens(vb["spread"]),
                ),
            ],
            -1,
        )
        slots = slots + self.echo_in(b_feats.to(self.echo_in.weight.dtype)).to(slots.dtype)
        b_tgt_all = torch.cat([b_tgt, b_prof, b_sig], 3)
        b_ok_all = torch.cat([b_ok, b_okp, b_okp], 3)
        b_lin = torch.cat([to_tokens(vb["prof_lin"]), to_tokens(vb["sig_lin"])], 3)

        b_inp: Tensor | None = None
        if echo["inview"] is not None:
            iv = echo["inview"]
            o_iv = e_orig if iv["rows"] is None else e_orig.index_select(0, iv["rows"])
            iv_b = inview_ops.block_effects(
                iv["fits"],
                iv["frames"],
                echo["cps"],
                o_iv,
                n_h * P,
                echo["clip"],
                echo["plain_clip"],
            )
            b_sub = iv_b["eff"].shape[0]
            eff = iv_b["eff"][:, :, 0, : n_h * P].reshape(b_sub, C, n_h, P)
            plain = iv_b["plain"][:, :, 0, : n_h * P].reshape(b_sub, C, n_h, P)
            blank = torch.zeros_like(eff)
            iv_bf = torch.cat(
                [
                    eff,
                    blank,
                    blank,
                    eff.new_zeros(b_sub, C, n_h, 5),
                    iv_b["gain"][:, :, 0:1].expand(b_sub, C, n_h, 1),
                    iv_b["oos"][:, :, 0:1].expand(b_sub, C, n_h, 1),
                    iv_b["ok"][:, :, 0, None, None].to(eff.dtype).expand(b_sub, C, n_h, 1),
                ],
                -1,
            )
            emb_b = self.inview_in(iv_bf.to(self.inview_in.weight.dtype)).to(slots.dtype)
            slots = slots + self._scatter_items(emb_b, iv)
            b_inp = self._scatter_items(plain, iv)

        # Combine context and answer slots with causal + two-way known-row attention mask
        x_seq = torch.cat([x_ctx, slots], dim=2)
        m_seq = torch.cat(
            [m_ctx, torch.ones(B, C, n_h, dtype=torch.bool, device=x_ctx.device)], dim=2
        )
        end_h = end_ctx[origin] + P * (torch.arange(n_h, device=x_ctx.device) + 1)
        t_h = end_h.to(torch.float32) - (P - 1) / 2.0 - 1.0
        t_seq = torch.cat([t_ctx, t_h], dim=0)

        T_tot = T_ctx + n_h
        idx = torch.arange(T_tot, device=x_ctx.device)
        allowed = (idx[None, :] <= idx[:, None])[None, None]
        known_flat = (role == ROLE_FUTURE_COV).reshape(-1)
        if bool(known_flat.any()):
            wide = torch.ones((1, 1, T_tot, T_tot), dtype=torch.bool, device=x_ctx.device)
            allowed = torch.where(known_flat[:, None, None, None], wide, allowed)

        h = x_seq
        for block in self.blocks:
            h = block(h, role, m_seq, t_seq, allowed)
        h = self.final_norm(h)
        h_ans = h[:, :, T_ctx : T_ctx + n_h]

        # Echo + input-view copy baselines
        raw_g = self.echo_gate(h_ans)
        g = (
            (_GATE_GAIN * torch.tanh(raw_g))
            .clamp(-1.0, 1.0)
            .reshape(B, C, n_h, b_tgt_all.shape[3], P)
            .float()
        )
        okf = b_ok_all.to(torch.float32)
        k0 = self.echo_lags
        base = (
            (g[:, :, :, :k0] * b_tgt_all[:, :, :, :k0].float() * okf[:, :, :, :k0])
            .sum(3)
            .reshape(B, C, n_h * P)
        )
        plain_base = (
            (g[:, :, :, k0:] * b_lin.float() * okf[:, :, :, k0:]).sum(3).reshape(B, C, n_h * P)
        )
        if b_inp is not None:
            raw_ig = self.inview_gate(h_ans)
            ig = (_GATE_GAIN * torch.tanh(raw_ig)).clamp(-1.0, 1.0).reshape(B, C, n_h, P).float()
            plain_base = plain_base + (ig * b_inp.float()).reshape(B, C, n_h * P)

        # Quantile head
        y_raw = self.head(h_ans).view(B, C, n_h, P, self.K).reshape(B, C, n_h * P, self.K)
        q = _monotone_cumsum_gap(y_raw.float(), self.quantile_levels, 1.0).to(y_raw.dtype)
        q = q + base[:, :, : q.shape[2], None].to(q.dtype)
        under = self._unpost(q.float())
        q = q + (
            self._post(under + plain_base[:, :, : q.shape[2], None].float()) - self._post(under)
        ).to(q.dtype)

        # Inverse causal scaler to batch-standardized units
        loc2, sc2 = scale2.unbind(-1)
        q = self._unpost(q[:, :, :horizon]) * sc2[..., None, None] + loc2[..., None, None]
        if levels != self.quantile_levels:
            q = _select_levels(q, self.quantile_levels, levels)
        return q, scale2

    @torch.no_grad()
    def forecast_batch(
        self,
        context: Tensor,
        context_mask: Tensor,
        future_cov: Tensor,
        future_cov_mask: Tensor,
        role: Tensor,
        sample_rate: Tensor,
        batch_scale: Tensor,
        horizon: int,
        levels: tuple[float, ...],
        *,
        mirror_average: bool | None = None,
    ) -> Tensor:
        """Forecast standardized batch; returns ``(B, C, H, Q)`` in original units."""
        use_mirror = self.mirror_average if mirror_average is None else bool(mirror_average)
        q, sc2 = self._forecast_pass(
            context, context_mask, future_cov, future_cov_mask, role, sample_rate, horizon, levels
        )
        q = torch.cummax(q, dim=-1).values

        if self.quantile_cap_k > 0:
            big = torch.finfo(q.dtype).max
            hi = torch.where(context_mask, context, torch.full_like(context, -big)).amax(-1)
            lo = torch.where(context_mask, context, torch.full_like(context, big)).amin(-1)
            hi = torch.where(context_mask.any(-1), hi, torch.zeros_like(hi))
            lo = torch.where(context_mask.any(-1), lo, torch.zeros_like(lo))
            k = sc2[..., 1] * self.quantile_cap_k
            q = torch.maximum(
                torch.minimum(q, (hi + k)[..., None, None]), (lo - k)[..., None, None]
            )

        if use_mirror:
            qm, sc2_m = self._forecast_pass(
                -context,
                context_mask,
                -future_cov,
                future_cov_mask,
                role,
                sample_rate,
                horizon,
                levels,
            )
            qm = torch.cummax(qm, dim=-1).values
            if self.quantile_cap_k > 0:
                big = torch.finfo(qm.dtype).max
                neg_c = -context
                hi = torch.where(context_mask, neg_c, torch.full_like(neg_c, -big)).amax(-1)
                lo = torch.where(context_mask, neg_c, torch.full_like(neg_c, big)).amin(-1)
                hi = torch.where(context_mask.any(-1), hi, torch.zeros_like(hi))
                lo = torch.where(context_mask.any(-1), lo, torch.zeros_like(lo))
                k = sc2_m[..., 1] * self.quantile_cap_k
                qm = torch.maximum(
                    torch.minimum(qm, (hi + k)[..., None, None]), (lo - k)[..., None, None]
                )
            q = 0.5 * (q + (-qm).flip(-1))

        if self.clip_nonnegative:
            b_loc, b_sc = batch_scale[..., 0], batch_scale[..., 1]
            orig_x = context * b_sc[..., None] + b_loc[..., None]
            nonneg = context_mask.any(-1) & ((orig_x >= 0) | ~context_mask).all(-1)
            floor = (-b_loc / b_sc)[..., None, None].to(q.dtype)
            q = torch.where(nonneg[..., None, None], torch.maximum(q, floor), q)

        b_loc, b_sc = batch_scale[..., 0], batch_scale[..., 1]
        return q * b_sc[..., None, None] + b_loc[..., None, None]


class _RawStepForecaster:
    """Adapter exposing ``TSFM1Network`` to the default model-free forecast pipeline."""

    def __init__(
        self,
        module: TSFM1Network,
        *,
        device: torch.device,
        dtype: torch.dtype,
        mirror_average: bool | None = None,
    ) -> None:
        self.module = module
        self.device = device
        self.dtype = dtype
        self.mirror_average = mirror_average
        self.name = "tsfm-1"

    def forecast(
        self,
        series: Sequence[Any],
        horizon: int,
        levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ) -> list[np.ndarray]:
        by_shape: dict[tuple[int, int, int, int], list[int]] = {}
        for idx, s in enumerate(series):
            V, L = int(s.target.shape[0]), int(s.target.shape[1])
            Cp = 0 if s.past_cov is None else int(s.past_cov.shape[0])
            Ck = 0 if s.known_cov is None else int(s.known_cov.shape[0])
            by_shape.setdefault((V, Cp, Ck, L), []).append(idx)

        out: list[np.ndarray | None] = [None] * len(series)
        for (V, Cp, Ck, L), indices in by_shape.items():
            B = len(indices)
            C = V + Cp + Ck
            ctx_np = np.zeros((B, C, L), dtype=np.float32)
            mask_np = np.zeros((B, C, L), dtype=bool)
            fut_np = np.zeros((B, C, horizon), dtype=np.float32)
            fmask_np = np.zeros((B, C, horizon), dtype=bool)
            roles = np.zeros((B, C), dtype=np.int8)
            roles[:, V : V + Cp] = ROLE_PAST_COV
            roles[:, V + Cp :] = ROLE_FUTURE_COV
            rates = np.ones(B, dtype=np.float32)

            for b, orig_i in enumerate(indices):
                s = series[orig_i]
                iv = s.interval_s if s.interval_s else interval_seconds(s.freq)
                if iv is not None and math.isfinite(iv) and iv > 0:
                    rates[b] = 1.0 / float(iv)
                rows = [np.asarray(s.target, dtype=np.float64)]
                if Cp and s.past_cov is not None:
                    rows.append(np.asarray(s.past_cov, dtype=np.float64))
                if Ck and s.known_cov is not None:
                    rows.append(np.asarray(s.known_cov[:, :L], dtype=np.float64))
                hist = np.concatenate(rows, axis=0)
                obs = np.isfinite(hist)
                ctx_np[b] = np.where(obs, hist, 0.0).astype(np.float32)
                mask_np[b] = obs
                if Ck and s.known_cov is not None:
                    kf = np.asarray(s.known_cov[:, L : L + horizon], dtype=np.float64)
                    kobs = np.isfinite(kf)
                    fut_np[b, V + Cp :, : kf.shape[1]] = np.where(kobs, kf, 0.0).astype(np.float32)
                    fmask_np[b, V + Cp :, : kf.shape[1]] = kobs

            ctx_t = torch.from_numpy(ctx_np)
            mask_t = torch.from_numpy(mask_np)
            z, scale = standardise_context(ctx_t, mask_t)
            fut_t = torch.from_numpy(fut_np)
            fmask_t = torch.from_numpy(fmask_np)
            fut_z = torch.where(
                fmask_t,
                (fut_t - scale[..., 0, None]) / scale[..., 1, None],
                torch.zeros_like(fut_t),
            )
            q = self.module.forecast_batch(
                z.to(device=self.device, dtype=self.dtype),
                mask_t.to(device=self.device),
                fut_z.to(device=self.device, dtype=self.dtype),
                fmask_t.to(device=self.device),
                torch.from_numpy(roles).to(device=self.device),
                torch.from_numpy(rates).to(device=self.device, dtype=self.dtype),
                scale.to(device=self.device, dtype=self.dtype),
                horizon,
                levels,
                mirror_average=self.mirror_average,
            )
            q_np = q[:, :V].detach().float().cpu().numpy()
            for b, orig_i in enumerate(indices):
                out[orig_i] = q_np[b]
        return [item for item in out if item is not None]


class TSFM1Implementation:
    """Registered runtime implementation for ``tsfm1_dhf_v1`` checkpoints."""

    def build(self, config: Mapping[str, Any]) -> nn.Module:
        """Instantiate ``TSFM1Network`` from validated ``config.json``."""
        required = {"width", "repeat", "head_dim", "cross_heads", "ffn_hidden"}
        missing = sorted(required - set(config))
        if missing:
            raise IncompatibleCheckpointError(
                f"Checkpoint config is missing required field(s): {missing}."
            )
        return TSFM1Network(config)

    def predict(
        self,
        module: nn.Module,
        contexts: Sequence[TimeSeries],
        horizon: int,
        quantile_levels: tuple[float, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forecast univariate ``TimeSeries`` through the full TSFM-1 pipeline."""
        from predictai_tsfm._steps import StepSeries, wrap_with_steps

        assert isinstance(module, TSFM1Network)
        items: list[StepSeries] = []
        for idx, item in enumerate(contexts):
            vals = np.asarray(item.values, dtype=np.float64)[None, :]
            rate = series_sample_rate(item)
            iv = (1.0 / rate) if rate != 1.0 else interval_seconds(item.freq)
            extra: dict[str, Any] = {}
            if item.timestamps is not None and len(item.timestamps) >= vals.shape[1]:
                fut_ts = item.future_timestamps(horizon)
                if fut_ts is not None:
                    full_ts = item.timestamps.append(fut_ts)
                    extra["dates"] = full_ts.to_numpy(dtype="datetime64[ns]")
                else:
                    extra["dates"] = item.timestamps.to_numpy(dtype="datetime64[ns]")
                extra["start"] = item.timestamps[0]
            items.append(
                StepSeries(
                    item_id=str(item.id if item.id is not None else idx),
                    target=vals,
                    freq=item.freq,
                    extra=extra,
                    interval_s=iv,
                )
            )

        need_med = not any(abs(lv - 0.5) < 1e-9 for lv in quantile_levels)
        ask_levels = tuple(sorted({*quantile_levels, 0.5})) if need_med else quantile_levels
        med_i = next(i for i, lv in enumerate(ask_levels) if abs(lv - 0.5) < 1e-9)
        keep_idx = (
            [
                next(i for i, a in enumerate(ask_levels) if abs(a - lv) < 1e-9)
                for lv in quantile_levels
            ]
            if need_med
            else None
        )

        raw = _RawStepForecaster(module, device=device, dtype=dtype)
        paths = wrap_with_steps(raw).forecast(items, horizon, ask_levels)
        q_all = np.stack([np.asarray(p[0], dtype=np.float32) for p in paths], axis=0)
        point = q_all[:, :, med_i].copy()
        quantiles = q_all[:, :, keep_idx].copy() if keep_idx is not None else q_all
        return point, quantiles

    def predict_panel(
        self,
        module: nn.Module,
        targets: np.ndarray,
        horizon: int,
        quantile_levels: tuple[float, ...],
        *,
        past_covariates: np.ndarray | None = None,
        future_covariates: np.ndarray | None = None,
        sample_rate_hz: float = 1.0,
        mirror_average: bool | None = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forecast one multivariate panel with optional past and known-future covariates."""
        from predictai_tsfm._steps import StepSeries, wrap_with_steps

        assert isinstance(module, TSFM1Network)
        iv = (1.0 / sample_rate_hz) if sample_rate_hz > 0 and sample_rate_hz != 1.0 else None
        item = StepSeries(
            item_id="panel",
            target=np.asarray(targets, dtype=np.float64),
            past_cov=None
            if past_covariates is None
            else np.asarray(past_covariates, dtype=np.float64),
            known_cov=None
            if future_covariates is None
            else np.asarray(future_covariates, dtype=np.float64),
            interval_s=iv,
        )
        need_med = not any(abs(lv - 0.5) < 1e-9 for lv in quantile_levels)
        ask_levels = tuple(sorted({*quantile_levels, 0.5})) if need_med else quantile_levels
        med_i = next(i for i, lv in enumerate(ask_levels) if abs(lv - 0.5) < 1e-9)
        keep_idx = (
            [
                next(i for i, a in enumerate(ask_levels) if abs(a - lv) < 1e-9)
                for lv in quantile_levels
            ]
            if need_med
            else None
        )

        raw = _RawStepForecaster(module, device=device, dtype=dtype, mirror_average=mirror_average)
        q_np = np.asarray(
            wrap_with_steps(raw).forecast([item], horizon, ask_levels)[0], dtype=np.float32
        )
        point = q_np[:, :, med_i].copy()
        quantiles = q_np[:, :, keep_idx].copy() if keep_idx is not None else q_np
        return point, quantiles
