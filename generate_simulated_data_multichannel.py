#!/usr/bin/env python3
"""
Simulate multi-channel marketing mix (MMM) data.

Outputs a CSV with columns aligned to the data definition:
- DATE
- revenue (target)
- ooh_S, tv_S, print_S, facebook_S, search_S  (spend)
- facebook_I (impressions proxy)
- search_clicks_P (search performance proxy)
- competitor_sales_B (competitor baseline)

Design:
- Realistic spend patterns (weekday effects, bursts, autocorrelation, occasional campaigns)
- Competitor baseline with drift + seasonality
- Revenue generated from:
    baseline (trend + yearly seasonality)
  + competitor impact (negative)
  + channel contributions using geometric adstock + Hill saturation
  + extra uplift from performance proxies
  + noise
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# -----------------------------
# Helpers: adstock + saturation
# -----------------------------

def geometric_adstock(x: np.ndarray, alpha: float, L_max: int) -> np.ndarray:
    """
    Geometric adstock with max lag L_max.
    x: shape (T,)
    alpha: decay in (0, 1)
    """
    T = len(x)
    out = np.zeros(T, dtype=float)
    for t in range(T):
        # sum_{l=0..L_max} alpha^l * x[t-l] (if t-l >= 0)
        s = 0.0
        max_l = min(L_max, t)
        for l in range(max_l + 1):
            s += (alpha ** l) * x[t - l]
        out[t] = s
    return out


def hill_saturation(x: np.ndarray, ec50: float, slope: float) -> np.ndarray:
    """
    Hill function: x^s / (ec50^s + x^s)
    Returns values in [0,1).
    """
    x = np.asarray(x, dtype=float)
    # guard against negatives
    x = np.clip(x, 0, None)
    num = np.power(x, slope)
    den = np.power(ec50, slope) + num
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


# -----------------------------
# Simulation configuration
# -----------------------------

@dataclass(frozen=True)
class SimConfig:
    start_date: str = "2022-01-01"
    periods: int = 104  # weeks if freq="W", days if freq="D"
    freq: str = "W"     # "D" or "W" recommended
    seed: int = 42

    # Channel list and rough spend levels (per period)
    channels: tuple[str, ...] = ("tv_S", "ooh_S", "print_S", "facebook_S", "search_S")

    # Adstock and saturation parameters per channel (true DGP)
    # alpha controls decay, ec50 controls diminishing returns midpoint, slope controls curvature
    adstock_alpha: dict = None
    adstock_L_max: int = 8

    hill_ec50: dict = None
    hill_slope: dict = None

    # True channel strengths (how much each saturated+adstocked channel contributes)
    beta: dict = None

    # Baseline + noise
    base_level: float = 120_000.0
    trend_per_period: float = 250.0
    yearly_seasonality_amp: float = 0.12  # 12% swings
    noise_sigma: float = 6_000.0

    # Competitor effect
    competitor_base: float = 95_000.0
    competitor_drift: float = 80.0
    competitor_seasonality_amp: float = 0.06
    competitor_beta: float = -0.20  # negative effect on revenue (scaled)

    # Proxies
    facebook_impr_per_dollar: float = 220.0
    facebook_impr_noise: float = 0.12
    search_clicks_per_dollar: float = 0.65
    search_clicks_noise: float = 0.18


def _default_params() -> tuple[dict, dict, dict]:
    ad_alpha = {
        "tv_S": 0.65,
        "ooh_S": 0.55,
        "print_S": 0.45,
        "facebook_S": 0.35,
        "search_S": 0.25,
    }
    hill_ec50 = {
        "tv_S": 180_000,
        "ooh_S": 90_000,
        "print_S": 55_000,
        "facebook_S": 35_000,
        "search_S": 28_000,
    }
    hill_slope = {
        "tv_S": 1.6,
        "ooh_S": 1.4,
        "print_S": 1.25,
        "facebook_S": 1.15,
        "search_S": 1.10,
    }
    beta = {
        "tv_S": 90_000,
        "ooh_S": 38_000,
        "print_S": 18_000,
        "facebook_S": 26_000,
        "search_S": 30_000,
    }
    return ad_alpha, hill_ec50, hill_slope, beta


# -----------------------------
# Main generator
# -----------------------------

def simulate_mmm_data(cfg: SimConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)

    ad_alpha, hill_ec50, hill_slope, beta = _default_params()

    if cfg.adstock_alpha is None:
        cfg = SimConfig(**{**cfg.__dict__, "adstock_alpha": ad_alpha})
    if cfg.hill_ec50 is None:
        cfg = SimConfig(**{**cfg.__dict__, "hill_ec50": hill_ec50})
    if cfg.hill_slope is None:
        cfg = SimConfig(**{**cfg.__dict__, "hill_slope": hill_slope})
    if cfg.beta is None:
        cfg = SimConfig(**{**cfg.__dict__, "beta": beta})

    dates = pd.date_range(cfg.start_date, periods=cfg.periods, freq=cfg.freq)
    t = np.arange(cfg.periods)

    # ---- Baseline (trend + yearly seasonality)
    # For weekly data: yearly cycle ~52; for daily: ~365
    year_period = 52 if cfg.freq.upper().startswith("W") else 365
    baseline = (
        cfg.base_level
        + cfg.trend_per_period * t
        + cfg.base_level * cfg.yearly_seasonality_amp * np.sin(2 * np.pi * t / year_period)
    )

    # ---- Competitor baseline (drift + seasonality + noise)
    competitor_sales = (
        cfg.competitor_base
        + cfg.competitor_drift * t
        + cfg.competitor_base * cfg.competitor_seasonality_amp * np.sin(2 * np.pi * (t + 11) / year_period)
        + rng.normal(0, cfg.competitor_base * 0.02, size=cfg.periods)
    )

    # ---- Generate spend time series (autocorrelated + bursts + occasional campaigns)
    spend = {}
    base_spend_levels = {
        "tv_S": 110_000 if cfg.freq.upper().startswith("W") else 25_000,
        "ooh_S": 55_000 if cfg.freq.upper().startswith("W") else 12_500,
        "print_S": 20_000 if cfg.freq.upper().startswith("W") else 4_500,
        "facebook_S": 28_000 if cfg.freq.upper().startswith("W") else 6_500,
        "search_S": 22_000 if cfg.freq.upper().startswith("W") else 5_500,
    }

    # campaign calendar: a few random “waves”
    n_waves = max(3, cfg.periods // 26)
    wave_centers = rng.choice(cfg.periods, size=n_waves, replace=False)
    wave_width = max(2, cfg.periods // 40)

    wave = np.zeros(cfg.periods)
    for c in wave_centers:
        idx = np.arange(cfg.periods)
        wave += np.exp(-0.5 * ((idx - c) / wave_width) ** 2)
    wave = wave / (wave.max() + 1e-9)  # normalize 0..1

    # channel-specific responsiveness to waves + weekday/seasonal patterns
    for ch in cfg.channels:
        level = base_spend_levels[ch]
        # AR(1) for smoothness
        ar = np.zeros(cfg.periods)
        eps = rng.normal(0, 1, size=cfg.periods)
        phi = 0.75 if ch in ("tv_S", "ooh_S") else 0.60
        for i in range(1, cfg.periods):
            ar[i] = phi * ar[i - 1] + eps[i]

        # seasonality in budgets (e.g., Q4 higher)
        budget_season = 1.0 + 0.18 * np.sin(2 * np.pi * (t - 6) / year_period)

        # wave uplift per channel
        wave_mult = {
            "tv_S": 1.2,
            "ooh_S": 0.9,
            "print_S": 0.6,
            "facebook_S": 0.8,
            "search_S": 0.7,
        }[ch]

        # positive spend with lognormal-ish variability
        raw = (
            level * budget_season
            * (1.0 + 0.28 * wave_mult * wave)
            * np.exp(0.18 * (ar / (np.std(ar) + 1e-9)))
        )

        # occasional “off” periods for print/ooh
        if ch in ("print_S", "ooh_S"):
            off_mask = rng.random(cfg.periods) < 0.04
            raw = raw * (~off_mask)

        spend[ch] = raw

    # ---- Proxies: facebook impressions + search clicks
    facebook_I = (
        spend["facebook_S"] * cfg.facebook_impr_per_dollar
        * (1 + rng.normal(0, cfg.facebook_impr_noise, size=cfg.periods))
    )
    facebook_I = np.clip(facebook_I, 0, None)

    search_clicks_P = (
        spend["search_S"] * cfg.search_clicks_per_dollar
        * (1 + rng.normal(0, cfg.search_clicks_noise, size=cfg.periods))
    )
    search_clicks_P = np.clip(search_clicks_P, 0, None)

    # ---- True channel contributions via adstock + hill saturation
    channel_contrib = np.zeros(cfg.periods)
    for ch in cfg.channels:
        x = spend[ch]
        x_ad = geometric_adstock(x, alpha=cfg.adstock_alpha[ch], L_max=cfg.adstock_L_max)
        x_sat = hill_saturation(x_ad, ec50=cfg.hill_ec50[ch], slope=cfg.hill_slope[ch])
        channel_contrib += cfg.beta[ch] * x_sat

    # ---- Add extra small uplift from performance proxies (optional realism)
    # scaled to be modest relative to base + channel contributions
    proxy_uplift = 0.0006 * facebook_I + 0.35 * search_clicks_P

    # ---- Competitor impact (negative)
    # scale competitor to roughly comparable magnitude
    competitor_scaled = (competitor_sales - competitor_sales.mean()) / (competitor_sales.std() + 1e-9)
    competitor_impact = cfg.competitor_beta * competitor_scaled * 18_000

    # ---- Final revenue + noise
    revenue = baseline + channel_contrib + proxy_uplift + competitor_impact + rng.normal(0, cfg.noise_sigma, size=cfg.periods)

    df = pd.DataFrame(
        {
            "DATE": dates,
            "revenue": revenue,
            "ooh_S": spend["ooh_S"],
            "tv_S": spend["tv_S"],
            "print_S": spend["print_S"],
            "facebook_I": facebook_I,
            "facebook_S": spend["facebook_S"],
            "search_S": spend["search_S"],
            "search_clicks_P": search_clicks_P,
            "competitor_sales_B": competitor_sales,
        }
    )

    # nice rounding for realism
    money_cols = ["revenue", "ooh_S", "tv_S", "print_S", "facebook_S", "search_S", "competitor_sales_B"]
    df[money_cols] = df[money_cols].round(2)
    df["facebook_I"] = df["facebook_I"].round(0).astype(int)
    df["search_clicks_P"] = df["search_clicks_P"].round(0).astype(int)

    return df


def main():
    cfg = SimConfig(
        start_date="2022-01-02",
        periods=156,   # 3 years weekly
        freq="W",
        seed=7,
    )

    df = simulate_mmm_data(cfg)

    out_path = Path("simulated_multi_channel_marketing_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} rows to {out_path.resolve()}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nHead:")
    print(df.head())


if __name__ == "__main__":
    main()
    