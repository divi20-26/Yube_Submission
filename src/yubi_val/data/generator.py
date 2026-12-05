import pandas as pd
import numpy as np


RATING_VALUES = {"AAA": 20.0, "AA": 40.0, "A": 70.0, "BBB": 120.0, "BB": 220.0, "B": 380.0}
SECTOR_VALUES = {"Govt": 0.0, "Financial": 25.0, "Industrial": 35.0, "Utility": 45.0}


def liquidity_bucket(days_since_trade: np.ndarray) -> np.ndarray:
    return np.where(days_since_trade <= 5, "high", np.where(days_since_trade <= 30, "medium", "low"))


def generate_data(output_path: str | None = None, seed: int = 42, n_bonds: int = 3000,
                  n_days: int = 400, regime_shift_day: int = 280) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ratings = np.array(list(RATING_VALUES))
    sectors = np.array(list(SECTOR_VALUES))
    day_counts = np.array(["ACT/365", "30/360", "ACT/ACT"])
    seniorities = np.array(["Senior", "Subordinate"])

    rows = []
    for index in range(n_bonds):
        trade_day = index % n_days
        timestamp = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(trade_day))
        rating = rng.choice(ratings)
        sector = rng.choice(sectors)
        maturity_years = float(rng.uniform(1, 15))
        coupon = float(rng.uniform(2.0, 8.0))
        frequency = int(rng.choice([1, 2, 4]))
        day_count = str(rng.choice(day_counts))
        issue_size = float(rng.lognormal(np.log(800), 0.55))
        seniority = str(rng.choice(seniorities))
        callable = int(rng.random() < 0.25)
        days_since_trade = float(np.clip(rng.gamma(1.8, 12), 0, 180))
        avg_volume = float(np.clip(rng.lognormal(np.log(100), 0.8), 1, None))
        bid_ask_bps = float(np.clip(3 + days_since_trade * 0.14 + rng.gamma(1.5, 2), 3, 80))

        benchmark_yield = 0.035 + 0.008 * np.exp(-maturity_years / 7) + 0.002 * np.sin(trade_day / 35)
        market_credit = 25.0 * np.sin(trade_day / 60) + (45.0 if trade_day >= regime_shift_day else 0.0)
        liquidity = 12.0 * np.log1p(days_since_trade)
        size_effect = -12.0 * np.log(issue_size / 500.0)
        callable_effect = 15.0 if callable else 0.0
        seniority_effect = 25.0 if seniority == "Subordinate" else 0.0
        maturity_effect = 3.5 * np.log1p(maturity_years)
        sector_effect = SECTOR_VALUES[sector]

        true_spread = (RATING_VALUES[rating] + sector_effect + maturity_effect + size_effect
                       + callable_effect + seniority_effect + market_credit)
        noise_sd = 8.0 + liquidity
        observed = rng.random() < (0.20 + 0.55 * np.exp(-days_since_trade / 25))
        observed_spread = true_spread + rng.normal(0, noise_sd) if observed else np.nan

        if rng.random() < 0.015:
            observed_spread = (observed_spread + rng.choice([-1, 1]) * 400) if np.isfinite(observed_spread) else observed_spread

        # Flat-curve approximation for the synthetic observed price.
        rate = benchmark_yield + (observed_spread / 10000.0)
        total_periods = max(1, int(round(maturity_years * frequency)))
        periodic_coupon = 100.0 * coupon / 100.0 / frequency
        periodic_rate = rate / frequency
        if observed and np.isfinite(observed_spread):
            price = (periodic_coupon * (1 - (1 + periodic_rate) ** -total_periods) / periodic_rate
                     + 100.0 * (1 + periodic_rate) ** -total_periods)
            if rng.random() < 0.008:
                price = np.nan
        else:
            price = np.nan

        row = {
            "bond_id": f"B{index:05d}", "timestamp": timestamp.strftime("%Y-%m-%d"), "rating": rating,
            "sector": sector, "maturity_years": maturity_years, "coupon": coupon,
            "frequency": frequency, "day_count": day_count, "issue_size": issue_size,
            "seniority": seniority, "callable": callable, "days_since_trade": days_since_trade,
            "avg_volume": avg_volume, "bid_ask_bps": bid_ask_bps,
            "benchmark_yield": benchmark_yield,
            "true_spread_bps": true_spread,
            "spread_bps": observed_spread,
            "price": price,
        }
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame["liquidity_bucket"] = liquidity_bucket(frame["days_since_trade"].to_numpy())
    if rng.random() < 0.02:
        frame.loc[rng.integers(0, len(frame)), "rating"] = None
    if output_path:
        frame.to_csv(output_path, index=False)
    return frame
