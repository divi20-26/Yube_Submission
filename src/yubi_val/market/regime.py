import pandas as pd

from ..models.baseline import MatrixPricingBaseline


class MarketRegimeDetector:
    """Causal rule-based regimes from prior matrix-pricing residuals and current quotes."""

    def fit(self, historical: pd.DataFrame) -> "MarketRegimeDetector":
        if historical.empty:
            raise ValueError("historical data must not be empty")
        self.baseline = MatrixPricingBaseline().fit(historical)
        residuals = self._residuals(historical)
        daily = self._daily(historical, residuals)
        residual = daily["market_residual_bps"].dropna()
        if len(residual) < 3:
            raise ValueError("at least three historical spread observations are required")

        self.residual_center = float(residual.median())
        residual_mad = float((residual - self.residual_center).abs().median() * 1.4826)
        residual_std = float(residual.std())
        self.residual_scale = residual_mad if residual_mad > 0 else max(residual_std, 1.0)

        changes = residual.diff().abs().dropna()
        self.spread_volatility_limit = (
            float(changes.quantile(0.95)) if len(changes) else float("inf")
        )
        rate_changes = daily["benchmark_yield"].diff().abs().dropna() * 10000.0
        self.rate_volatility_limit_bps = (
            float(rate_changes.quantile(0.95)) if len(rate_changes) else float("inf")
        )
        self.bid_ask_limit = float(daily["bid_ask_bps"].quantile(0.90))
        self.volume_floor = float(daily["avg_volume"].quantile(0.10))
        self.training_days = len(daily)
        return self

    def _residuals(self, frame: pd.DataFrame) -> pd.Series:
        expected = self.baseline.predict(frame)
        return pd.Series(
            frame["spread_bps"].to_numpy(dtype=float) - expected,
            index=frame.index,
        )

    @staticmethod
    def _daily(frame: pd.DataFrame, residuals: pd.Series) -> pd.DataFrame:
        rows = frame.copy()
        rows["_date"] = pd.to_datetime(rows["timestamp"], errors="raise").dt.normalize()
        rows["market_residual_bps"] = residuals.to_numpy(dtype=float)
        daily = rows.groupby("_date", sort=True).agg(
            market_residual_bps=("market_residual_bps", "median"),
            benchmark_yield=("benchmark_yield", "median"),
            bid_ask_bps=("bid_ask_bps", "median"),
            avg_volume=("avg_volume", "median"),
        )
        return daily

    def predict(
        self,
        frame: pd.DataFrame,
        historical: pd.DataFrame,
    ) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(
                columns=[
                    "market_regime",
                    "regime_spread_z",
                    "prior_spread_volatility_bps",
                    "rate_move_bps",
                ],
                index=frame.index,
            )
        combined = pd.concat([historical, frame], ignore_index=True)
        residuals = self._residuals(combined)
        daily = self._daily(combined, residuals)
        daily["prior_spread_level"] = (
            daily["market_residual_bps"].rolling(5, min_periods=1).median().shift(1)
        )
        daily["prior_spread_volatility_bps"] = (
            daily["market_residual_bps"].diff().abs().shift(1).rolling(5, min_periods=1).median()
        )
        daily["rate_move_bps"] = daily["benchmark_yield"].diff().abs() * 10000.0
        daily["regime_spread_z"] = (
            daily["prior_spread_level"] - self.residual_center
        ) / self.residual_scale

        regimes = []
        for row in daily.itertuples():
            spread_z = float(row.regime_spread_z) if pd.notna(row.regime_spread_z) else 0.0
            prior_volatility = (
                float(row.prior_spread_volatility_bps)
                if pd.notna(row.prior_spread_volatility_bps)
                else 0.0
            )
            rate_move = float(row.rate_move_bps) if pd.notna(row.rate_move_bps) else 0.0
            illiquid = (
                row.bid_ask_bps >= self.bid_ask_limit
                or row.avg_volume <= self.volume_floor
            )
            volatile = (
                prior_volatility > self.spread_volatility_limit
                or rate_move > self.rate_volatility_limit_bps
            )
            if spread_z >= 3.0 and (illiquid or volatile):
                regime = "crisis-like"
            elif spread_z >= 2.0 or (illiquid and volatile):
                regime = "stressed"
            elif volatile:
                regime = "volatile"
            else:
                regime = "normal"
            regimes.append(regime)
        daily["market_regime"] = regimes

        result_dates = pd.to_datetime(frame["timestamp"], errors="raise").dt.normalize()
        selected = daily.reindex(result_dates.to_numpy())
        selected.index = frame.index
        return selected[
            [
                "market_regime",
                "regime_spread_z",
                "prior_spread_volatility_bps",
                "rate_move_bps",
            ]
        ].fillna({"market_regime": "normal", "regime_spread_z": 0.0,
                  "prior_spread_volatility_bps": 0.0, "rate_move_bps": 0.0})
