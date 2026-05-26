"""
ECS8051 Coursework Part 1 — Stock Return Prediction
====================================================
Author: Preksha Shanbhag (Student ID: 40480172)
Module: ECS8051 Machine Learning — Queen's University Belfast

Goal
----
Predict the next-day log return for sector ETFs using engineered
technical indicators and a Lasso regression model.

Target variable
---------------
    y_t = log(P_{t+1} / P_t)   [1-day ahead log return]

Evaluation metrics
------------------
    - MAE  (Mean Absolute Error)
    - RMSE (Root Mean Squared Error)
    - DA   (Directional Accuracy) — most business-relevant:
           did the model correctly predict up vs down?

Design decisions
----------------
- Lasso (L1 regularisation): drives irrelevant feature weights to zero,
  providing implicit feature selection across 14 technical indicators.
- Walk-forward validation: strictly avoids temporal data leakage by
  training only on past data at each evaluation point.
- Log returns: preferred over raw prices — stationary, normalised across
  tickers with different price scales.

Tickers (Sector ETFs)
---------------------
    XLK — Technology     XLP — Consumer Staples
    XLF — Financials     XLV — Health Care
    XLE — Energy         XLI — Industrials
"""

import numpy as np
import pandas as pd
import os
import json
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error
from math import sqrt


class Student:
    """
    Part 1 baseline model.

    Implements:
        - Feature engineering (14 technical indicators)
        - Lasso regression for next-day log return prediction
        - Results saving (MAE, RMSE, Directional Accuracy)

    Usage
    -----
        model = Student()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
    """

    def __init__(self, config: dict | None = None, random_state: int = 42, out_dir: str = "outputs"):
        self.config = config or {}
        self.random_state = random_state
        np.random.seed(random_state)

        self.out_dir = os.getenv("OUT_DIR", out_dir)
        os.makedirs(self.out_dir, exist_ok=True)

        # Lasso with small alpha — mild L1 regularisation
        # L1 drives irrelevant feature weights to exactly zero (feature selection)
        self.model = Lasso(
            alpha=self.config.get("alpha", 0.001),
            max_iter=10000,
            random_state=random_state
        )
        self.is_fitted = False

    def make_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Construct 14 technical indicators from raw OHLCV price data.

        All features use strictly past data via .shift() and .rolling()
        — no look-ahead, safe for walk-forward evaluation.

        Features
        --------
        ln_return       : log(P_t / P_{t-1}) — daily log return
        std_dev         : 5-day rolling std of returns (short-term volatility)
        moving_avg_ratio: 5d MA / 10d MA — above 1 = short-term uptrend
        volume_score    : z-score of volume vs 10-day avg (unusual activity)
        return_3d       : 3-day log momentum
        return_5d       : 5-day log momentum
        volatility_10d  : 10-day rolling std of returns (medium-term risk)
        bollinger_width : std20 / MA20 — compression precedes breakouts
        ema_10          : 10-day exponential moving average
        ema_20          : 20-day exponential moving average
        sma_20          : 20-day simple moving average
        macd            : EMA10 - EMA20 (trend momentum)
        roc_10          : Rate of Change over 10 days
        rsi_14          : 14-day RSI (overbought/oversold, 0-100)
        """
        df = df.copy()

        # Detect price column (handles different naming conventions)
        price_col = None
        for c in ["close", "Close", "adj_close", "Adj Close", "open", "Open"]:
            if c in df.columns:
                price_col = c
                break
        if price_col is None:
            return pd.DataFrame()

        df["ln_return"] = np.log(df[price_col] / df[price_col].shift(1))

        w5, w10, w20 = 5, 10, 20

        df["std_dev"] = df["ln_return"].rolling(w5, min_periods=1).std()
        df["moving_avg_5"] = df[price_col].rolling(w5, min_periods=1).mean()
        df["moving_avg_10"] = df[price_col].rolling(w10, min_periods=1).mean()
        df["moving_avg_ratio"] = df["moving_avg_5"] / (df["moving_avg_10"] + 1e-9)

        if "volume" in df.columns:
            df["volume_score"] = (
                (df["volume"] - df["volume"].rolling(w10, min_periods=1).mean()) /
                (df["volume"].rolling(w10, min_periods=1).std() + 1e-9)
            )
        else:
            df["volume_score"] = 0

        df["return_3d"] = np.log(df[price_col] / df[price_col].shift(3))
        df["return_5d"] = np.log(df[price_col] / df[price_col].shift(5))
        df["volatility_10d"] = df["ln_return"].rolling(w10, min_periods=1).std()

        ma20 = df[price_col].rolling(w20, min_periods=1).mean()
        std20 = df[price_col].rolling(w20, min_periods=1).std()
        df["bollinger_width"] = std20 / (ma20 + 1e-9)

        df["ema_10"] = df[price_col].ewm(span=10, adjust=False).mean()
        df["ema_20"] = df[price_col].ewm(span=20, adjust=False).mean()
        df["sma_20"] = df[price_col].rolling(20, min_periods=1).mean()
        df["macd"] = df["ema_10"] - df["ema_20"]
        df["roc_10"] = (df[price_col] / df[price_col].shift(10)) - 1

        # RSI: compares average gains to average losses over 14 days
        delta = df[price_col].diff()
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = pd.Series(gain).rolling(14, min_periods=1).mean()
        avg_loss = pd.Series(loss).rolling(14, min_periods=1).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        df["rsi_14"] = 100 - (100 / (1 + rs))

        df = df.fillna(0)

        feature_cols = [
            "ln_return", "std_dev", "moving_avg_ratio", "volume_score",
            "return_3d", "return_5d", "volatility_10d", "bollinger_width",
            "ema_10", "ema_20", "sma_20", "macd", "roc_10", "rsi_14"
        ]
        return df[feature_cols]

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, meta=None):
        """Fit Lasso on engineered features from training window."""
        Xf = self.make_features(X_train)
        if Xf.empty:
            self.is_fitted = False
            return self
        y = y_train.reindex(Xf.index).ffill().fillna(0)
        self.model.fit(Xf, y)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame, meta=None) -> pd.Series:
        """Predict next-day log returns. Returns zeros if not fitted."""
        if not self.is_fitted:
            return pd.Series(np.zeros(len(X)), index=X.index, name="y_pred")
        Xf = self.make_features(X)
        if Xf.empty:
            return pd.Series(np.zeros(len(X)), index=X.index, name="y_pred")

        y_pred = pd.Series(self.model.predict(Xf), index=Xf.index, name="y_pred")

        # Only save when explicitly requested — not during walk-forward loop
        save_flag = meta is not None and meta.get("save_results", False)
        if save_flag and "target" in X.columns:
            y_true = X["target"].reindex(y_pred.index).fillna(0)
            self._save_results(X, y_true, y_pred)

        return y_pred

    def _save_results(self, X: pd.DataFrame, y_true: pd.Series, y_pred: pd.Series):
        """Save predictions CSV and metrics JSON (MAE, RMSE, Directional Accuracy)."""
        date_col = X["date"].reindex(y_pred.index) if "date" in X.columns else y_pred.index
        ticker_col = X["ticker"].reindex(y_pred.index) if "ticker" in X.columns else "N/A"

        results_df = pd.DataFrame({
            "date": date_col, "ticker": ticker_col,
            "y_true": y_true, "y_pred": y_pred
        })

        mae = mean_absolute_error(y_true, y_pred)
        rmse = sqrt(mean_squared_error(y_true, y_pred))
        da = (np.sign(y_true) == np.sign(y_pred)).mean()

        metrics = {"DirectionalAccuracy": float(da), "MAE": float(mae), "RMSE": float(rmse)}

        results_df.to_csv(os.path.join(self.out_dir, "predictions.csv"), index=False)
        with open(os.path.join(self.out_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=4)

        print("\nModel results:", metrics)
