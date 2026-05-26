"""
ECS8051 Coursework Part 2 — Regime-Informed Stock Return Prediction
====================================================================
Author: Preksha Shanbhag (Student ID: 40480172)
Module: ECS8051 Machine Learning — Queen's University Belfast

Extension over Part 1
---------------------
This module detects latent market regimes using KMeans clustering
on multivariate features across ALL 6 sector ETFs simultaneously.
The detected regime label is then appended as an additional feature
to the Part 1 Lasso model.

Key idea
--------
Market behaviour is not stationary. The same technical signals mean
different things in a trending market vs a volatile/crisis regime.
By detecting which regime the market is currently in and giving
this as a feature, the model can condition predictions on the
broader market state — not just the individual ETF's own signals.

Regime detection pipeline
--------------------------
    1. Build multivariate feature matrix (14 features × 6 ETFs = 84 features per day)
    2. Standardise features (StandardScaler)
    3. Cluster with KMeans (k=3): Bull / Bear / Sideways regimes
    4. Assign regime labels back to each date
    5. Merge regime into per-ticker training data
    6. StudentExt inherits all Part 1 features and adds "regime" column

Comparison
----------
    Baseline (Student)   : 14 technical features, no regime
    Extended (StudentExt): 14 technical features + KMeans regime label
"""

import numpy as np
import pandas as pd
import os
from math import sqrt

from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error

from student import Student


# ======================================================================
# EXTENDED MODEL
# ======================================================================

class StudentExt(Student):
    """
    Part 2 extended model: inherits all of Student (Part 1) and adds
    a market regime label as an additional input feature.

    The regime column must be pre-computed and merged into the DataFrame
    before calling fit() or predict(). See detect_regimes_kmeans().
    """

    def __init__(self, config=None, random_state=42, out_dir="outputs_ext"):
        super().__init__(config=config, random_state=random_state, out_dir=out_dir)
        # Slightly higher max_iter for the richer feature set
        self.model = Lasso(
            alpha=self.config.get("alpha", 0.001),
            max_iter=15000,
            random_state=random_state
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, meta=None):
        """
        Fit on Part 1 features + regime label (if present in X_train).
        If 'regime' column is missing, falls back to Part 1 behaviour.
        """
        Xf = super().make_features(X_train)
        if Xf.empty:
            self.is_fitted = False
            return self

        # Append regime feature if available
        if "regime" in X_train.columns:
            regime_series = (
                X_train["regime"]
                .reindex(Xf.index)
                .ffill()
                .fillna(0)
            )
            Xf = Xf.copy()
            Xf["regime"] = regime_series

        y = y_train.reindex(Xf.index).ffill().fillna(0)
        self.model.fit(Xf, y)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame, meta=None) -> pd.Series:
        """Predict using Part 1 features + regime label (if present)."""
        if not self.is_fitted:
            return pd.Series(np.zeros(len(X)), index=X.index, name="y_pred")

        Xf = super().make_features(X)
        if Xf.empty:
            return pd.Series(np.zeros(len(X)), index=X.index, name="y_pred")

        if "regime" in X.columns:
            regime_series = (
                X["regime"]
                .reindex(Xf.index)
                .ffill()
                .fillna(0)
            )
            Xf = Xf.copy()
            Xf["regime"] = regime_series

        preds = self.model.predict(Xf)
        return pd.Series(preds, index=Xf.index, name="y_pred")


# ======================================================================
# DATA PREPARATION HELPERS
# ======================================================================

def add_target_column(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """
    Add 1-day ahead log return as the prediction target.

    target_t = log(P_{t+1} / P_t)

    Computed per ticker to avoid cross-ticker contamination.
    Rows where the target is NaN (last row per ticker) are dropped.
    """
    df = df.sort_values(["ticker", "date"]).copy()
    df["target"] = df.groupby("ticker")[price_col].transform(
        lambda x: np.log(x.shift(-1) / x)
    )
    df = df.dropna(subset=["target"])
    return df


def build_multivariate_features(data: pd.DataFrame,
                                tickers: list,
                                fe_model: Student) -> pd.DataFrame:
    """
    Build a wide feature matrix where each column is {ticker}_{feature}.

    For k tickers and 14 features each, this produces a 14k-column
    DataFrame indexed by date — one row per trading day.

    This captures cross-asset dynamics: for example, when XLK (Tech)
    is trending up and XLE (Energy) is in high volatility, the combined
    feature set can reveal market regimes that single-asset features miss.

    Parameters
    ----------
    data     : Full dataset with all tickers
    tickers  : List of ticker symbols to include
    fe_model : Student instance (provides make_features method)

    Returns
    -------
    pd.DataFrame  shape: (n_dates, n_tickers * 14)
    """
    aligned = None
    for t in tickers:
        df_t = data[data["ticker"] == t].copy().sort_values("date")
        feats_t = fe_model.make_features(df_t)
        feats_t.index = df_t["date"]          # index by date for alignment
        feats_t = feats_t.add_prefix(f"{t}_") # e.g. XLK_rsi_14, XLF_macd
        aligned = feats_t if aligned is None else aligned.join(feats_t, how="outer")

    # Forward/backward fill gaps from rolling window startup period
    aligned = aligned.sort_index().ffill().bfill().dropna()
    return aligned


# ======================================================================
# REGIME DETECTION
# ======================================================================

def detect_regimes_kmeans(df_multi: pd.DataFrame,
                          n_clusters: int = 3,
                          random_state: int = 42) -> pd.Series:
    """
    Detect market regimes via KMeans clustering on the multivariate
    feature matrix.

    Why KMeans?
    -----------
    - Computationally efficient for daily data over 15 years
    - Produces hard cluster assignments (one regime per day)
    - k=3 chosen to represent: Bull / Bear / Sideways/Volatile regimes
    - n_init=20 reduces sensitivity to random centroid initialisation

    Steps
    -----
    1. StandardScaler: normalise all features to zero mean, unit std
       (required because features have very different scales:
        RSI is 0-100, log returns are ~0.001-0.02)
    2. KMeans fit: finds 3 cluster centroids in the 84-dimensional space
    3. Assign each date to its nearest centroid

    Parameters
    ----------
    df_multi   : Multivariate feature matrix (dates × features)
    n_clusters : Number of regimes to detect (default 3)

    Returns
    -------
    pd.Series  regime labels (0, 1, 2) indexed by date
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_multi)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=20  # run 20 initialisations, keep best (avoids local optima)
    )
    regimes = kmeans.fit_predict(X_scaled)
    return pd.Series(regimes, index=df_multi.index, name="regime")


# ======================================================================
# WALK-FORWARD EVALUATION
# ======================================================================

def walk_forward_eval(model_class,
                      df_t: pd.DataFrame,
                      train_min: int = 250,
                      step: int = 5) -> tuple:
    """
    Leakage-safe expanding-window evaluation for time-series data.

    Why not random k-fold?
    ----------------------
    Random splitting allows future data to appear in the training set.
    For financial prediction this inflates metrics dramatically —
    the model effectively "sees the future" during training.

    Walk-forward protocol
    ---------------------
    For each evaluation step i from train_min to end-of-series:
        - Train on df_t[:i]     (all data strictly before i)
        - Predict on df_t[i:i+step]  (next `step` days)
        - Advance i by `step`

    This exactly simulates real deployment: every prediction uses
    only data that was genuinely available at that point in time.

    Parameters
    ----------
    model_class : Student or StudentExt (class, not instance)
    df_t        : Single-ticker DataFrame with features + target
    train_min   : Minimum training observations before first prediction
                  (250 = approximately 1 trading year)
    step        : Prediction step size (5 = predict 1 week ahead each roll)

    Returns
    -------
    tuple: (y_true_all, y_pred_all) as numpy arrays
    """
    df_t = df_t.sort_values("date").reset_index(drop=True).copy()
    n = len(df_t)

    if n <= train_min + step:
        return np.array([]), np.array([])

    y_true_all, y_pred_all = [], []

    for i in range(train_min, n - step, step):
        train = df_t.iloc[:i].copy()    # expanding training window
        test  = df_t.iloc[i:i + step].copy()

        y_train = train["target"]
        y_test  = test["target"]

        # Fresh model instance for each fold (no state leakage between folds)
        model = model_class()
        model.fit(train, y_train, meta={"save_results": False})
        preds = model.predict(test, meta={"save_results": False})

        preds = pd.Series(preds, index=test.index)

        y_true_all.extend(y_test.values)
        y_pred_all.extend(preds.values)

    return np.array(y_true_all), np.array(y_pred_all)


# ======================================================================
# MAIN PIPELINE
# ======================================================================

def main(data_path: str = "data.csv", out_dir: str = "outputs_ext", random_state: int = 42):
    """
    Full Part 2 pipeline:
        1. Load and validate data
        2. Build multivariate feature matrix across all ETFs
        3. Detect KMeans regimes
        4. Merge regimes into per-ticker data
        5. Walk-forward evaluate baseline (Student) vs regime model (StudentExt)
        6. Save comparison results CSV
    """
    np.random.seed(random_state)
    print("\n=== Part 2: Regime Detection and Regime-Informed Prediction ===\n")

    if not os.path.exists(data_path):
        print(f"ERROR: '{data_path}' not found. Place data.csv in the project root.")
        return

    df = pd.read_csv(data_path)
    df.columns = [c.strip().lower() for c in df.columns]

    required_cols = {"date", "ticker", "close"}
    if not required_cols.issubset(df.columns):
        print(f"ERROR: Data must contain {required_cols}")
        return

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    universe = ["XLE", "XLF", "XLI", "XLK", "XLP", "XLV"]
    tickers = [t for t in universe if t in df["ticker"].unique()]
    if not tickers:
        tickers = sorted(df["ticker"].unique().tolist())

    print("Tickers:", tickers)

    # Step 1: Multivariate features across all ETFs
    fe_model = Student()
    df_multi = build_multivariate_features(df, tickers, fe_model)
    print(f"Multivariate feature matrix: {df_multi.shape}")

    # Step 2: Detect regimes via KMeans
    regimes = detect_regimes_kmeans(df_multi, n_clusters=3, random_state=random_state)
    print("\nRegime distribution:")
    print(regimes.value_counts().sort_index())

    # Step 3: Merge regime labels into main dataframe
    df = df.merge(regimes, left_on="date", right_index=True, how="left")
    df = add_target_column(df, price_col="close")

    os.makedirs(out_dir, exist_ok=True)
    results = []

    # Step 4: Walk-forward evaluation per ticker
    for t in tickers:
        df_t = df[df["ticker"] == t].copy().sort_values("date")

        if len(df_t) < 300:
            print(f"\n{t}: skipped (insufficient data).")
            continue

        # Baseline: Part 1 model (no regime)
        y_true_b, y_pred_b = walk_forward_eval(Student, df_t)
        if len(y_true_b) == 0:
            continue

        mae_b  = mean_absolute_error(y_true_b, y_pred_b)
        rmse_b = sqrt(mean_squared_error(y_true_b, y_pred_b))
        da_b   = (np.sign(y_true_b) == np.sign(y_pred_b)).mean()

        # Extended: Part 2 model (with regime)
        y_true_r, y_pred_r = walk_forward_eval(StudentExt, df_t)
        if len(y_true_r) == 0:
            continue

        mae_r  = mean_absolute_error(y_true_r, y_pred_r)
        rmse_r = sqrt(mean_squared_error(y_true_r, y_pred_r))
        da_r   = (np.sign(y_true_r) == np.sign(y_pred_r)).mean()

        print(f"\n{t}")
        print(f"  Baseline        DA={da_b:.4f}  MAE={mae_b:.5f}  RMSE={rmse_b:.5f}")
        print(f"  Regime-informed DA={da_r:.4f}  MAE={mae_r:.5f}  RMSE={rmse_r:.5f}")

        results.append({
            "ticker": t,
            "baseline_DA": da_b, "baseline_MAE": mae_b, "baseline_RMSE": rmse_b,
            "regime_DA": da_r,   "regime_MAE": mae_r,   "regime_RMSE": rmse_r,
        })

    if results:
        res_df = pd.DataFrame(results)
        res_df.loc["MEAN"] = {
            "ticker": "MEAN",
            "baseline_DA":   res_df["baseline_DA"].mean(),
            "baseline_MAE":  res_df["baseline_MAE"].mean(),
            "baseline_RMSE": res_df["baseline_RMSE"].mean(),
            "regime_DA":     res_df["regime_DA"].mean(),
            "regime_MAE":    res_df["regime_MAE"].mean(),
            "regime_RMSE":   res_df["regime_RMSE"].mean(),
        }
        res_df.to_csv(os.path.join(out_dir, "part2_regime_results.csv"), index=False)
        print("\n=== Summary ===")
        print(res_df.to_string())

    print("\n=== Part 2 pipeline complete ===")


if __name__ == "__main__":
    main()
