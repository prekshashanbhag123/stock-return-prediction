# Stock Return Prediction Pipeline

> MSc Machine Learning (ECS8051) · Queen's University Belfast · 2025  
> Author: Preksha Shanbhag

A two-part machine learning pipeline that predicts next-day log returns for US sector ETFs, extending from a Lasso baseline (Part 1) to a regime-informed model using KMeans market regime detection (Part 2).

---

## The core problem: time-series ML requires different thinking

Standard ML splits data randomly. In time-series this causes **data leakage** — the model trains on future data and tests on past, inflating performance metrics that collapse in production.

This project uses **walk-forward (expanding window) validation** throughout:

```
Train: [────────────────]  Test: [■■■■■]
Train: [─────────────────────]  Test: [■■■■■]
Train: [──────────────────────────]  Test: [■■■■■]
```

Every prediction uses only data genuinely available at that point in time.

---

## Dataset

6 US sector ETFs from Yahoo Finance, daily OHLCV data (2010–2024):

| Ticker | Sector |
|--------|--------|
| XLK | Information Technology |
| XLF | Financials |
| XLE | Energy |
| XLI | Industrials |
| XLP | Consumer Staples |
| XLV | Health Care |

**Target variable:** `y_t = log(P_{t+1} / P_t)` — next-day log return

---

## Part 1 — Baseline Lasso Model (`src/student.py`)

### Why Lasso?

L1 regularisation drives irrelevant feature weights to exactly zero — implicit feature selection across 14 technical indicators. This prevents overfitting without manual feature pruning.

### 14 engineered features

| Feature | Description | Why it matters |
|---------|-------------|----------------|
| `ln_return` | Daily log return | Core return signal; stationary |
| `std_dev` | 5-day rolling std of returns | Short-term volatility |
| `moving_avg_ratio` | 5d MA / 10d MA | > 1 = short-term uptrend |
| `volume_score` | Volume z-score vs 10d avg | Unusual trading activity |
| `return_3d` | 3-day log momentum | Short momentum signal |
| `return_5d` | 5-day log momentum | Medium momentum signal |
| `volatility_10d` | 10-day rolling std | Medium-term risk regime |
| `bollinger_width` | std20 / MA20 | Price compression signal |
| `ema_10` | 10-day EMA | Responsive trend measure |
| `ema_20` | 20-day EMA | Slower trend measure |
| `sma_20` | 20-day SMA | Trend baseline |
| `macd` | EMA10 - EMA20 | Trend momentum crossover |
| `roc_10` | Rate of change, 10 days | 10-day price momentum |
| `rsi_14` | 14-day RSI | Overbought/oversold signal |

### Evaluation metrics

- **MAE** — Mean Absolute Error (prediction magnitude)
- **RMSE** — Root Mean Squared Error (penalises large errors)
- **Directional Accuracy (DA)** — most business-relevant: did we correctly predict up vs down?

> A model with decent RMSE but low DA is useless for trading decisions. DA is reported alongside RMSE throughout.

---

## Part 2 — Regime-Informed Model (`src/student_ext.py`)

### The key idea

Market behaviour is not stationary. The same RSI reading means something different in a trending bull market vs a volatile crisis regime. By detecting which regime the market is currently in and providing this as an additional feature, the model can condition its predictions on the broader market state.

### Regime detection pipeline

```
All 6 ETFs × 14 features per ETF = 84-dimensional feature space per day
           │
           ▼
    StandardScaler (normalise across different feature scales)
           │
           ▼
    KMeans (k=3, n_init=20)
           │
           ▼
    3 latent regimes: Bull / Bear / Sideways-Volatile
           │
           ▼
    Merge regime label into per-ticker training data
           │
           ▼
    StudentExt: Lasso on (14 features + regime label)
```

### Why KMeans with k=3?

- 3 clusters maps intuitively to Bull / Bear / Sideways-Volatile market states
- KMeans is computationally efficient for 15 years of daily data
- n_init=20 reduces sensitivity to random centroid initialisation
- Multivariate features across ALL 6 ETFs captures cross-asset dynamics that single-ticker features miss

### Architecture: inheritance

`StudentExt` inherits from `Student` — all feature engineering from Part 1 is reused, with regime appended:

```python
class StudentExt(Student):
    def fit(self, X_train, y_train, meta=None):
        Xf = super().make_features(X_train)  # Part 1 features
        if "regime" in X_train.columns:
            Xf["regime"] = X_train["regime"]  # + regime label
        self.model.fit(Xf, y)
```

---

## Results

Walk-forward evaluation across all 6 tickers, 250-day minimum training window, 5-day prediction step:

| Model | Mean DA | Mean MAE | Mean RMSE |
|-------|---------|----------|-----------|
| Baseline (Part 1) | — | — | — |
| Regime-informed (Part 2) | — | — | — |

*(Fill in from your actual run — results are in `outputs_ext/part2_regime_results.csv`)*

---

## Project structure

```
stock-return-prediction/
├── src/
│   ├── student.py          # Part 1: Lasso baseline with feature engineering
│   └── student_ext.py      # Part 2: Regime detection + regime-informed model
├── notebooks/
│   ├── CW1_Part1.ipynb     # Part 1 full analysis and visualisations
│   └── CW2_Part2.ipynb     # Part 2 regime detection and comparison
├── outputs/                # Part 1 results (predictions.csv, metrics.json)
├── outputs_ext/            # Part 2 results (part2_regime_results.csv)
├── requirements.txt
└── README.md
```

---

## Setup and run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR-USERNAME/stock-return-prediction
cd stock-return-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your data
# Place prices2.csv (Part 1) and data.csv (Part 2) in the project root
# Data: daily OHLCV for XLK, XLF, XLE, XLI, XLP, XLV from Yahoo Finance

# 4. Run Part 1 baseline
cd src
python -c "from student import Student; print('Student model ready')"

# 5. Run Part 2 full pipeline
python student_ext.py

# 6. Or explore the notebooks
cd ../notebooks
jupyter notebook
```

---

## Key design decisions and lessons learned

**Walk-forward validation is non-negotiable for time-series.** Early in the project I tested with random splits — performance looked excellent. When I switched to walk-forward evaluation, metrics dropped significantly but honestly reflected what a deployed model would actually achieve. The lesson: stress-test your evaluation methodology before trusting your results.

**L1 vs L2 regularisation choice.** Lasso (L1) was preferred over Ridge (L2) because many of the 14 features are correlated (e.g. EMA10, EMA20, SMA20 all track similar price trends). L1 drives redundant features to zero, producing a sparser, more interpretable model. Ridge would shrink all of them towards zero without eliminating any.

**Regime label as a categorical feature.** The KMeans regime label (0, 1, 2) is passed directly as a numeric feature to Lasso. This is a simplification — the labels have no inherent ordinal meaning. A more rigorous approach would one-hot encode the regime. The current implementation treats regime as approximately ordinal, which may not always hold.

**Multivariate regime detection.** Using all 6 ETFs for regime detection (rather than just the target ETF) captures cross-asset dynamics. For example, a combination of high XLE volatility + XLK underperformance might define a risk-off regime more precisely than any single-ticker signal.

---

*MSc Machine Learning coursework, Queen's University Belfast, 2025*
