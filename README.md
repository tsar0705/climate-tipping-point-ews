<div align="center">

# 🌍 Climate Tipping Point Prediction Framework

### Early Warning Signal Detection & Hybrid Forecasting for Climate Regime Shifts

*Classical econometrics meets deep learning to detect critical slowing down before climate tipping points hit.*

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-research--prototype-orange)](#)
[![Jupyter](https://img.shields.io/badge/Made%20with-Jupyter-F37626?logo=jupyter&logoColor=white)](#)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-required-9cf)](https://git-lfs.com/)

[Overview](#-overview) •
[Key Features](#-key-features) •
[Pipeline](#-pipeline) •
[Getting Started](#-getting-started) •
[Methodology](#-methodology) •
[Results](#-results) •
[Limitations](#-limitations--caveats) •
[Contributing](#-contributing)

</div>

---

## 📖 Overview

This repository implements a **fully reproducible, research-grade pipeline** for detecting **early warning signals (EWS)** of climate tipping points and forecasting future climate trajectories from ERA5-style monthly temperature and precipitation data.

Rather than jumping straight into modeling, the framework treats **statistical validation as a mandatory gate** — stationarity, autocorrelation, and heteroskedasticity are all tested and confirmed *before* any forecasting model is fit.

Three families of methods are blended so their strengths can be compared directly on the same data and the same train/test split:

| Family | Models |
|---|---|
| 📐 **Classical time series & econometrics** | ARIMA, SARIMA, SARIMAX (with EWS indicators as exogenous regressors), VAR, VECM, GARCH / EGARCH / TGARCH, Holt-Winters |
| 🧠 **Deep learning** | Univariate & multivariate LSTM, GRU, CNN-LSTM trained on sliding windows |
| 🤝 **Hybrid ensembles** | Inverse-RMSE weighted averaging, Ridge meta-learner across model families |

A custom **Climate Instability Index (CII)** — a composite of rolling variance and lag-1 autocorrelation (the classic *"critical slowing down"* signature) — is engineered as an EWS feature and fed into SARIMAX and the multivariate deep learning models to test whether early warning signals actually improve forecast accuracy.

The notebook finishes by producing **12- and 24-month-ahead forecasts** from the best-performing models, an ensemble forecast, and a normalized **instability risk score** that flags future months where climate risk appears elevated. All results — decomposition plots, ACF/PACF diagnostics, EWS trajectories, per-model forecast plots, and a final leaderboard — are saved automatically to `figures/`.

---

## ✨ Key Features

- 🔒 **Mandatory statistical gate** — ADF, KPSS, Ljung–Box, ARCH-LM, and structural break tests must pass before modeling proceeds
- 📉 **Early warning signals** — rolling variance, lag-1 autocorrelation, Kendall-τ trend tests, and a composite Climate Instability Index
- 📊 **9+ classical & econometric models** with automatic order selection (grid search over ARIMA/SARIMA orders, Johansen cointegration rank testing)
- 🧠 **3 deep learning architectures** (LSTM, GRU, CNN-LSTM) in univariate and EWS-augmented multivariate configurations
- 🎛️ **Hyperparameter optimization** via Optuna for the neural network models
- 🤝 **Hybrid ensembling** combining classical and deep learning forecasts
- 🔮 **Forward-looking risk assessment** — 24-month forecasts with a quantified instability risk score
- 📈 **40+ auto-generated figures** covering EDA, diagnostics, EWS, per-model forecasts, and benchmarking

---

## 🔄 Pipeline

```
   NetCDF (ERA5-style)
    temperature + precipitation
            │
            ▼
   ① Data Validation  ──►  ② EDA  ──►  ③ Statistical Gate  ──►  ④ EWS / CII
    (units, alignment,       (STL,       (ADF, KPSS,             (rolling var,
     missing-value check)     ACF/PACF)   Ljung-Box, ARCH-LM)     lag-1 autocorr,
                                                                    Kendall-τ)
            │
            ▼
   ⑤ Classical Models          ⑥ Deep Learning
    ARIMA·SARIMA·SARIMAX        LSTM·GRU·CNN-LSTM
    VAR·VECM·GARCH family        (uni + multivariate)
            │                          │
            └────────────┬─────────────┘
                          ▼
              ⑦ Hyperparameter Tuning (Optuna)
                          ▼
              ⑧ Model Comparison (RMSE / MAE / R² leaderboard)
                          ▼
              ⑨ Hybrid Ensemble (inverse-RMSE + Ridge meta-learner)
                          ▼
              ⑩ 24-Month Forecast + Instability Risk Score
```

---

## 📁 Repository Structure

```
.
├── climate_tipping_point_prediction.ipynb   # Full pipeline: data → diagnostics → EWS → models → forecasts
├── climate_tipping_point_ews.pdf            # Methodology & results report
├── data/                                    # ERA5-style monthly NetCDF data (temperature & precipitation)
├── figures/                                 # All generated plots (created on first run)
├── models/                                  # Saved model artifacts (created on first run)
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- [Git LFS](https://git-lfs.com/) — the `.nc` data files are tracked with LFS due to their size

### Clone the repository

```bash
git lfs install
git clone https://github.com/tsar0705/climate-tipping-point-ews.git
cd climate-tipping-point-ews
git lfs pull
```

### Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> **Note on TensorFlow:** if you're on Apple Silicon or a GPU-enabled machine, consider `tensorflow-macos` / `tensorflow-metal` or a CUDA-matched `tensorflow` build instead of the default PyPI wheel in `requirements.txt`.

### Run the notebook

```bash
jupyter notebook climate_tipping_point_prediction.ipynb
```

Run all cells sequentially — the notebook is organized into **12 numbered sections** (imports → data validation → EDA → statistical diagnostics → EWS → classical models → deep learning → hyperparameter optimization → model comparison → hybrid ensemble → future forecasting → conclusions), and each depends on objects created in earlier sections.

To use your own climate data, replace the two `.nc` file paths in **Section 2** with your own NetCDF files (or point `FILE_AVGUA` / `FILE_AVGAD` at real ERA5 downloads pulled via `cdsapi`). Every downstream section is data-agnostic as long as the loaded DataFrame has `temperature` and `precipitation` columns on a monthly `DatetimeIndex`.

---

## 🔬 Methodology

| Step | Stage | What happens |
|---|---|---|
| 1 | **Data validation** | Load NetCDF streams, convert units (Kelvin → °C, m/day → mm/month), align time axes, assert zero missing values |
| 2 | **EDA** | Raw series, rolling mean/variance, STL decomposition, distribution & Q-Q plots, lagged correlation heatmap |
| 3 | **Statistical diagnostics (gate)** | ADF / KPSS stationarity tests, ACF/PACF, Ljung-Box autocorrelation test, ARCH-LM heteroskedasticity test, structural break test |
| 4 | **Early warning signals** | Rolling variance & lag-1 autocorrelation (critical-slowing-down indicators), Kendall-τ trend significance, composite Climate Instability Index (CII) |
| 5 | **Classical & econometric modeling** | ARIMA / SARIMA / SARIMAX / VAR / VECM / GARCH family / Holt-Winters, each evaluated on a held-out test period (train through 2020-12, test from 2021-01 onward) |
| 6 | **Deep learning** | Sliding-window LSTM / GRU / CNN-LSTM, univariate and multivariate (with CII as an additional input feature) |
| 7 | **Hyperparameter optimization** | Grid search for SARIMA orders, Optuna Bayesian search for LSTM hyperparameters |
| 8 | **Model comparison** | RMSE / MAE / R² / accuracy leaderboard across every fitted model |
| 9 | **Hybrid ensembling** | Inverse-RMSE weighting and a Ridge meta-learner over available model predictions |
| 10 | **Future forecasting** | 24-month-ahead forecasts from the top models plus the ensemble, translated into a normalized instability risk score to flag high-risk future months |

---

## 📊 Results

The notebook prints a full model leaderboard (RMSE, MAE, R², accuracy %) and saves a benchmark bar chart to `figures/30_final_benchmark.png`.

See [`climate_tipping_point_ews.pdf`](climate_tipping_point_ews.pdf) for the full write-up of findings, including:

- The observed advantage of **EWS-augmented SARIMAX** over plain SARIMA
- The performance of the **hybrid ensemble** relative to any single model family

---

## ⚠️ Limitations & Caveats

- Forecast accuracy depends heavily on the length and quality of the underlying climate record; short series will produce unstable EWS trend estimates.
- The Climate Instability Index is a **heuristic composite**, not a validated physical tipping-point indicator — treat CII spikes as a prompt for further investigation, not a standalone alarm.
- Deep learning models here are trained without external climate covariates (e.g., CO₂ concentration, ENSO indices); adding these is a natural extension.
- This framework is intended for **research and educational use**, not operational climate risk decision-making.

---

## 🗺️ Roadmap

- [ ] Real ERA5 / CMIP6 data ingestion via `cdsapi`
- [ ] Additional EWS indicators (skewness, flickering, spatial correlation)
- [ ] External covariates (CO₂ concentration, ENSO indices)
- [ ] Spatial/gridded tipping-point detection beyond single time series

---

## 🤝 Contributing

Issues and pull requests are welcome — in particular, extensions to real ERA5/CMIP6 data ingestion, additional EWS indicators, and additional covariates are good starting points.

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/your-idea`)
3. Commit your changes
4. Open a pull request

---

## 🙏 Acknowledgments

Built on [`statsmodels`](https://www.statsmodels.org/), [`arch`](https://arch.readthedocs.io/), [`pmdarima`](https://alkaline-ml.com/pmdarima/), [`scikit-learn`](https://scikit-learn.org/), [`tensorflow`](https://www.tensorflow.org/)/`keras`, [`optuna`](https://optuna.org/), and [`xarray`](https://xarray.dev/). Data structured in the style of ECMWF's [ERA5 monthly averaged reanalysis](https://cds.climate.copernicus.eu/).

</div>
