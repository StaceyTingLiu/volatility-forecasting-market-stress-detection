# Volatility Forecasting and Early-Warning Market Stress Detection

This repository provides reproducibility code for the manuscript:

**Volatility Forecasting and Early-Warning Market Stress Detection: A Leakage-Safe Evaluation with Tree Ensembles and Transformers**

## Overview

The code reproduces the data-processing workflow, H-day forward realized volatility target construction, walk-forward forecasting evaluation, fold-pure Market Stress Index stress-detection analysis, global-threshold ablation, overlay diagnostics, and Figures 1–5.

## Models

- PERSIST
- EWMA
- HAR
- ARIMA
- Random Forest
- XGBoost
- LightGBM
- LSTM
- Transformer

## Data

The raw market data are downloaded from Yahoo Finance using `yfinance`.

Asset universe:

```text
AAPL, TSLA, JPM, GS, XOM, CVX, AMZN, WMT, CAT, UPS
```

Sample period: January 1, 2014 to December 31, 2024.

## How to Run

Install requirements:

```bash
pip install -r requirements.txt
```

Run the code:

```bash
python run_volatility_msi_paper_clean.py
```

In Google Colab:

```python
%run run_volatility_msi_paper_clean.py
```

## Outputs

After running, the code generates:

```text
paper_replication_outputs/
  data/
  tables/
  figures/
```

Main generated tables:

```text
Table_7_forecast_metrics.csv
Table_8_overlay_performance.csv
Table_9_10_fold_pure_stress_detection.csv
Table_ablation_fold_pure_vs_global_threshold.csv
fold_definitions_and_thresholds.csv
```

Main generated figures:

```text
Figure_1_RMSE.png
Figure_2_Spearman_IC.png
Figure_3a_ROC_curves.png
Figure_3b_PR_curves.png
Figure_4a_MSI_timeseries.png
Figure_4b_Overlay_drawdowns.png
Figure_5a_Overlay_equity_curves.png
Figure_5b_Overlay_drawdowns.png
```

## Notes

Minor numerical differences may occur due to package versions, Yahoo Finance data updates, and randomness in neural-network training.
