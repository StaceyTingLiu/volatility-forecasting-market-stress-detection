from __future__ import annotations

import sys, subprocess, importlib.util

def _install_if_missing(pkg_name, import_name=None):
    import_name = import_name or pkg_name
    if importlib.util.find_spec(import_name) is None:
        print(f"Installing {pkg_name} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg_name])

_install_if_missing("yfinance")
_install_if_missing("scikit-learn", "sklearn")
_install_if_missing("statsmodels")
_install_if_missing("xgboost")
_install_if_missing("lightgbm")



import math
import os
import random
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    auc,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None


# =============================================================================
# 0. Configuration
# =============================================================================

@dataclass
class Config:
    tickers: List[str] = field(default_factory=lambda: [
        "AAPL", "TSLA", "JPM", "GS", "XOM", "CVX", "AMZN", "WMT", "CAT", "UPS"
    ])
    start: str = "2014-01-01"
    end: str = "2024-12-31"
    h: int = 5
    annual: int = 252

    val_days: int = 63
    test_days: int = 252
    step_days: int = 252
    max_folds: int = 4

    rsi_w: int = 14
    sma_fast: int = 10
    sma_slow: int = 30
    vol_w: int = 30
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    lags: Tuple[int, ...] = (1, 2, 5, 10, 20)

    stress_q: float = 0.95

    rf_n: int = 400
    rf_max_depth: Optional[int] = None
    rf_min_leaf: int = 2

    arima_order: Tuple[int, int, int] = (1, 0, 1)

    seq_len: int = 60
    deep_epochs: int = 12
    deep_batch: int = 64
    deep_lr: float = 5e-4
    deep_wd: float = 1e-4
    deep_patience: int = 3
    deep_hidden: int = 64
    deep_dropout: float = 0.20

    target_vol: float = 0.12
    max_lev: float = 1.5
    risk_off_weight: float = 0.0
    cost_bps: float = 5.0
    rebalance: str = "M"

    seed: int = 42
    output_dir: str = "paper_replication_outputs"
    run_deep_models: bool = True
    show_plots: bool = True
    save_figures: bool = False


CFG = Config()

MODEL_COLORS = {
    "HAR": "#1B9E77",
    "PERSIST": "#D95F02",
    "RF": "#7570B3",
    "XGB": "#E7298A",
    "LGB": "#66A61E",
    "EWMA": "#E6AB02",
    "TRANSFORMER": "#1F78B4",
    "LSTM": "#A6761D",
    "ARIMA": "#666666",
    "Realized_MSI": "#000000",
    "Threshold": "#B2182B",
}

MODEL_ORDER = ["HAR", "PERSIST", "RF", "XGB", "LGB", "TRANSFORMER", "LSTM", "EWMA", "ARIMA"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def ensure_dirs(base: Path) -> Dict[str, Path]:
    dirs = {
        "base": base,
        "data": base / "data",
        "tables": base / "tables",
        "figures": base / "figures",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


# =============================================================================
# 1. Helper functions
# =============================================================================

def rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / (loss + 1e-12)
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series, fast: int, slow: int, signal: int) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    m = ema_fast - ema_slow
    s = m.ewm(span=signal, adjust=False).mean()
    h = m - s
    return m, s, h


def future_realized_vol(log_ret: pd.Series, h: int, annual: int) -> pd.Series:
    # RV_t uses r_{t+1}, ..., r_{t+H}; this is target construction only.
    fwd = log_ret.shift(-1)
    mean_sq = (fwd ** 2).rolling(h).mean()
    rv = np.sqrt(annual * mean_sq)
    return rv.shift(-(h - 1))


def past_realized_vol(log_ret: pd.Series, window: int, annual: int) -> pd.Series:
    mean_sq = (log_ret ** 2).rolling(window).mean()
    return np.sqrt(annual * mean_sq)


def build_folds(index: pd.DatetimeIndex, val_days: int, test_days: int, step_days: int, max_folds: int):
    dates = pd.DatetimeIndex(pd.Series(index).sort_values().unique())
    folds = []
    min_pos = val_days + test_days
    for te_end_pos in range(min_pos, len(dates), step_days):
        te_end = dates[te_end_pos]
        va_end = dates[te_end_pos - test_days]
        va_start = dates[max(0, te_end_pos - test_days - val_days)]
        tr_end = va_start
        folds.append((tr_end, va_start, va_end, te_end))
    if max_folds is not None and len(folds) > max_folds:
        folds = folds[-max_folds:]
    return folds


def spearman_ic(y_true: pd.Series, y_pred: pd.Series) -> float:
    pair = pd.concat([y_true.rename("y"), y_pred.rename("yhat")], axis=1).dropna()
    if len(pair) < 5:
        return np.nan
    c = np.corrcoef(pair["y"].rank().values, pair["yhat"].rank().values)[0, 1]
    return float(c) if np.isfinite(c) else np.nan


def safe_rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def compute_turnover(weights: pd.DataFrame) -> pd.Series:
    return weights.diff().abs().sum(axis=1).fillna(0.0)


def episode_metrics(y_true01: pd.Series, score: pd.Series, tau) -> Dict[str, float]:
    """Episode metrics with fold-pure tau; tau may be scalar or date-indexed Series."""
    y = y_true01.astype(int)
    s = score.reindex(y.index).astype(float)

    if isinstance(tau, pd.Series):
        tau_t = tau.reindex(y.index).astype(float).ffill()
    else:
        tau_t = pd.Series(float(tau), index=y.index)

    starts, ends = [], []
    in_episode = False
    prev_t = None
    for t, v in y.items():
        if v == 1 and not in_episode:
            in_episode = True
            starts.append(t)
        if v == 0 and in_episode:
            in_episode = False
            ends.append(prev_t)
        prev_t = t
    if in_episode and prev_t is not None:
        ends.append(prev_t)

    hits, leads = [], []
    for st, en in zip(starts, ends):
        seg_s = s.loc[st:en]
        seg_tau = tau_t.loc[st:en]
        hit_mask = seg_s > seg_tau
        hit_idx = seg_s.index[hit_mask.values]
        if len(hit_idx) > 0:
            hits.append(1)
            # Alarm during episode. If first alarm occurs at start, lead = 0.
            leads.append((hit_idx[0] - st).days)
        else:
            hits.append(0)

    return {
        "n_episodes": float(len(starts)),
        "episode_hit_rate": float(np.mean(hits)) if hits else np.nan,
        "avg_lead_time_days": float(np.mean(leads)) if leads else np.nan,
    }


def backtest_equal_weight_overlay(
    returns: pd.DataFrame,
    msi_model: pd.Series,
    tau,
    cfg: Config,
) -> pd.DataFrame:
    """Volatility-targeted overlay diagnostic using fold-pure threshold series."""
    rets = returns.dropna().copy()
    msi = msi_model.reindex(rets.index).ffill()

    if isinstance(tau, pd.Series):
        tau_t = tau.reindex(rets.index).astype(float).ffill()
    else:
        tau_t = pd.Series(float(tau), index=rets.index)

    n = rets.shape[1]
    if cfg.rebalance == "D":
        reb_dates = rets.index
    else:
        reb_dates = pd.Series(1, index=rets.index).resample(cfg.rebalance).last().dropna().index
        reb_dates = rets.index.intersection(reb_dates)

    weights = pd.DataFrame(0.0, index=rets.index, columns=rets.columns)
    weights.loc[reb_dates] = 1.0 / n
    weights = weights.ffill().fillna(0.0)

    denom = msi.replace(0, np.nan).clip(lower=1e-6)
    lev = (cfg.target_vol / denom).clip(0.0, cfg.max_lev).fillna(0.0)
    risk_on_mult = np.where(msi > tau_t, cfg.risk_off_weight, 1.0)
    lev = lev * risk_on_mult

    overlay_weights = weights.mul(lev, axis=0)
    gross = (overlay_weights.shift(1).fillna(0.0) * rets).sum(axis=1)
    turnover = compute_turnover(overlay_weights)
    cost = turnover * (cfg.cost_bps / 10000.0)
    net = gross - cost
    equity = (1 + net).cumprod()
    drawdown = equity / equity.cummax() - 1

    return pd.DataFrame(
        {
            "gross": gross,
            "net": net,
            "equity": equity,
            "drawdown": drawdown,
            "leverage": lev,
            "turnover": turnover,
            "tau": tau_t,
        },
        index=rets.index,
    )


# =============================================================================
# 2. Data download and feature engineering
# =============================================================================

def download_prices(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw = yf.download(cfg.tickers, start=cfg.start, end=cfg.end, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        close = raw[["Close"]].copy()
        close.columns = cfg.tickers

    close = close.sort_index()
    bdays = pd.date_range(close.index.min(), close.index.max(), freq="B")
    close = close.reindex(bdays).ffill()
    logret = np.log(close).diff()
    return close, logret


def make_df_one_asset(close: pd.DataFrame, ticker: str, cfg: Config) -> pd.DataFrame:
    c = close[ticker].copy()
    lr = np.log(c).diff()

    df = pd.DataFrame(index=c.index)
    df["close"] = c
    df["log_ret"] = lr
    df["sma10"] = c.rolling(cfg.sma_fast).mean()
    df["sma30"] = c.rolling(cfg.sma_slow).mean()
    df["vol30"] = past_realized_vol(df["log_ret"], cfg.vol_w, cfg.annual)
    df["rsi14"] = rsi(c, cfg.rsi_w)

    m, s, h = macd(c, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    df["macd"] = m
    df["macd_signal"] = s
    df["macd_hist"] = h

    df["y_future_rv"] = future_realized_vol(df["log_ret"], cfg.h, cfg.annual)

    for lag in cfg.lags:
        df[f"y_lag{lag}"] = df["y_future_rv"].shift(lag)

    # HAR predictors use only information available before t.
    df["har_d"] = df["y_future_rv"].shift(1)
    df["har_w"] = df["y_future_rv"].shift(1).rolling(5).mean()
    df["har_m"] = df["y_future_rv"].shift(1).rolling(22).mean()

    return df.dropna()


def get_feature_cols(cfg: Config) -> List[str]:
    return [
        "log_ret", "sma10", "sma30", "vol30", "rsi14", "macd", "macd_signal", "macd_hist",
        *[f"y_lag{lag}" for lag in cfg.lags],
        "har_d", "har_w", "har_m",
    ]


# =============================================================================
# 3. Model definitions
# =============================================================================

def pred_persist(df_te: pd.DataFrame) -> pd.Series:
    return df_te["y_lag1"]


def pred_ewma(df_te: pd.DataFrame, span: int = 30, annual: int = 252) -> pd.Series:
    ewma_var = (df_te["log_ret"] ** 2).ewm(span=span, adjust=False).mean()
    ewma_vol = np.sqrt(annual * ewma_var)
    return ewma_vol.shift(1)


def pred_har(df_tr: pd.DataFrame, df_te: pd.DataFrame) -> pd.Series:
    Xtr = sm.add_constant(df_tr[["har_d", "har_w", "har_m"]])
    ytr = df_tr["y_future_rv"]
    model = sm.OLS(ytr, Xtr).fit()
    Xte = sm.add_constant(df_te[["har_d", "har_w", "har_m"]], has_constant="add")
    return pd.Series(model.predict(Xte), index=df_te.index)


def pred_arima(df_tr: pd.DataFrame, te_index: pd.DatetimeIndex, cfg: Config) -> pd.Series:
    y = df_tr["y_future_rv"].clip(lower=1e-8)
    ylog = np.log(y)
    model = ARIMA(ylog, order=cfg.arima_order).fit()
    forecast = model.forecast(steps=len(te_index))
    out = np.exp(forecast)
    out.index = te_index
    return out


def pred_rf(df_tr: pd.DataFrame, df_te: pd.DataFrame, feature_cols: List[str], cfg: Config) -> pd.Series:
    Xtr = df_tr[feature_cols].values.astype(np.float32)
    ytr = df_tr["y_future_rv"].values.astype(np.float32)
    Xte = df_te[feature_cols].values.astype(np.float32)
    model = RandomForestRegressor(
        n_estimators=cfg.rf_n,
        max_depth=cfg.rf_max_depth,
        min_samples_leaf=cfg.rf_min_leaf,
        random_state=cfg.seed,
        n_jobs=-1,
    )
    model.fit(Xtr, ytr)
    return pd.Series(model.predict(Xte), index=df_te.index)


def pred_xgb(df_tr: pd.DataFrame, df_te: pd.DataFrame, feature_cols: List[str], cfg: Config) -> pd.Series:
    if XGBRegressor is None:
        raise RuntimeError("xgboost is not installed")
    Xtr = df_tr[feature_cols].values.astype(np.float32)
    ytr = df_tr["y_future_rv"].values.astype(np.float32)
    Xte = df_te[feature_cols].values.astype(np.float32)
    model = XGBRegressor(
        n_estimators=600,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=cfg.seed,
    )
    model.fit(Xtr, ytr)
    return pd.Series(model.predict(Xte), index=df_te.index)


def pred_lgb(df_tr: pd.DataFrame, df_te: pd.DataFrame, feature_cols: List[str], cfg: Config) -> pd.Series:
    if LGBMRegressor is None:
        raise RuntimeError("lightgbm is not installed")
    Xtr = df_tr[feature_cols].values.astype(np.float32)
    ytr = df_tr["y_future_rv"].values.astype(np.float32)
    Xte = df_te[feature_cols].values.astype(np.float32)
    model = LGBMRegressor(
        n_estimators=1000,
        num_leaves=31,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        min_data_in_leaf=20,
        reg_lambda=0.0,
        verbosity=-1,
        random_state=cfg.seed,
        n_jobs=-1,
    )
    model.fit(Xtr, ytr)
    return pd.Series(model.predict(Xte), index=df_te.index)


# =============================================================================
# 4. Optional torch models
# =============================================================================

if torch is not None:
    class LSTMRegressor(nn.Module):
        def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
            super().__init__()
            self.lstm = nn.LSTM(
                n_features,
                hidden,
                num_layers=layers,
                batch_first=True,
                dropout=dropout if layers > 1 else 0.0,
            )
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 512):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            pos = torch.arange(0, max_len).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x):
            return x + self.pe[:, : x.size(1)]

    class TransformerRegressor(nn.Module):
        def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, heads: int = 4, dropout: float = 0.2):
            super().__init__()
            self.proj = nn.Linear(n_features, hidden)
            self.pos = PositionalEncoding(hidden)
            enc = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=heads,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            h = self.pos(self.proj(x))
            h = self.encoder(h)
            return self.head(h[:, -1, :])
else:
    LSTMRegressor = None
    TransformerRegressor = None


def make_seq(df: pd.DataFrame, feature_cols: List[str], seq_len: int) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    X = df[feature_cols].values.astype(np.float32)
    y = df["y_future_rv"].values.astype(np.float32)
    idx = df.index
    Xs, ys, out_idx = [], [], []
    for i in range(len(df) - seq_len):
        Xs.append(X[i : i + seq_len])
        ys.append(y[i + seq_len])
        out_idx.append(idx[i + seq_len])
    return np.array(Xs), np.array(ys), pd.DatetimeIndex(out_idx)


def train_deep_model(model, Xtr, ytr, Xva, yva, cfg: Config):
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.deep_lr, weight_decay=cfg.deep_wd)
    loss_fn = nn.MSELoss()

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(Xtr), torch.tensor(ytr).unsqueeze(1)),
        batch_size=cfg.deep_batch,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(torch.tensor(Xva), torch.tensor(yva).unsqueeze(1)),
        batch_size=cfg.deep_batch,
        shuffle=False,
    )

    best_loss = float("inf")
    best_state = None
    wait = 0

    for _ in range(cfg.deep_epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(loss_fn(model(xb), yb).item())
        val_loss = float(np.mean(val_losses))

        if val_loss + 1e-10 < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone().detach().cpu() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg.deep_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def pred_deep(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    df_te: pd.DataFrame,
    feature_cols: List[str],
    cfg: Config,
    kind: str = "lstm",
) -> pd.Series:
    if torch is None:
        raise RuntimeError("torch is not installed")

    scaler = StandardScaler()
    scaler.fit(df_tr[feature_cols].values)

    def scale_df(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[feature_cols] = scaler.transform(df[feature_cols].values)
        return out

    dtr, dva, dte = scale_df(df_tr), scale_df(df_va), scale_df(df_te)
    Xtr, ytr, _ = make_seq(dtr, feature_cols, cfg.seq_len)
    Xva, yva, _ = make_seq(dva, feature_cols, cfg.seq_len)
    Xte, _, idx_te = make_seq(dte, feature_cols, cfg.seq_len)

    if len(Xtr) == 0 or len(Xva) == 0 or len(Xte) == 0:
        return pd.Series(index=pd.DatetimeIndex([]), dtype=float)

    n_features = len(feature_cols)
    if kind == "lstm":
        model = LSTMRegressor(n_features, hidden=cfg.deep_hidden, layers=2, dropout=cfg.deep_dropout)
    else:
        model = TransformerRegressor(n_features, hidden=cfg.deep_hidden, layers=2, heads=4, dropout=cfg.deep_dropout)

    model = train_deep_model(model, Xtr, ytr, Xva, yva, cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xte).to(device)).cpu().numpy().reshape(-1)
    return pd.Series(pred, index=idx_te)


# =============================================================================
# 5. Evaluation and plotting
# =============================================================================

def savefig(fig_dir: Path, name: str, show: bool = False, dpi: int = 300) -> None:
    """Display figures directly in Colab. Save only if CFG.save_figures is True."""
    plt.tight_layout()
    if getattr(CFG, "save_figures", False):
        out = fig_dir / name
        plt.savefig(out, dpi=dpi, bbox_inches="tight")
        print(f"Saved: {out}")
    if show:
        plt.show()
    else:
        plt.close()


def plot_metric_bars(metrics_table: pd.DataFrame, fig_dir: Path, show: bool) -> None:
    # Figure 1: RMSE
    mt = metrics_table.dropna(subset=["RMSE"]).sort_values("RMSE", ascending=True)
    plt.figure(figsize=(8.2, 4.8))
    colors = [MODEL_COLORS.get(m, "#333333") for m in mt["Model"]]
    plt.barh(mt["Model"], mt["RMSE"], color=colors)
    plt.gca().invert_yaxis()
    plt.xlabel("RMSE")
    plt.ylabel("Model")
    plt.title("Figure 1. Volatility Forecasting Accuracy (RMSE) — Out-of-Sample")
    plt.grid(axis="x", alpha=0.25)
    savefig(fig_dir, "Figure_1_RMSE.png", show)

    # Figure 2: Spearman IC
    mt = metrics_table.dropna(subset=["Spearman_IC(ts)"]).sort_values("Spearman_IC(ts)", ascending=True)
    plt.figure(figsize=(8.2, 4.8))
    colors = [MODEL_COLORS.get(m, "#333333") for m in mt["Model"]]
    plt.barh(mt["Model"], mt["Spearman_IC(ts)"], color=colors)
    plt.xlabel("Spearman IC")
    plt.ylabel("Model")
    plt.title("Figure 2. Rank Correlation with Realized Volatility — Out-of-Sample")
    plt.grid(axis="x", alpha=0.25)
    savefig(fig_dir, "Figure_2_Spearman_IC.png", show)


def plot_roc_pr_curves(
    pred_frames: Dict[str, pd.DataFrame],
    sri_real_oos: pd.Series,
    y_stress: pd.Series,
    pos_rate: float,
    fig_dir: Path,
    show: bool,
) -> None:
    # Figure 3a: ROC curves
    plt.figure(figsize=(8.5, 5.3))
    for m in MODEL_ORDER:
        if m not in pred_frames:
            continue
        score = pred_frames[m].mean(axis=1).astype(float).reindex(sri_real_oos.index)
        det = pd.concat([y_stress.rename("y"), score.rename("score")], axis=1).dropna()
        if det.empty or det["y"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(det["y"].values, det["score"].values)
        roc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{m} ({roc_val:.3f})", color=MODEL_COLORS.get(m), linewidth=1.5)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Figure 3(a). ROC Curves — Stress Detection (OOS)")
    plt.legend(fontsize=8, ncol=1, loc="lower right")
    plt.grid(alpha=0.25)
    savefig(fig_dir, "Figure_3a_ROC_curves.png", show)

    # Figure 3b: PR curves
    plt.figure(figsize=(8.5, 5.3))
    plt.axhline(pos_rate, linestyle="--", color="gray", linewidth=1, label=f"Baseline ({pos_rate:.3f})")
    for m in MODEL_ORDER:
        if m not in pred_frames:
            continue
        score = pred_frames[m].mean(axis=1).astype(float).reindex(sri_real_oos.index)
        det = pd.concat([y_stress.rename("y"), score.rename("score")], axis=1).dropna()
        if det.empty or det["y"].nunique() < 2:
            continue
        prec, rec, _ = precision_recall_curve(det["y"].values, det["score"].values)
        pr_val = auc(rec, prec)
        plt.plot(rec, prec, label=f"{m} ({pr_val:.3f})", color=MODEL_COLORS.get(m), linewidth=1.5)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Figure 3(b). Precision–Recall Curves — Stress Detection (OOS)")
    plt.legend(fontsize=8, ncol=1, loc="best")
    plt.grid(alpha=0.25)
    savefig(fig_dir, "Figure_3b_PR_curves.png", show)


def plot_msi_and_overlay(
    pred_frames: Dict[str, pd.DataFrame],
    sri_real_oos: pd.Series,
    tau_series: pd.Series,
    overlay_curves: Dict[str, pd.DataFrame],
    fig_dir: Path,
    show: bool,
) -> None:
    # Figure 4a: realized vs model-implied MSI
    plt.figure(figsize=(10.5, 4.8))
    sri_real_oos.plot(label="Realized_MSI", color=MODEL_COLORS["Realized_MSI"], linewidth=1.6)
    for m in MODEL_ORDER:
        if m not in pred_frames:
            continue
        pred_frames[m].mean(axis=1).astype(float).reindex(sri_real_oos.index).plot(
            label=m, color=MODEL_COLORS.get(m), linewidth=1.0, alpha=0.80
        )
    # A step line is clearer than many horizontal fold lines.
    tau_series.reindex(sri_real_oos.index).plot(
        label="Threshold", color=MODEL_COLORS["Threshold"], linestyle="--", linewidth=1.4
    )
    plt.xlabel("Date")
    plt.ylabel("MSI")
    plt.title("Figure 4(a). Realized vs Model-Implied Market Stress Index (OOS)")
    plt.legend(fontsize=8, ncol=3, loc="upper left")
    plt.grid(alpha=0.25)
    savefig(fig_dir, "Figure_4a_MSI_timeseries.png", show)

    # Figure 4b: drawdowns
    plt.figure(figsize=(10.5, 4.8))
    for m in MODEL_ORDER:
        if m in overlay_curves:
            overlay_curves[m]["drawdown"].plot(label=m, color=MODEL_COLORS.get(m), linewidth=1.1)
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.title("Figure 4(b). Overlay Strategy Drawdowns (Net) — OOS")
    plt.legend(fontsize=8, ncol=3, loc="lower left")
    plt.grid(alpha=0.25)
    savefig(fig_dir, "Figure_4b_Overlay_drawdowns.png", show)

    # Figure 5a: equity curves
    plt.figure(figsize=(10.5, 4.8))
    for m in MODEL_ORDER:
        if m in overlay_curves:
            overlay_curves[m]["equity"].plot(label=m, color=MODEL_COLORS.get(m), linewidth=1.1)
    plt.xlabel("Date")
    plt.ylabel("Final Wealth")
    plt.title("Figure 5(a). Equity Curves (Overlay Net) — Out-of-Sample")
    plt.legend(fontsize=8, ncol=3, loc="upper left")
    plt.grid(alpha=0.25)
    savefig(fig_dir, "Figure_5a_Overlay_equity_curves.png", show)

    # Figure 5b: drawdowns again for Figure 5 pair
    plt.figure(figsize=(10.5, 4.8))
    for m in MODEL_ORDER:
        if m in overlay_curves:
            overlay_curves[m]["drawdown"].plot(label=m, color=MODEL_COLORS.get(m), linewidth=1.1)
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.title("Figure 5(b). Overlay Strategy Drawdowns (Net) — Out-of-Sample")
    plt.legend(fontsize=8, ncol=3, loc="lower left")
    plt.grid(alpha=0.25)
    savefig(fig_dir, "Figure_5b_Overlay_drawdowns.png", show)


def save_model_color_table(table_dir: Path) -> None:
    pd.DataFrame({"variable": list(MODEL_COLORS.keys()), "color": list(MODEL_COLORS.values())}).to_csv(
        table_dir / "figure_color_palette.csv", index=False
    )


# =============================================================================
# 6. Main pipeline
# =============================================================================

def run_pipeline(cfg: Config = CFG) -> None:
    set_seed(cfg.seed)
    dirs = ensure_dirs(Path(cfg.output_dir))
    save_model_color_table(dirs["tables"])

    print("Downloading adjusted prices from Yahoo Finance...")
    close, logret = download_prices(cfg)
    close.to_csv(dirs["data"] / "adjusted_close_prices.csv")
    logret.to_csv(dirs["data"] / "log_returns.csv")

    print("Building features and H-day forward realized volatility target...")
    per_asset = {t: make_df_one_asset(close, t, cfg) for t in cfg.tickers}
    feature_cols = get_feature_cols(cfg)

    common_idx = None
    for _, df in per_asset.items():
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
    common_idx = common_idx.sort_values()

    folds = build_folds(common_idx, cfg.val_days, cfg.test_days, cfg.step_days, cfg.max_folds)
    if not folds:
        raise RuntimeError("No valid folds. Check date range or split sizes.")

    print(f"Folds: {len(folds)}; first fold: {folds[0]}")

    available_models = ["PERSIST", "EWMA", "HAR", "ARIMA", "RF"]
    if XGBRegressor is not None:
        available_models.append("XGB")
    else:
        print("WARNING: xgboost not installed; XGB skipped.")
    if LGBMRegressor is not None:
        available_models.append("LGB")
    else:
        print("WARNING: lightgbm not installed; LGB skipped.")
    if cfg.run_deep_models and torch is not None:
        available_models += ["LSTM", "TRANSFORMER"]
    else:
        print("WARNING: torch not installed or deep models disabled; LSTM/TRANSFORMER skipped.")

    y_oos_list = []
    p_oos: Dict[str, List[pd.DataFrame]] = {m: [] for m in available_models}
    tau_folds = []
    fold_records = []

    for fold_id, (tr_end, va_start, va_end, te_end) in enumerate(folds, start=1):
        idx_tr = common_idx[common_idx < tr_end]
        idx_va = common_idx[(common_idx >= va_start) & (common_idx < va_end)]
        idx_te = common_idx[(common_idx >= va_end) & (common_idx < te_end)]

        print(f"Fold {fold_id}: train_end={tr_end.date()}, val=({va_start.date()} to {va_end.date()}), test=({va_end.date()} to {te_end.date()})")

        y_te_list = []
        p_te_dict: Dict[str, List[pd.DataFrame]] = {m: [] for m in available_models}

        # Fold-pure tau from training realized MSI only.
        y_train_for_tau = []
        for ticker, df in per_asset.items():
            y_train_for_tau.append(df.loc[idx_tr, "y_future_rv"].to_frame(name=ticker))
        y_train_mat = pd.concat(y_train_for_tau, axis=1).sort_index().apply(pd.to_numeric, errors="coerce")
        msi_train_real = y_train_mat.mean(axis=1).dropna()
        tau_fold = float(msi_train_real.quantile(cfg.stress_q))
        tau_folds.append(tau_fold)

        fold_records.append(
            {
                "fold": fold_id,
                "train_end": tr_end,
                "val_start": va_start,
                "val_end_test_start": va_end,
                "test_end": te_end,
                "tau_train_only": tau_fold,
            }
        )

        for ticker, df in per_asset.items():
            df_tr = df.loc[idx_tr]
            df_va = df.loc[idx_va]
            df_te = df.loc[idx_te]
            y_te_list.append(df_te["y_future_rv"].to_frame(name=ticker))

            p_te_dict["PERSIST"].append(pred_persist(df_te).to_frame(name=ticker))
            p_te_dict["EWMA"].append(pred_ewma(df_te, annual=cfg.annual).to_frame(name=ticker))
            p_te_dict["HAR"].append(pred_har(df_tr, df_te).to_frame(name=ticker))
            p_te_dict["ARIMA"].append(pred_arima(df_tr, df_te.index, cfg).to_frame(name=ticker))
            p_te_dict["RF"].append(pred_rf(df_tr, df_te, feature_cols, cfg).to_frame(name=ticker))

            if "XGB" in available_models:
                p_te_dict["XGB"].append(pred_xgb(df_tr, df_te, feature_cols, cfg).to_frame(name=ticker))
            if "LGB" in available_models:
                p_te_dict["LGB"].append(pred_lgb(df_tr, df_te, feature_cols, cfg).to_frame(name=ticker))

            if "LSTM" in available_models:
                try:
                    p_te_dict["LSTM"].append(pred_deep(df_tr, df_va, df_te, feature_cols, cfg, "lstm").to_frame(name=ticker))
                    p_te_dict["TRANSFORMER"].append(pred_deep(df_tr, df_va, df_te, feature_cols, cfg, "transformer").to_frame(name=ticker))
                except Exception as e:
                    print(f"  WARNING: deep model failed for {ticker} in fold {fold_id}: {e}")

        y_te = pd.concat(y_te_list, axis=1).sort_index().apply(pd.to_numeric, errors="coerce")
        y_oos_list.append(y_te)

        for m in available_models:
            if len(p_te_dict[m]) == 0:
                continue
            p_te = pd.concat(p_te_dict[m], axis=1).sort_index().apply(pd.to_numeric, errors="coerce")
            p_te = p_te.clip(lower=0.0).reindex(index=y_te.index, columns=y_te.columns)
            p_oos[m].append(p_te)

    y_true = pd.concat(y_oos_list).sort_index()
    pred_frames = {m: pd.concat(v).sort_index() for m, v in p_oos.items() if len(v) > 0}

    print("y_true shape:", y_true.shape)
    print("models:", list(pred_frames.keys()))
    print("tau folds:", [round(x, 6) for x in tau_folds])

    pd.DataFrame(fold_records).to_csv(dirs["tables"] / "fold_definitions_and_thresholds.csv", index=False)
    y_true.to_csv(dirs["data"] / "y_true_oos_forward_rv.csv")
    for m, df in pred_frames.items():
        df.to_csv(dirs["data"] / f"pred_oos_{m}.csv")

    # -------------------------------------------------------------------------
    # Forecast metrics
    # -------------------------------------------------------------------------
    metric_rows = []
    fold_metric_rows = []
    for m, p in pred_frames.items():
        yt = y_true.stack()
        yp = p.stack().reindex(yt.index)
        eval_df = pd.concat([yt.rename("y"), yp.rename("yhat")], axis=1).dropna()
        if eval_df.empty:
            metric_rows.append({"Model": m, "RMSE": np.nan, "MAE": np.nan, "Spearman_IC(ts)": np.nan})
            continue
        rmse = safe_rmse(eval_df["y"].values, eval_df["yhat"].values)
        mae = float(mean_absolute_error(eval_df["y"].values, eval_df["yhat"].values))
        ics = []
        for ticker in y_true.columns:
            pair = pd.concat([y_true[ticker].rename("y"), p[ticker].rename("yhat")], axis=1).dropna()
            if len(pair) > 50:
                ics.append(spearman_ic(pair["y"], pair["yhat"]))
        ic = float(np.nanmean(ics)) if ics else np.nan
        metric_rows.append({"Model": m, "RMSE": rmse, "MAE": mae, "Spearman_IC(ts)": ic})

        for fold_id, rec in enumerate(fold_records, start=1):
            va_end, te_end = rec["val_end_test_start"], rec["test_end"]
            idx = y_true.index[(y_true.index >= va_end) & (y_true.index < te_end)]
            yt_f = y_true.loc[idx].stack()
            yp_f = p.loc[idx].stack().reindex(yt_f.index)
            ev = pd.concat([yt_f.rename("y"), yp_f.rename("yhat")], axis=1).dropna()
            if len(ev) == 0:
                continue
            ic_fold = []
            for ticker in y_true.columns:
                pair = pd.concat([y_true.loc[idx, ticker].rename("y"), p.loc[idx, ticker].rename("yhat")], axis=1).dropna()
                if len(pair) > 20:
                    ic_fold.append(spearman_ic(pair["y"], pair["yhat"]))
            fold_metric_rows.append(
                {
                    "fold": fold_id,
                    "Model": m,
                    "RMSE": safe_rmse(ev["y"].values, ev["yhat"].values),
                    "MAE": float(mean_absolute_error(ev["y"].values, ev["yhat"].values)),
                    "Spearman_IC(ts)": float(np.nanmean(ic_fold)) if ic_fold else np.nan,
                }
            )

    metrics_table = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    metrics_table.to_csv(dirs["tables"] / "Table_7_forecast_metrics.csv", index=False)
    fold_metrics.to_csv(dirs["tables"] / "forecast_metrics_by_fold.csv", index=False)
    print("\nForecast metrics:")
    print(metrics_table)

    # -------------------------------------------------------------------------
    # Stress detection with fold-pure tau
    # -------------------------------------------------------------------------
    sri_real_oos = y_true.mean(axis=1).astype(float)
    tau_series = pd.Series(index=sri_real_oos.index, dtype=float)
    for rec in fold_records:
        idx_te = common_idx[(common_idx >= rec["val_end_test_start"]) & (common_idx < rec["test_end"])]
        idx_te = sri_real_oos.index.intersection(idx_te)
        tau_series.loc[idx_te] = rec["tau_train_only"]
    tau_series = tau_series.ffill()

    y_stress = (sri_real_oos > tau_series).astype(int)
    pos_rate = float(y_stress.mean())
    print(f"Stress event rate: {pos_rate:.6f}")

    detection_rows = []
    fold_detection_rows = []
    for m, p in pred_frames.items():
        score = p.mean(axis=1).astype(float).reindex(sri_real_oos.index)
        det = pd.concat([y_stress.rename("y"), score.rename("score"), tau_series.rename("tau")], axis=1).dropna()
        if det.empty or det["y"].nunique() < 2:
            detection_rows.append({"Model": m, "ROC_AUC": np.nan, "PR_AUC": np.nan, "PR_baseline(pos_rate)": pos_rate,
                                   "False_Alarm_Rate": np.nan, "n_episodes": np.nan, "episode_hit_rate": np.nan,
                                   "avg_lead_time_days": np.nan})
            continue
        roc = float(roc_auc_score(det["y"].values, det["score"].values))
        pr = float(average_precision_score(det["y"].values, det["score"].values))
        yhat = (det["score"] > det["tau"]).astype(int)
        fp = int(((yhat == 1) & (det["y"] == 0)).sum())
        tn = int(((yhat == 0) & (det["y"] == 0)).sum())
        far = fp / (fp + tn + 1e-12)
        epm = episode_metrics(det["y"], det["score"], det["tau"])
        detection_rows.append(
            {
                "Model": m,
                "ROC_AUC": roc,
                "PR_AUC": pr,
                "PR_baseline(pos_rate)": pos_rate,
                "False_Alarm_Rate": far,
                **epm,
            }
        )

        for fold_id, rec in enumerate(fold_records, start=1):
            idx = det.index[(det.index >= rec["val_end_test_start"]) & (det.index < rec["test_end"])]
            d = det.loc[idx].dropna()
            if d.empty or d["y"].nunique() < 2:
                continue
            yhat_f = (d["score"] > d["tau"]).astype(int)
            fp_f = int(((yhat_f == 1) & (d["y"] == 0)).sum())
            tn_f = int(((yhat_f == 0) & (d["y"] == 0)).sum())
            epf = episode_metrics(d["y"], d["score"], d["tau"])
            fold_detection_rows.append(
                {
                    "fold": fold_id,
                    "Model": m,
                    "ROC_AUC": float(roc_auc_score(d["y"].values, d["score"].values)),
                    "PR_AUC": float(average_precision_score(d["y"].values, d["score"].values)),
                    "False_Alarm_Rate": fp_f / (fp_f + tn_f + 1e-12),
                    **epf,
                }
            )

    detection_table = pd.DataFrame(detection_rows).sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    fold_detection = pd.DataFrame(fold_detection_rows)
    detection_table.to_csv(dirs["tables"] / "Table_9_10_fold_pure_stress_detection.csv", index=False)
    fold_detection.to_csv(dirs["tables"] / "stress_detection_by_fold.csv", index=False)
    print("\nStress detection metrics:")
    print(detection_table)

    # -------------------------------------------------------------------------
    # Global/leaky tau ablation
    # -------------------------------------------------------------------------
    y_full = pd.concat(
        [df.loc[common_idx, "y_future_rv"].to_frame(name=ticker) for ticker, df in per_asset.items()],
        axis=1,
    ).sort_index().apply(pd.to_numeric, errors="coerce")
    sri_real_full = y_full.mean(axis=1).astype(float).dropna()
    tau_all = float(sri_real_full.quantile(cfg.stress_q))
    oos_dates = sri_real_oos.dropna().index.intersection(tau_series.dropna().index)
    sri_oos = sri_real_oos.reindex(oos_dates).astype(float)
    y_stress_all = (sri_oos > tau_all).astype(int)
    pos_rate_all = float(y_stress_all.mean())

    global_rows = []
    for m, p in pred_frames.items():
        score = p.mean(axis=1).astype(float).reindex(oos_dates)
        det = pd.concat([y_stress_all.rename("y"), score.rename("score")], axis=1).dropna()
        if det.empty or det["y"].nunique() < 2:
            continue
        yhat_g = (det["score"] > tau_all).astype(int)
        fp = int(((yhat_g == 1) & (det["y"] == 0)).sum())
        tn = int(((yhat_g == 0) & (det["y"] == 0)).sum())
        global_rows.append(
            {
                "Model": m,
                "ROC_AUC_global": float(roc_auc_score(det["y"].values, det["score"].values)),
                "PR_AUC_global": float(average_precision_score(det["y"].values, det["score"].values)),
                "PR_baseline_global(pos_rate)": pos_rate_all,
                "False_Alarm_Rate_global": fp / (fp + tn + 1e-12),
            }
        )

    global_table = pd.DataFrame(global_rows)
    ablation = detection_table[["Model", "ROC_AUC", "PR_AUC", "False_Alarm_Rate"]].rename(
        columns={"ROC_AUC": "ROC_AUC_foldpure", "PR_AUC": "PR_AUC_foldpure", "False_Alarm_Rate": "False_Alarm_Rate_foldpure"}
    ).merge(global_table, on="Model", how="left")
    ablation["dROC"] = ablation["ROC_AUC_global"] - ablation["ROC_AUC_foldpure"]
    ablation["dPR"] = ablation["PR_AUC_global"] - ablation["PR_AUC_foldpure"]
    ablation["dFAR"] = ablation["False_Alarm_Rate_global"] - ablation["False_Alarm_Rate_foldpure"]
    ablation = ablation.sort_values("PR_AUC_foldpure", ascending=False).reset_index(drop=True)
    ablation.to_csv(dirs["tables"] / "Table_ablation_fold_pure_vs_global_threshold.csv", index=False)
    print("\nFold-pure vs global threshold ablation:")
    print(ablation)

    # -------------------------------------------------------------------------
    # Overlay diagnostic
    # -------------------------------------------------------------------------
    returns = np.expm1(logret).reindex(common_idx).dropna()
    returns = returns.reindex(sri_real_oos.index).dropna()

    bt_rows = []
    bt_curves = {}
    for m, p in pred_frames.items():
        msi_model = p.mean(axis=1).astype(float).reindex(returns.index).ffill()
        tau_bt = tau_series.reindex(returns.index).ffill()
        bt = backtest_equal_weight_overlay(returns, msi_model, tau_bt, cfg)
        r = bt["net"].dropna()
        sharpe = (r.mean() / (r.std() + 1e-12)) * np.sqrt(cfg.annual)
        cagr = bt["equity"].iloc[-1] ** (cfg.annual / len(bt)) - 1
        maxdd = bt["drawdown"].min()
        bt_rows.append({"Model": m, "Sharpe": sharpe, "CAGR": cagr, "MaxDD": maxdd, "FinalWealth": bt["equity"].iloc[-1]})
        bt_curves[m] = bt
        bt.to_csv(dirs["data"] / f"overlay_daily_{m}.csv")

    backtest_table = pd.DataFrame(bt_rows).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    backtest_table.to_csv(dirs["tables"] / "Table_8_overlay_performance.csv", index=False)
    print("\nOverlay performance:")
    print(backtest_table)

    # -------------------------------------------------------------------------
    # Figures
    # -------------------------------------------------------------------------
    plot_metric_bars(metrics_table, dirs["figures"], cfg.show_plots)
    plot_roc_pr_curves(pred_frames, sri_real_oos, y_stress, pos_rate, dirs["figures"], cfg.show_plots)
    plot_msi_and_overlay(pred_frames, sri_real_oos, tau_series, bt_curves, dirs["figures"], cfg.show_plots)

    print("\nDone.")
    print("Outputs saved to:", dirs["base"].resolve())
    print("Tables saved to:", dirs["tables"].resolve())
    print("Figures saved to:", dirs["figures"].resolve())
    print("\nInstalled optional packages:")
    print("  xgboost:", XGBRegressor is not None)
    print("  lightgbm:", LGBMRegressor is not None)
    print("  torch:", torch is not None)


if __name__ == "__main__":
    run_pipeline(CFG)