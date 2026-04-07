# agents/quant_agent.py
"""
Quantitative Analyst Agent
- Uses PySpark (local mode) to crunch 5+ years of historical OHLCV data
- Computes: volatility regimes, max drawdown, crash frequency, Sharpe ratio
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from agents.state import AnalysisState
from agents.llm_client import llm_call

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False
    print("[QuantAgent] PySpark not available, falling back to pandas.")


# ─── helpers ──────────────────────────────────────────────────────────────────

def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Modern yfinance (0.2.x+) returns a MultiIndex DataFrame with columns like
    ('Close', 'AAPL'), ('Volume', 'AAPL') when downloading a single ticker.
    Flatten to simple names: 'Close', 'Volume', etc.
    """
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    df.index.name = "Date"
    return df


def _get_spark():
    return (
        SparkSession.builder
        .appName("FinancialAnalyst")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )


# ─── Spark-based analytics ────────────────────────────────────────────────────

def _compute_spark_stats(df_pd: pd.DataFrame) -> dict:
    """Run heavy statistics via Spark."""
    df_pd = _flatten_columns(df_pd.copy())

    spark = _get_spark()
    spark.sparkContext.setLogLevel("ERROR")

    df = spark.createDataFrame(df_pd.reset_index())

    w = Window.orderBy("Date")
    df = df.withColumn(
        "daily_return",
        (F.col("Close") - F.lag("Close", 1).over(w)) / F.lag("Close", 1).over(w)
    ).na.drop()

    stats_row = df.agg(
        F.mean("daily_return").alias("mean_return"),
        F.stddev("daily_return").alias("std_return"),
        F.min("Close").alias("min_price"),
        F.max("Close").alias("max_price"),
        F.count("daily_return").alias("trading_days"),
    ).collect()[0]

    closes        = df_pd["Close"].values.astype(float)
    peak          = np.maximum.accumulate(closes)
    max_dd        = round(float(((closes - peak) / peak).min()) * 100, 2)

    mean_ret      = float(stats_row["mean_return"])
    std_ret       = float(stats_row["std_return"])
    sharpe        = round((mean_ret / std_ret) * np.sqrt(252), 3) if std_ret > 0 else 0.0

    daily_returns = df_pd["Close"].astype(float).pct_change().dropna()
    crash_days    = int((daily_returns < -0.03).sum())
    total_days    = len(daily_returns)
    ann_vol       = round(std_ret * np.sqrt(252) * 100, 2)
    vol_regime    = "LOW" if ann_vol < 20 else ("MEDIUM" if ann_vol < 40 else "HIGH")

    spark.stop()

    return {
        "annualised_volatility_pct": ann_vol,
        "volatility_regime":         vol_regime,
        "max_drawdown_pct":          max_dd,
        "sharpe_ratio":              sharpe,
        "crash_days_gt3pct":         crash_days,
        "crash_rate_pct":            round(crash_days / total_days * 100, 2),
        "trading_days_analysed":     total_days,
        "mean_daily_return_pct":     round(mean_ret * 100, 4),
    }


def _compute_pandas_stats(df_pd: pd.DataFrame) -> dict:
    """Fallback when Spark unavailable."""
    df_pd         = _flatten_columns(df_pd.copy())
    closes        = df_pd["Close"].values.astype(float)
    daily_returns = pd.Series(closes).pct_change().dropna()

    peak       = np.maximum.accumulate(closes)
    max_dd     = round(float(((closes - peak) / peak).min()) * 100, 2)
    ann_vol    = round(float(daily_returns.std()) * np.sqrt(252) * 100, 2)
    sharpe     = round((daily_returns.mean() / daily_returns.std()) * np.sqrt(252), 3)
    crash_days = int((daily_returns < -0.03).sum())
    vol_regime = "LOW" if ann_vol < 20 else ("MEDIUM" if ann_vol < 40 else "HIGH")

    return {
        "annualised_volatility_pct": ann_vol,
        "volatility_regime":         vol_regime,
        "max_drawdown_pct":          max_dd,
        "sharpe_ratio":              sharpe,
        "crash_days_gt3pct":         crash_days,
        "crash_rate_pct":            round(crash_days / len(daily_returns) * 100, 2),
        "trading_days_analysed":     len(daily_returns),
        "mean_daily_return_pct":     round(float(daily_returns.mean()) * 100, 4),
    }


# ─── agent node ───────────────────────────────────────────────────────────────

def quant_agent(state: AnalysisState) -> AnalysisState:
    ticker = state["ticker"]
    print(f"[QuantAgent] Running quantitative analysis for {ticker}…")

    try:
        end   = datetime.today()
        start = end - timedelta(days=365 * 5)
        df    = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        df.dropna(inplace=True)

        stats = _compute_spark_stats(df) if SPARK_AVAILABLE else _compute_pandas_stats(df)
        state["quant_stats"] = stats

        system = (
            "You are a quantitative analyst. "
            "Given these statistics, write a 3-sentence quantitative risk summary. "
            "Be specific about numbers. No markdown."
        )
        user = f"Ticker: {ticker}\nStatistics:\n{stats}"
        state["quant_summary"] = llm_call(system, user)
        state["steps_completed"].append("quant_agent")

    except Exception as e:
        state["errors"].append(f"quant_agent error: {e}")

    return state