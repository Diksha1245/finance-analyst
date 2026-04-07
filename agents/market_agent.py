# agents/market_agent.py
"""
Market Analyst Agent
- Downloads OHLCV price data via yfinance
- Calculates RSI, MACD, Bollinger Bands, SMA/EMA
- Summarises trend using the LLM
"""

import yfinance as yf
import pandas as pd
import ta
from datetime import datetime, timedelta
from agents.state import AnalysisState
from agents.llm_client import llm_call
from config.settings import settings


# ─── helpers ──────────────────────────────────────────────────────────────────

def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance MultiIndex columns e.g. ('Close','AAPL') -> 'Close'."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    df.index.name = "Date"
    return df


def _fetch_price_data(ticker: str, years: int = 2) -> pd.DataFrame:
    end = datetime.today()
    start = end - timedelta(days=365 * years)
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    df = _flatten_columns(df)
    df.dropna(inplace=True)
    return df


def _compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"].squeeze()

    # Trend
    df["SMA_20"]  = ta.trend.sma_indicator(close, window=20)
    df["SMA_50"]  = ta.trend.sma_indicator(close, window=50)
    df["EMA_12"]  = ta.trend.ema_indicator(close, window=12)

    # Momentum
    df["RSI"]     = ta.momentum.rsi(close, window=14)
    macd_obj      = ta.trend.MACD(close)
    df["MACD"]    = macd_obj.macd()
    df["MACD_sig"]= macd_obj.macd_signal()

    # Volatility
    bb            = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    df["BB_upper"]= bb.bollinger_hband()
    df["BB_lower"]= bb.bollinger_lband()
    df["BB_pct"]  = bb.bollinger_pband()   # 0=lower, 1=upper

    return df


def _build_snapshot(df: pd.DataFrame, ticker: str) -> dict:
    latest = df.iloc[-1]
    prev   = df.iloc[-2]

    return {
        "ticker":          ticker,
        "current_price":   round(float(latest["Close"]), 2),
        "prev_close":      round(float(prev["Close"]), 2),
        "pct_change_1d":   round((float(latest["Close"]) / float(prev["Close"]) - 1) * 100, 2),
        "rsi":             round(float(latest["RSI"]), 1),
        "macd":            round(float(latest["MACD"]), 4),
        "macd_signal":     round(float(latest["MACD_sig"]), 4),
        "sma_20":          round(float(latest["SMA_20"]), 2),
        "sma_50":          round(float(latest["SMA_50"]), 2),
        "bb_pct":          round(float(latest["BB_pct"]), 2),
        "52w_high":        round(float(df["Close"].max()), 2),
        "52w_low":         round(float(df["Close"].min()), 2),
        "avg_volume_30d":  int(df["Volume"].tail(30).mean()),
    }


# ─── agent node ───────────────────────────────────────────────────────────────

def market_agent(state: AnalysisState) -> AnalysisState:
    ticker = state["ticker"]
    print(f"[MarketAgent] Fetching data for {ticker}…")

    try:
        df = _fetch_price_data(ticker, years=settings.LOOKBACK_YEARS)
        df = _compute_indicators(df)
        snapshot = _build_snapshot(df, ticker)

        # Ask LLM to interpret the technicals
        system = (
            "You are a senior technical analyst. "
            "Given market indicators, write a concise 3-sentence trend summary. "
            "Use plain language. No markdown."
        )
        user = f"Ticker: {ticker}\nIndicators:\n{snapshot}"
        summary = llm_call(system, user)

        state["price_data"]            = snapshot
        state["technical_indicators"]  = snapshot
        state["market_summary"]        = summary
        state["steps_completed"].append("market_agent")

    except Exception as e:
        state["errors"].append(f"market_agent error: {e}")

    return state