# tests/test_agents.py
"""
Unit tests for each agent.
Run: pytest tests/ -v
"""

import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np


# ─── Market Agent ──────────────────────────────────────────────────────────────

def _mock_price_df():
    dates  = pd.date_range("2022-01-01", periods=100)
    closes = np.random.uniform(100, 200, 100)
    return pd.DataFrame({
        "Open": closes * 0.99,
        "High": closes * 1.01,
        "Low":  closes * 0.98,
        "Close": closes,
        "Volume": np.random.randint(1_000_000, 10_000_000, 100),
    }, index=dates)


def test_market_agent_computes_indicators():
    from agents.market_agent import _compute_indicators, _build_snapshot
    df  = _mock_price_df()
    df  = _compute_indicators(df)
    snap = _build_snapshot(df, "TEST")

    assert "current_price" in snap
    assert "rsi"           in snap
    assert "sma_20"        in snap
    assert snap["rsi"] >= 0 and snap["rsi"] <= 100


# ─── Quant Agent ───────────────────────────────────────────────────────────────

def test_quant_pandas_stats():
    from agents.quant_agent import _compute_pandas_stats
    df    = _mock_price_df()
    stats = _compute_pandas_stats(df)

    assert "annualised_volatility_pct" in stats
    assert "max_drawdown_pct"          in stats
    assert "sharpe_ratio"              in stats
    assert stats["max_drawdown_pct"] <= 0   # drawdown is always negative


# ─── Risk Agent ────────────────────────────────────────────────────────────────

def test_risk_parser():
    from agents.risk_agent import _parse_risk

    sample = "RISK_LEVEL: HIGH\nREASONING: Elevated volatility and negative news."
    level, reasoning = _parse_risk(sample)
    assert level     == "HIGH"
    assert "volatility" in reasoning.lower()

    # Invalid level defaults to MEDIUM
    level2, _ = _parse_risk("RISK_LEVEL: BANANA\nREASONING: whatever")
    assert level2 == "MEDIUM"


# ─── RAG Retriever ─────────────────────────────────────────────────────────────

def test_retriever_no_index(tmp_path, monkeypatch):
    """Should return a graceful message when no index exists."""
    from config.settings import settings
    monkeypatch.setattr(settings, "FAISS_INDEX_PATH", tmp_path / "nonexistent")

    # Reset cached globals
    import rag.retriever as r
    r._index  = None
    r._chunks = None

    result = r.retrieve_context("Apple earnings")
    assert "No filing context" in result or "No relevant" in result


# ─── Graph ─────────────────────────────────────────────────────────────────────

def test_graph_builds():
    from agents.graph import build_graph
    graph = build_graph()
    assert graph is not None


# ─── API ───────────────────────────────────────────────────────────────────────

def test_api_health():
    from fastapi.testclient import TestClient
    from api.main import app
    client   = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_api_invalid_ticker():
    from fastapi.testclient import TestClient
    from api.main import app
    client   = TestClient(app)
    response = client.post("/analyze", json={"ticker": "INVALID123456"})
    assert response.status_code == 400
