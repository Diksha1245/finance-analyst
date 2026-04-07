# agents/state.py
from typing import TypedDict, Optional, List, Dict, Any
from dataclasses import dataclass, field


class AnalysisState(TypedDict):
    """Shared state passed between all agents in the graph."""

    # Input
    ticker: str
    question: str

    # Market Agent output
    price_data: Optional[Dict[str, Any]]
    technical_indicators: Optional[Dict[str, Any]]
    market_summary: Optional[str]

    # News Agent output
    news_headlines: Optional[List[str]]
    rag_context: Optional[str]
    news_sentiment: Optional[str]

    # Quant Agent output
    quant_stats: Optional[Dict[str, Any]]
    quant_summary: Optional[str]

    # Risk Agent output
    risk_level: Optional[str]   # "LOW" | "MEDIUM" | "HIGH" | "EXTREME"
    risk_reasoning: Optional[str]

    # Final output
    final_report: Optional[str]

    # Metadata
    errors: List[str]
    steps_completed: List[str]
