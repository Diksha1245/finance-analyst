# agents/graph.py
"""
LangGraph Orchestration
Defines the multi-agent workflow as a directed graph.

Flow:
    START
      │
      ▼
  market_agent  ──► news_agent
                         │
                         ▼
                    quant_agent
                         │
                         ▼
                    risk_agent
                         │
                         ▼
                   advisor_agent
                         │
                         ▼
                        END
"""

from langgraph.graph import StateGraph, END
from agents.state import AnalysisState
from agents.market_agent import market_agent
from agents.news_agent import news_agent
from agents.quant_agent import quant_agent
from agents.risk_agent import risk_agent
from agents.advisor_agent import advisor_agent


def _initial_state(ticker: str, question: str) -> AnalysisState:
    return AnalysisState(
        ticker=ticker,
        question=question,
        price_data=None,
        technical_indicators=None,
        market_summary=None,
        news_headlines=None,
        rag_context=None,
        news_sentiment=None,
        quant_stats=None,
        quant_summary=None,
        risk_level=None,
        risk_reasoning=None,
        final_report=None,
        errors=[],
        steps_completed=[],
    )


def build_graph() -> StateGraph:
    """Construct and compile the LangGraph workflow."""
    workflow = StateGraph(AnalysisState)

    # Register nodes
    workflow.add_node("market_agent",  market_agent)
    workflow.add_node("news_agent",    news_agent)
    workflow.add_node("quant_agent",   quant_agent)
    workflow.add_node("risk_agent",    risk_agent)
    workflow.add_node("advisor_agent", advisor_agent)

    # Define edges (sequential pipeline)
    workflow.set_entry_point("market_agent")
    workflow.add_edge("market_agent",  "news_agent")
    workflow.add_edge("news_agent",    "quant_agent")
    workflow.add_edge("quant_agent",   "risk_agent")
    workflow.add_edge("risk_agent",    "advisor_agent")
    workflow.add_edge("advisor_agent", END)

    return workflow.compile()


def run_analysis(ticker: str, question: str) -> AnalysisState:
    """Entry point: run the full analysis pipeline."""
    graph = build_graph()
    initial = _initial_state(ticker.upper(), question)
    final_state = graph.invoke(initial)
    return final_state
