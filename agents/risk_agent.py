# agents/risk_agent.py
"""
Risk Officer Agent
- Aggregates signals from market, news, and quant agents
- Determines overall risk level: LOW / MEDIUM / HIGH / EXTREME
"""

from agents.state import AnalysisState
from agents.llm_client import llm_call


RISK_SYSTEM_PROMPT = """
You are a Chief Risk Officer at an investment bank.
You receive signals from three analysts:
  1. Market Analyst (technical signals)
  2. News Analyst (sentiment + filings)
  3. Quantitative Analyst (statistical risk)

Your job:
  - Synthesise all signals.
  - Output EXACTLY one of: LOW / MEDIUM / HIGH / EXTREME
  - Then explain your reasoning in 3-5 sentences.

Format your response as:
RISK_LEVEL: <LOW|MEDIUM|HIGH|EXTREME>
REASONING: <your explanation>

No markdown. No extra text.
"""


def _parse_risk(response: str) -> tuple[str, str]:
    """Extract risk level and reasoning from LLM response."""
    lines = response.strip().splitlines()
    risk_level = "MEDIUM"
    reasoning  = response

    for line in lines:
        if line.upper().startswith("RISK_LEVEL:"):
            val = line.split(":", 1)[1].strip().upper()
            if val in ("LOW", "MEDIUM", "HIGH", "EXTREME"):
                risk_level = val
        elif line.upper().startswith("REASONING:"):
            reasoning = line.split(":", 1)[1].strip()

    return risk_level, reasoning


def risk_agent(state: AnalysisState) -> AnalysisState:
    ticker = state["ticker"]
    print(f"[RiskAgent] Evaluating risk for {ticker}…")

    try:
        user_prompt = f"""
Ticker: {ticker}
User Question: {state['question']}

--- MARKET ANALYST ---
{state.get('market_summary', 'N/A')}
Technical Indicators: {state.get('technical_indicators', {})}

--- NEWS ANALYST ---
{state.get('news_sentiment', 'N/A')}

--- QUANTITATIVE ANALYST ---
{state.get('quant_summary', 'N/A')}
Stats: {state.get('quant_stats', {})}
"""
        response                = llm_call(RISK_SYSTEM_PROMPT, user_prompt)
        risk_level, reasoning   = _parse_risk(response)

        state["risk_level"]     = risk_level
        state["risk_reasoning"] = reasoning
        state["steps_completed"].append("risk_agent")

    except Exception as e:
        state["errors"].append(f"risk_agent error: {e}")
        state["risk_level"]     = "MEDIUM"
        state["risk_reasoning"] = "Risk assessment unavailable due to error."

    return state
