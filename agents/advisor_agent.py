# agents/advisor_agent.py
"""
Portfolio Manager / Advisor Agent
- Final agent in the pipeline
- Writes the investment research memo
"""

from datetime import datetime
from agents.state import AnalysisState
from agents.llm_client import llm_call


ADVISOR_SYSTEM_PROMPT = """
You are a senior portfolio manager writing an investment research memo.
Use the provided analysis to write a clear, professional report.

Structure your report EXACTLY like this:

=== INVESTMENT RESEARCH MEMO ===
Ticker: {ticker}
Date: {date}

EXECUTIVE SUMMARY
[2-3 sentences answering the user's question directly]

MARKET OUTLOOK
[Technical trend analysis — what the price action tells us]

NEWS & FUNDAMENTAL CONTEXT
[Key news themes and filing insights]

QUANTITATIVE RISK PROFILE
[Key stats: vol, drawdown, Sharpe, crash frequency]

RISK ASSESSMENT
Risk Level: [LOW/MEDIUM/HIGH/EXTREME]
[Risk reasoning]

RECOMMENDATION
[Clear, actionable recommendation. E.g. "Avoid new positions", "Accumulate on dips", "Hold with stop-loss at X"]

DISCLAIMER
This report is AI-generated for educational purposes only. Not financial advice.
=================================

Write in plain English. Be specific with numbers. No markdown bullets.
"""


def advisor_agent(state: AnalysisState) -> AnalysisState:
    ticker = state["ticker"]
    print(f"[AdvisorAgent] Writing final report for {ticker}…")

    try:
        user_prompt = f"""
USER QUESTION: {state['question']}
TICKER: {ticker}

MARKET SUMMARY:
{state.get('market_summary', 'N/A')}

PRICE SNAPSHOT:
{state.get('price_data', {})}

NEWS SENTIMENT:
{state.get('news_sentiment', 'N/A')}

RECENT HEADLINES:
{chr(10).join(state.get('news_headlines', [])[:10])}

QUANT SUMMARY:
{state.get('quant_summary', 'N/A')}

QUANT STATS:
{state.get('quant_stats', {})}

RISK LEVEL: {state.get('risk_level', 'N/A')}
RISK REASONING: {state.get('risk_reasoning', 'N/A')}
"""
        report_prompt = ADVISOR_SYSTEM_PROMPT.format(
            ticker=ticker,
            date=datetime.today().strftime("%Y-%m-%d"),
        )
        report = llm_call(report_prompt, user_prompt, temperature=0.3)
        state["final_report"] = report
        state["steps_completed"].append("advisor_agent")

    except Exception as e:
        state["errors"].append(f"advisor_agent error: {e}")
        state["final_report"] = f"Report generation failed: {e}"

    return state
