# api/main.py
"""
FastAPI REST backend for the Financial Analyst system.

Endpoints:
  POST /analyze          — run full analysis
  GET  /health           — health check
  GET  /agents           — list agent pipeline
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import uvicorn

from agents.graph import run_analysis
from config.settings import settings


app = FastAPI(
    title="AI Financial Analyst",
    description="Local multi-agent stock research system powered by Ollama + LangGraph",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response models ─────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., example="AAPL", description="Stock ticker symbol")
    question: str = Field(
        default="Should I buy or sell this stock?",
        example="Is Tesla risky right now?",
    )


class AnalyzeResponse(BaseModel):
    ticker: str
    question: str
    risk_level: Optional[str]
    market_summary: Optional[str]
    news_sentiment: Optional[str]
    quant_summary: Optional[str]
    final_report: str
    steps_completed: list[str]
    errors: list[str]


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model": settings.LLM_MODEL}


@app.get("/agents")
def list_agents():
    return {
        "pipeline": [
            "market_agent  → downloads prices + computes technicals",
            "news_agent    → scrapes RSS + retrieves filing context",
            "quant_agent   → PySpark statistical analysis",
            "risk_agent    → synthesises risk level",
            "advisor_agent → writes investment memo",
        ]
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    ticker = req.ticker.strip().upper()
    if not ticker.isalpha() or len(ticker) > 6:
        raise HTTPException(status_code=400, detail="Invalid ticker symbol.")

    try:
        state = run_analysis(ticker=ticker, question=req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return AnalyzeResponse(
        ticker=state["ticker"],
        question=state["question"],
        risk_level=state.get("risk_level"),
        market_summary=state.get("market_summary"),
        news_sentiment=state.get("news_sentiment"),
        quant_summary=state.get("quant_summary"),
        final_report=state.get("final_report", "No report generated."),
        steps_completed=state.get("steps_completed", []),
        errors=state.get("errors", []),
    )


# ─── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True,
    )
