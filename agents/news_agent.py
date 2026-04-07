# agents/news_agent.py
"""
News Analyst Agent
- Scrapes Yahoo Finance & Google News RSS feeds
- Retrieves relevant SEC filing context from FAISS
- Summarises sentiment with LLM
"""

import feedparser
import requests
from bs4 import BeautifulSoup
from agents.state import AnalysisState
from agents.llm_client import llm_call
from rag.retriever import retrieve_context
from config.settings import settings


RSS_FEEDS = {
    "yahoo":  "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
    "google": "https://news.google.com/rss/search?q={ticker}+stock&hl=en-US&gl=US&ceid=US:en",
}


def _scrape_rss(ticker: str, max_articles: int = 20) -> list[str]:
    headlines = []
    for source, url_tpl in RSS_FEEDS.items():
        url = url_tpl.format(ticker=ticker)
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:max_articles // 2]:
                headlines.append(entry.title)
        except Exception as e:
            print(f"[NewsAgent] RSS error ({source}): {e}")
    return headlines[:max_articles]


def _sentiment_label(text: str) -> str:
    """Cheap keyword sentiment — used as fallback if LLM call fails."""
    positive = ["beats", "growth", "record", "profit", "strong", "bullish", "surge"]
    negative = ["miss", "loss", "decline", "weak", "layoff", "warning", "bearish", "crash"]
    text_lower = text.lower()
    pos = sum(1 for w in positive if w in text_lower)
    neg = sum(1 for w in negative if w in text_lower)
    if pos > neg: return "POSITIVE"
    if neg > pos: return "NEGATIVE"
    return "NEUTRAL"


def news_agent(state: AnalysisState) -> AnalysisState:
    ticker   = state["ticker"]
    question = state["question"]
    print(f"[NewsAgent] Gathering news for {ticker}…")

    try:
        # 1. Scrape headlines
        headlines = _scrape_rss(ticker, max_articles=settings.NEWS_MAX_ARTICLES)
        state["news_headlines"] = headlines

        # 2. Pull relevant filing context from FAISS RAG
        rag_context = retrieve_context(
            query=f"{ticker} {question}",
            top_k=settings.TOP_K_DOCS,
        )
        state["rag_context"] = rag_context

        # 3. LLM sentiment summary
        headlines_text = "\n".join(f"- {h}" for h in headlines)
        system = (
            "You are a financial news analyst. "
            "Analyse the headlines and filing context below. "
            "Return: SENTIMENT (POSITIVE/NEGATIVE/NEUTRAL), then 2 sentences explaining why. "
            "No markdown."
        )
        user = (
            f"Ticker: {ticker}\n\n"
            f"RECENT HEADLINES:\n{headlines_text}\n\n"
            f"FILING CONTEXT:\n{rag_context}"
        )
        sentiment_response = llm_call(system, user)
        state["news_sentiment"] = sentiment_response
        state["steps_completed"].append("news_agent")

    except Exception as e:
        state["errors"].append(f"news_agent error: {e}")
        state["news_sentiment"] = _sentiment_label(" ".join(state.get("news_headlines") or []))

    return state
