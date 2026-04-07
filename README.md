<<<<<<< HEAD
# finance-analyst
=======
# 🤖 AI Financial Analyst — Local Multi-Agent System

A fully local, zero-cost AI stock research system using LangGraph, Ollama, FAISS, and PySpark.

```
"Is Tesla risky right now?"
         │
         ▼
┌─────────────────────────────────────────────────────┐
│  LangGraph Orchestrator                              │
│                                                     │
│  MarketAgent → NewsAgent → QuantAgent               │
│                                → RiskAgent          │
│                                    → AdvisorAgent   │
└─────────────────────────────────────────────────────┘
         │
         ▼
  📊 Investment Research Memo
```

---

## ✨ Features

| Feature | Technology |
|---|---|
| Agent orchestration | LangGraph |
| Local LLM | Ollama (Llama3 / Mistral / Phi-3) |
| Real stock data | yfinance |
| News scraping | RSS (Yahoo Finance, Google News) |
| SEC filings RAG | FAISS + sentence-transformers |
| Big data analytics | PySpark (local mode) |
| REST API | FastAPI |
| Optional deployment | Docker |

---

## 🚀 Quick Start

### 1. Prerequisites

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull a model (pick one)
ollama pull llama3        # recommended
ollama pull mistral
ollama pull phi3

# Verify Ollama is running
ollama serve &
```

### 2. Install Python dependencies

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure (optional)

```bash
cp .env.example .env
# Edit .env to change model or settings
```

### 4. Download SEC filings & build RAG index

```bash
# Download 10-K and 10-Q for tickers you care about
python scripts/download_filings.py AAPL TSLA MSFT NVDA AMZN

# Build the FAISS vector index
python -m rag.indexer
```

### 5. Run analysis

**CLI:**
```bash
python main.py AAPL "Should I buy Apple this week?"
python main.py TSLA "Is Tesla risky right now?"
python main.py NVDA "What does Nvidia's long-term risk profile look like?"
```

**API Server:**
```bash
python main.py server
# → http://localhost:8000

# In another terminal:
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "question": "Is Apple a good buy?"}'
```

**API Docs:**
```
http://localhost:8000/docs   ← Swagger UI
http://localhost:8000/redoc  ← ReDoc
```

---

## 🏗️ Project Structure

```
financial-analyst/
├── agents/
│   ├── state.py          ← Shared LangGraph state (TypedDict)
│   ├── graph.py          ← LangGraph workflow definition
│   ├── llm_client.py     ← Ollama LLM wrapper
│   ├── market_agent.py   ← Price data + technical indicators
│   ├── news_agent.py     ← RSS scraping + RAG retrieval
│   ├── quant_agent.py    ← PySpark statistical analysis
│   ├── risk_agent.py     ← Risk synthesis (LOW/MEDIUM/HIGH/EXTREME)
│   └── advisor_agent.py  ← Final investment memo writer
│
├── rag/
│   ├── indexer.py        ← Build FAISS index from filings
│   └── retriever.py      ← Query the FAISS index
│
├── api/
│   └── main.py           ← FastAPI REST endpoints
│
├── config/
│   └── settings.py       ← Pydantic settings (reads .env)
│
├── scripts/
│   └── download_filings.py  ← SEC EDGAR downloader
│
├── data/
│   ├── filings/          ← Downloaded SEC 10-K/10-Q files
│   └── faiss_index/      ← Built FAISS index + chunk pickles
│
├── tests/
│   └── test_agents.py    ← Pytest unit tests
│
├── main.py               ← CLI entrypoint
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## 🔄 Agent Pipeline

```
User Question
     │
     ▼
┌──────────────────────────────────────────────────────┐
│ 1. MarketAgent                                        │
│    • Downloads 5 years OHLCV via yfinance             │
│    • Computes RSI, MACD, Bollinger Bands, SMA/EMA     │
│    • LLM writes technical trend summary               │
└──────────────────────────┬───────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────┐
│ 2. NewsAgent                                          │
│    • Scrapes Yahoo Finance + Google News RSS          │
│    • Retrieves relevant SEC filing chunks (FAISS RAG) │
│    • LLM writes sentiment summary                     │
└──────────────────────────┬───────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────┐
│ 3. QuantAgent                                         │
│    • Loads 5-year price history                       │
│    • PySpark: annualised vol, max drawdown, Sharpe    │
│    • Classifies volatility regime (LOW/MED/HIGH)      │
│    • LLM writes quantitative risk summary             │
└──────────────────────────┬───────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────┐
│ 4. RiskAgent                                          │
│    • Aggregates all signals                           │
│    • Returns: LOW / MEDIUM / HIGH / EXTREME           │
└──────────────────────────┬───────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────┐
│ 5. AdvisorAgent                                       │
│    • Writes structured investment research memo       │
│    • Includes recommendation + disclaimer             │
└──────────────────────────┬───────────────────────────┘
                           │
                           ▼
                  📄 Final Report
```

---

## 🧪 Tests

```bash
pytest tests/ -v
```

---

## 🐳 Docker

```bash
# Make sure Ollama is running on your host first
docker-compose up --build
```

---

## 💡 Changing the LLM

Edit `.env`:
```
LLM_MODEL=mistral     # or phi3, llama3:70b, etc.
```

Or run any model Ollama supports:
```bash
ollama pull mistral
```

---

## ⚠️ Disclaimer

This system is for **educational purposes only**. It is not financial advice. Always consult a qualified financial advisor before making investment decisions.
>>>>>>> e943c6e (full commit)
