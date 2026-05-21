# AI Stock Analyzer

An interactive stock analysis and AI-powered recommendation app built with **Streamlit**, **yfinance**, and **OpenAI**.

---

## Features

- Enter any stock ticker (e.g. `TCS.NS`, `AAPL`) or company name — auto-resolves to Yahoo Finance symbol
- **Fundamental analysis** — ROE, ROCE, P/E, Debt/Equity and more
- **Quarterly growth** — Revenue and profit growth trends
- **Technical indicators** — RSI and MACD with interactive charts
- **News sentiment** — Scrapes recent headlines and scores them (TextBlob or VADER)
- **AI recommendation** — BUY / HOLD / SELL via OpenAI GPT
- **Portfolio tracker** — Track P&L and get HOLD / BOOK PROFIT / STOP LOSS signals
- **Stock screener** — Filter tickers by ROE and RSI thresholds

---

## Project Structure

```
Stock_analyzer/
├── app.py                  # Streamlit UI entry point
├── config.py               # Loads OPENAI_API_KEY from .env
├── requirements.txt        # Python dependencies
├── .env                    # API keys (not committed to git)
├── data/
│   └── fetch_data.py       # yfinance ticker resolver & data fetcher
├── analysis/
│   ├── fundamentals.py     # Financial ratios (ROE, ROCE, P/E, etc.)
│   ├── growth.py           # Quarterly revenue & profit growth
│   ├── technicals.py       # RSI and MACD indicators
│   └── sentiment.py        # News headline scraping + sentiment scoring
├── ai/
│   └── advisor.py          # OpenAI GPT BUY/HOLD/SELL advisor
├── screener/
│   └── screener.py         # Filter stocks by fundamental + technical criteria
└── portfoloi/
    └── tracker.py          # Portfolio P&L tracker with action signals
```

---

## Application Flow

```mermaid
flowchart TD
  A[User Input: Ticker or Company Name] --> B[Resolver - data/fetch_data.py]
  B -->|Auto-resolves symbol via Yahoo Search| C[Resolved yfinance Ticker]
  C --> D[Data Fetch - yfinance history & financials]
  D --> E1[Fundamentals - fundamentals.py]
  D --> E2[Quarterly Growth - growth.py]
  D --> E3[Technical Indicators - technicals.py]
  D --> E4[News Sentiment - sentiment.py]
  E1 --> F[AI Advisor - ai/advisor.py]
  E2 --> F
  E3 --> F
  E4 --> F
  D --> UI[Streamlit UI - app.py]
  F --> UI
  UI --> G[User: Ratios · Growth · Sentiment · Charts · AI Recommendation]
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Stock_analyzer
```

### 2. Create and activate a virtual environment

```bash
python3.13 -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the `Stock_analyzer/` directory:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Optionally override the sentiment backend (default: `textblob`):

```env
SENTIMENT_BACKEND=textblob   # or: vader, auto
```

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Module Details

| Module | File | Description |
|---|---|---|
| Data Fetcher | `data/fetch_data.py` | Resolves company name → Yahoo symbol using `.NS`/`.BO` heuristics and Yahoo Search API, then fetches data via `yfinance` |
| Fundamentals | `analysis/fundamentals.py` | Extracts ROE, ROCE, P/E ratio, Debt/Equity using robust row-label matching on financial tables |
| Growth | `analysis/growth.py` | Computes average quarterly revenue and profit growth rates from `quarterly_financials` |
| Technicals | `analysis/technicals.py` | Calculates RSI (14-period) and MACD from 6-month price history using the `ta` library |
| Sentiment | `analysis/sentiment.py` | Scrapes Google News headlines via `requests`/`BeautifulSoup`, scores with TextBlob or VADER |
| AI Advisor | `ai/advisor.py` | Assembles all metrics into a prompt and calls OpenAI GPT for a BUY/HOLD/SELL recommendation |
| Screener | `screener/screener.py` | Filters a list of tickers keeping those with ROE > 15% and RSI < 70 |
| Portfolio Tracker | `portfoloi/tracker.py` | Computes return % per holding; signals BOOK PROFIT (>20%), STOP LOSS (<-10%), or HOLD |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required for AI advisor |
| `SENTIMENT_BACKEND` | `textblob` | Sentiment engine: `textblob`, `vader`, or `auto` |

---

## Dependencies

See [requirements.txt](requirements.txt). Key packages:

- `streamlit` — UI framework
- `yfinance` — Stock data (price history, financials)
- `openai` — GPT-based AI recommendation
- `ta` — Technical analysis indicators (RSI, MACD)
- `textblob` — Sentiment analysis (default backend)
- `vaderSentiment` — Optional VADER sentiment backend
- `beautifulsoup4` — HTML parsing for news scraping
- `requests` — HTTP requests for news scraping and symbol resolution
- `pandas`, `numpy` — Data manipulation
- `python-dotenv` — `.env` file loading

---

## Troubleshooting

- **Empty data for a ticker** — Try appending `.NS` (NSE) or `.BO` (BSE) for Indian stocks, e.g. `RELIANCE.NS`.
- **Streamlit watchdog warning** — Install `watchdog` for better hot-reload: `pip install watchdog`.
- **VADER not available** — Install with `pip install vaderSentiment` and set `SENTIMENT_BACKEND=vader`.

---

## Roadmap

- [ ] Add data provider fallbacks (Alpha Vantage, Finnhub)
- [ ] Persist sentiment backend preference in Streamlit session state
- [ ] Add unit tests for resolver heuristics and label-matching
- [ ] Export analysis report as PDF
