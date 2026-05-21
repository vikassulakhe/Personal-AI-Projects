# AI Travel Planner Agent

An AI-powered travel planning agent built with **LangGraph**, **LangChain**, and **OpenAI GPT-4o**. Takes a natural language travel request and produces a full trip plan — flights, hotels, weather, attractions, itinerary, and budget breakdown.

---

## Features

- Natural language input — just describe your trip in plain English
- **LangGraph** multi-node agent pipeline with conditional routing and error handling
- **LLM-powered** input parsing (GPT-4o) with regex fallback when no API key is available
- Flight & hotel search with scoring/ranking logic
- Weather check and local attractions discovery
- Day-by-day itinerary generation
- Budget calculation and cost breakdown
- **Streamlit UI** for interactive use + **CLI** entry point
- Streaming support — see each planning step in real time

---

## Project Structure

```
Travel-planer-agent/
├── streamlit_app.py            # Streamlit web UI entry point
├── main.py                     # CLI entry point
├── requirements.txt            # Python dependencies
├── .env                        # API keys (not committed to git)
├── travel_planner_module/      # Core agent package
│   ├── __init__.py             # Exports: build_graph, create_initial_state, plan_trip
│   ├── graph.py                # LangGraph StateGraph definition
│   ├── state.py                # TravelPlannerState TypedDict + initial state factory
│   ├── models.py               # Domain dataclasses (TravelRequest, FlightOption, etc.)
│   ├── routing.py              # Conditional edge router (routes by planning_stage)
│   └── nodes/
│       ├── __init__.py         # Re-exports all node functions
│       ├── input_processor.py  # Node 1: LLM parses user text → TravelRequest
│       ├── search.py           # Nodes 2-3: flight & hotel search
│       ├── discovery.py        # Nodes 4-5: weather check & attractions finder
│       ├── planning.py         # Nodes 6-8: select options, build itinerary, calculate budget
│       ├── formatter.py        # Node 9: format final plan as markdown
│       └── error_handler.py    # Error node: captures and surfaces failures
└── utils/
    ├── __init__.py
    └── utils_functions.py      # LLM factory (get_llm), regex fallback extractor
```

---

## Agent Flow

### High-Level Overview

```mermaid
flowchart LR
    UI([🖥️ Streamlit UI\nor CLI]) -->|natural language\ntravel request| AG
    subgraph AG [LangGraph Agent]
        direction TB
        N1[🧠 Parse Input\nGPT-4o] --> N2[✈️ Search Flights]
        N2 --> N3[🏨 Search Hotels]
        N3 --> N4[🌤️ Check Weather]
        N4 --> N5[🗺️ Find Attractions]
        N5 --> N6[🎯 Select Best Options]
        N6 --> N7[📅 Build Itinerary]
        N7 --> N8[💰 Calculate Budget]
        N8 --> N9[📄 Format Plan]
    end
    AG -->|final travel plan| OUT([📋 Complete Trip Plan])
    AG -->|any failure| ERR([⚠️ Error Handler])
```

---

### Detailed Node-by-Node Flow

```mermaid
flowchart TD
    START(["▶️ START"]) --> A

    A["🧠 process_input
    ─────────────────
    • Send user text to GPT-4o
    • Extract: origin, destination,
      dates, budget, travelers,
      trip type & preferences
    • Fallback: regex parser
    • Output: TravelRequest object"]

    A -->|"✅ flight_search"| B
    A -->|"❌ error"| ERR

    B["✈️ search_flights
    ─────────────────
    • Filter flights by budget
    • Options: airline, time,
      duration, price, stops
    • Output: List of FlightOption"]

    B -->|"✅ hotel_search"| C
    B -->|"❌ error"| ERR

    C["🏨 search_hotels
    ─────────────────
    • Filter hotels by budget
    • Options: name, rating,
      price/night, distance
    • Output: List of HotelOption"]

    C -->|"✅ weather_check"| D
    C -->|"❌ error"| ERR

    D["🌤️ check_weather
    ─────────────────
    • Look up forecast for
      destination & travel dates
    • Output: WeatherInfo
      (temp, conditions, advisory)"]

    D -->|"✅ attractions_search"| E
    D -->|"❌ error"| ERR

    E["🗺️ find_attractions
    ─────────────────
    • Discover local attractions
      matching trip preferences
    • Output: List of Attraction
      (name, category, rating, cost)"]

    E -->|"✅ select_options"| F

    F["🎯 select_best_options
    ─────────────────
    • Score flights: price + stop penalty
    • Score hotels: price + rating + distance
    • Pick lowest-score winner each
    • Output: selected_flight, selected_hotel"]

    F -->|"✅ create_itinerary"| G

    G["📅 create_itinerary
    ─────────────────
    • Build day-by-day DayPlan list
    • Assign attractions per day
    • Include meals & free time
    • Output: List of DayPlan"]

    G -->|"✅ calculate_budget"| H

    H["💰 calculate_budget
    ─────────────────
    • Sum: flights + hotel + attractions
      + meals + transport
    • Compute cost_breakdown dict
    • Output: total_cost, cost_breakdown"]

    H -->|"✅ format_plan"| I

    I["📄 format_final_plan
    ─────────────────
    • Render full markdown report
    • Sections: summary, flights,
      hotel, itinerary, budget
    • Output: final_plan string"]

    I --> DONE(["✅ END\nComplete Travel Plan"])

    ERR["⚠️ handle_error
    ─────────────────
    • Log & surface error message
    • Set user-friendly final_plan
    • Output: error state"]

    ERR --> DONE

    style START fill:#4CAF50,color:#fff
    style DONE  fill:#4CAF50,color:#fff
    style ERR   fill:#f44336,color:#fff
    style A     fill:#2196F3,color:#fff
    style B     fill:#03A9F4,color:#fff
    style C     fill:#00BCD4,color:#fff
    style D     fill:#009688,color:#fff
    style E     fill:#8BC34A,color:#fff
    style F     fill:#FF9800,color:#fff
    style G     fill:#FF5722,color:#fff
    style H     fill:#9C27B0,color:#fff
    style I     fill:#607D8B,color:#fff
```

---

### State Flow

```mermaid
flowchart LR
    subgraph STATE [TravelPlannerState — shared across all nodes]
        direction TB
        S1["user_request: str"]
        S2["travel_request: TravelRequest"]
        S3["flight_options: List[FlightOption]"]
        S4["hotel_options: List[HotelOption]"]
        S5["weather_info: WeatherInfo"]
        S6["attractions: List[Attraction]"]
        S7["selected_flight / selected_hotel"]
        S8["itinerary: List[DayPlan]"]
        S9["total_cost / cost_breakdown"]
        S10["final_plan: str"]
        S11["planning_stage / errors / completed_steps"]
    end

    N1[process_input] --> S2
    N2[search_flights] --> S3
    N3[search_hotels] --> S4
    N4[check_weather] --> S5
    N5[find_attractions] --> S6
    N6[select_options] --> S7
    N7[create_itinerary] --> S8
    N8[calculate_budget] --> S9
    N9[format_plan] --> S10
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Travel-planer-agent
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

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

> Without an API key the agent falls back to regex-based input parsing — flights, hotels, and itinerary still generate from mock data.

### 5a. Run the Streamlit UI

```bash
streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 5b. Run via CLI

```bash
# Uses built-in demo request
python main.py

# Pass your own request
python main.py "Plan a 5-day trip to Tokyo for 2 people with a $4000 budget departing from London"
```

---

## Example Input

```
I want to plan a romantic trip to Paris for 3 people from June 15-22, 2024.
Our budget is $3000. We love museums, local cuisine, and historic sites.
We're departing from New York.
```

---

## Module Details

| Module | Description |
|---|---|
| `graph.py` | Builds the `StateGraph` — registers all nodes and conditional edges |
| `state.py` | `TravelPlannerState` TypedDict — shared state flowing through every node |
| `models.py` | Domain dataclasses: `TravelRequest`, `FlightOption`, `HotelOption`, `WeatherInfo`, `Attraction`, `DayPlan` |
| `routing.py` | Reads `planning_stage` from state and returns the next node key; short-circuits to `error` if errors exist |
| `nodes/input_processor.py` | GPT-4o parses free-text → structured `TravelRequest`; regex fallback if LLM unavailable |
| `nodes/search.py` | Mock flight & hotel search with budget filtering |
| `nodes/discovery.py` | Mock weather lookup and attractions list |
| `nodes/planning.py` | Selects best flight/hotel by scoring, builds itinerary, computes budget |
| `nodes/formatter.py` | Renders the final plan as a clean markdown string |
| `nodes/error_handler.py` | Collects errors and sets a user-friendly error message in state |
| `utils/utils_functions.py` | `get_llm()` factory returning `ChatOpenAI(gpt-4o)`; regex date/destination extractor |

---

## Dependencies

| Package | Purpose |
|---|---|
| `langgraph` | Agent graph orchestration |
| `langchain` | Core LLM abstractions |
| `langchain-openai` | OpenAI chat model integration |
| `langchain-community` | Community integrations |
| `openai` | OpenAI API client |
| `pydantic` | Data validation |
| `python-dotenv` | `.env` file loading |
| `streamlit` | Web UI |

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Recommended | GPT-4o for NL parsing. Falls back to regex if not set. |

---

## Roadmap

- [ ] Replace mock flight/hotel search with real APIs (Amadeus, Booking.com)
- [ ] Add real weather API integration (OpenWeatherMap)
- [ ] Add real attractions API (Google Places, Foursquare)
- [ ] Export final plan as PDF
- [ ] Multi-trip comparison mode
- [ ] Add unit tests for nodes and routing logic
