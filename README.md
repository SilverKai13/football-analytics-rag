# Football Analytics RAG Assistant

A production-grade Retrieval-Augmented Generation (RAG) system for football analytics, powered by **Claude** (Anthropic) and **ChromaDB**. Ask natural language questions about match data, player performance, xT/xG metrics, and tactical patterns — and get analyst-quality answers grounded in real structured data.

Built by [Hrishikesh Handique](https://github.com/SilverKai13) — AI/ML Engineer specialising in sports analytics and production ML systems.

---

## Demo

**Sample questions the system answers:**

> *"Which player had the highest xT across all matches?"*
> → Retrieves season profiles + match performances, compares xT totals, ranks players with evidence.

> *"How did Erling Haaland perform against Liverpool at Anfield?"*
> → Pulls the specific match chunk, surfaces his restricted stats (2 shots, 0 goals, 5.2 rating), explains why.

> *"Compare Arsenal's pressing intensity against City and Liverpool."*
> → Retrieves tactical analysis chunks from both matches, compares PPDA values, draws tactical conclusions.

> *"Who are the top 3 players by xG this season?"*
> → Aggregates across season profile chunks, returns a ranked list with match context.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  Streamlit UI  (app/streamlit_app.py)                   │
│  · Chat interface with source attribution               │
│  · Sample questions sidebar                             │
│  · Re-ingest button                                     │
└────────────────────────┬────────────────────────────────┘
                         │ HTTP (httpx)
                         ▼
┌─────────────────────────────────────────────────────────┐
│  FastAPI Backend  (src/api/main.py)                     │
│  · POST /chat     — main Q&A endpoint                   │
│  · POST /ingest   — rebuild vector store                │
│  · GET  /health   — liveness check                      │
│  · GET  /stats    — knowledge base stats                │
│  · DELETE /session/{id} — reset conversation            │
└────────────────────────┬────────────────────────────────┘
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
┌──────────────────┐         ┌──────────────────────┐
│  RAG Chain       │         │  ChromaDB            │
│  (src/rag/)      │         │  (local persistence) │
│                  │◄────────│                      │
│  · Question      │ top-k   │  · Match summaries   │
│    condensation  │ chunks  │  · Tactical analysis │
│  · Prompt build  │         │  · Player per-match  │
│  · Claude API    │         │  · Season profiles   │
│  · Conv. memory  │         │                      │
└──────────────────┘         └──────────┬───────────┘
                                        │ embeddings
                                        ▼
                             ┌──────────────────────┐
                             │  sentence-transformers│
                             │  all-MiniLM-L6-v2    │
                             │  (runs locally, free) │
                             └──────────────────────┘
```

### Key design decisions

| Decision | Rationale |
|---|---|
| **Local embeddings** (sentence-transformers) | No API cost per query; fast offline embedding |
| **ChromaDB** (persistent, local) | Zero-infrastructure setup; cosine similarity; filterable metadata |
| **Claude Haiku** (default) | Low latency, low cost for Q&A; swappable to Sonnet/Opus via env var |
| **Rich chunk types** | 4 chunk types (match_summary, tactical, player_performance, season_profile) give the retriever precise granularity |
| **Conversation memory** | Last 4 turns kept; question condensation turns follow-ups into standalone queries |
| **FastAPI + Streamlit** | Clean separation between backend logic and UI; API is independently testable |

---

## Project Structure

```
football-analytics-rag/
├── data/
│   ├── matches/           # 8 Premier League match reports (JSON)
│   └── players/           # Player season profiles + scouting notes
├── src/
│   ├── ingestion/
│   │   ├── loader.py      # Load JSON data files
│   │   └── chunker.py     # Convert raw data → retrieval-optimised text chunks
│   ├── embeddings/
│   │   └── vectorstore.py # ChromaDB setup, upsert, similarity search
│   ├── rag/
│   │   ├── prompts.py     # System prompt + question condensation prompt
│   │   ├── retriever.py   # Retrieval + context formatting
│   │   └── chain.py       # RAG chain with conversation memory
│   └── api/
│       ├── main.py        # FastAPI application
│       └── models.py      # Pydantic request/response models
├── app/
│   └── streamlit_app.py   # Chat UI
├── scripts/
│   ├── ingest_data.py     # One-shot ingestion script
│   └── test_queries.py    # End-to-end test suite
├── Dockerfile.api
├── Dockerfile.app
├── docker-compose.yml
└── requirements.txt
```

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/SilverKai13/football-analytics-rag.git
cd football-analytics-rag
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

Get a free API key at [console.anthropic.com](https://console.anthropic.com).

### 3. Ingest the data

```bash
python scripts/ingest_data.py
```

This embeds all match reports and player profiles into ChromaDB locally (~5 seconds).

### 4. Start the API server

```bash
uvicorn src.api.main:app --reload
```

API docs available at [http://localhost:8000/docs](http://localhost:8000/docs).

### 5. Start the Streamlit UI

```bash
streamlit run app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Docker (full stack)

```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env

docker-compose up --build
```

- Streamlit UI → [http://localhost:8501](http://localhost:8501)
- FastAPI → [http://localhost:8000/docs](http://localhost:8000/docs)

---

## API Reference

### `POST /chat`

```json
{
  "message": "Which player had the highest xT this season?",
  "session_id": "my_session"
}
```

Response:
```json
{
  "answer": "Based on the season profile data...",
  "sources": [
    {
      "text": "PLAYER SEASON PROFILE...",
      "chunk_type": "season_profile",
      "player_name": "Mohamed Salah",
      "distance": 0.142
    }
  ],
  "standalone_query": "Which player had the highest xT this season?",
  "session_id": "my_session"
}
```

### `POST /ingest`
Rebuilds the vector store from `data/`. Useful after adding new match data.

### `GET /stats`
Returns vector store stats: total chunks, embedding model, persist directory.

### `DELETE /session/{session_id}`
Clears the conversation history for a session.

---

## Data Schema

Each match file (`data/matches/match_XXX.json`) contains:
- Match metadata (date, competition, venue, score)
- Narrative match summary and tactical analysis
- Key moments (goals, red cards, saves)
- Team-level statistics (possession, xG, shots, PPDA, press sequences)
- Per-player performances (xG, xA, **xT**, passes, dribbles, sprint distance, rating)

Player profiles (`data/players/player_profiles.json`) contain:
- Season aggregates (goals, assists, xG, xA, xT total, avg xT per game)
- Scouting notes and key strengths
- Physical and biographical attributes

### Adding Your Own Data

1. Add match files to `data/matches/` following the existing JSON schema
2. Add player profiles to `data/players/player_profiles.json`
3. Run `python scripts/ingest_data.py --reset` to rebuild the vector store

---

## Configuration

All tuneable parameters via `.env`:

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | required | Your Anthropic API key |
| `CLAUDE_MODEL` | `claude-haiku-4-5-20251001` | LLM model (swap to Sonnet/Opus for richer answers) |
| `MAX_TOKENS` | `1024` | Max response tokens |
| `TEMPERATURE` | `0.3` | LLM temperature (lower = more factual) |
| `TOP_K_CHUNKS` | `6` | Number of chunks retrieved per query |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers embedding model |
| `API_BASE_URL` | `http://localhost:8000` | API URL for Streamlit to connect to |

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Claude Haiku (Anthropic) |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB (local persistent) |
| Backend API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Containerisation | Docker + Docker Compose |
| Language | Python 3.11 |

---

## Extending This Project

- **Add more leagues/seasons**: Drop new JSON files into `data/matches/` and re-ingest
- **Swap to Sonnet/Opus**: Change `CLAUDE_MODEL` in `.env` for deeper analysis
- **Connect to live data**: Replace the JSON loader with a StatsBomb, Opta, or Wyscout API client
- **Add a PostgreSQL store**: Persist chat history across server restarts
- **Deploy to cloud**: The Docker setup is ready for Railway, Render, or AWS ECS

---

## About

This project demonstrates end-to-end production RAG system design:
- **Custom chunking strategy** optimised for sports data retrieval
- **Rich metadata filtering** for precise retrieval by team, player, or match
- **Multi-turn conversation** with automatic question condensation
- **Source attribution** so every answer is traceable to its data
- **Clean separation** between ingestion, retrieval, LLM, API, and UI layers

Part of the PPA Intelligence portfolio — sports AI systems for professional football.

---

*Built with the Anthropic Claude API · ChromaDB · sentence-transformers*
