# Football Analytics RAG Assistant

A RAG system for football analytics built with Claude (Anthropic) and ChromaDB. Ask natural language questions about match data, player performance, xT/xG metrics, and tactical patterns.

Built by [Hrishikesh Handique](https://github.com/SilverKai13) — AI/ML Engineer focusing on sports analytics and production ML systems.

---

## What it does

You can ask questions like:

- *"Which player had the highest xT across all matches?"* — compares season profiles and match performances, ranks players with evidence
- *"How did Erling Haaland perform against Liverpool at Anfield?"* — pulls the specific match, surfaces his stats (2 shots, 0 goals, 5.2 rating)
- *"Compare Arsenal's pressing intensity against City and Liverpool."* — retrieves tactical chunks from both matches, compares PPDA values
- *"Who are the top 3 players by xG this season?"* — aggregates across season profiles and returns a ranked list with context

---

## How it's structured

The flow is straightforward: query comes in through Streamlit → hits a FastAPI backend → retrieves relevant chunks from ChromaDB → Claude generates an answer grounded in that data.

```
User Query → Streamlit UI → FastAPI → RAG Chain → Claude API
                                    ↓
                                ChromaDB (local)
                                    ↓
                            sentence-transformers embeddings
```

A few decisions worth explaining:

- **Local embeddings** (`all-MiniLM-L6-v2`) — no API cost per query, works offline
- **ChromaDB** — zero infrastructure needed, cosine similarity, filterable metadata
- **Claude Haiku by default** — fast and cheap for Q&A; swap to Sonnet/Opus via env var
- **4 chunk types** — `match_summary`, `tactical`, `player_performance`, `season_profile` — gives the retriever more precision
- **Conversation memory** — keeps the last 4 turns; question condensation rewrites follow-ups as standalone queries

---

## Project layout

```
football-analytics-rag/
├── data/
│   ├── matches/           # 8 Premier League match reports (JSON)
│   └── players/           # Player season profiles + scouting notes
├── src/
│   ├── ingestion/
│   │   ├── loader.py      # Loads JSON data files
│   │   └── chunker.py     # Converts raw data into retrieval-optimised chunks
│   ├── embeddings/
│   │   └── vectorstore.py # ChromaDB setup, upsert, similarity search
│   ├── rag/
│   │   ├── prompts.py     # System prompt + question condensation prompt
│   │   ├── retriever.py   # Retrieval + context formatting
│   │   └── chain.py       # RAG chain with conversation memory
│   └── api/
│       ├── main.py        # FastAPI app
│       └── models.py      # Pydantic models
├── app/
│   └── streamlit_app.py   # Chat UI
├── scripts/
│   ├── ingest_data.py     # One-shot ingestion
│   └── test_queries.py    # End-to-end tests
├── Dockerfile.api
├── Dockerfile.app
├── docker-compose.yml
└── requirements.txt
```

---

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/SilverKai13/football-analytics-rag.git
cd football-analytics-rag
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env
```

Get one at [console.anthropic.com](https://console.anthropic.com).

### 3. Ingest the data

```bash
python scripts/ingest_data.py
```

Embeds all match reports and player profiles into ChromaDB locally (~5 seconds).

### 4. Start the backend

```bash
uvicorn src.api.main:app --reload
```

API docs at [http://localhost:8000/docs](http://localhost:8000/docs).

### 5. Start the UI

```bash
streamlit run app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Docker

```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY

docker-compose up --build
```

- Streamlit → [http://localhost:8501](http://localhost:8501)
- FastAPI → [http://localhost:8000/docs](http://localhost:8000/docs)

---

## API

### `POST /chat`

```json
{
  "message": "Which player had the highest xT this season?",
  "session_id": "my_session"
}
```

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
Rebuilds the vector store from `data/`. Run this after adding new match data.

### `GET /stats`
Returns vector store stats: total chunks, embedding model, persist directory.

### `DELETE /session/{session_id}`
Clears conversation history for a session.

---

## Data schema

Each match file in `data/matches/` contains:
- Match metadata (date, competition, venue, score)
- Narrative summary and tactical analysis
- Key moments (goals, red cards, saves)
- Team stats (possession, xG, shots, PPDA, press sequences)
- Per-player stats (xG, xA, xT, passes, dribbles, sprint distance, rating)

Player profiles in `data/players/player_profiles.json` contain:
- Season aggregates (goals, assists, xG, xA, xT total, avg xT per game)
- Scouting notes and key strengths
- Physical and biographical attributes

### Adding your own data

1. Drop match files into `data/matches/` following the existing JSON schema
2. Add player profiles to `data/players/player_profiles.json`
3. Re-run `python scripts/ingest_data.py --reset`

---

## Configuration

All tuneable via `.env`:

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | required | Your Anthropic API key |
| `CLAUDE_MODEL` | `claude-haiku-4-5-20251001` | Swap to Sonnet/Opus for richer answers |
| `MAX_TOKENS` | `1024` | Max response tokens |
| `TEMPERATURE` | `0.3` | Lower = more factual |
| `TOP_K_CHUNKS` | `6` | Chunks retrieved per query |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `API_BASE_URL` | `http://localhost:8000` | API URL for the Streamlit frontend |

---

## Stack

- **LLM** — Claude Haiku (Anthropic)
- **Embeddings** — sentence-transformers (`all-MiniLM-L6-v2`)
- **Vector store** — ChromaDB (local persistent)
- **Backend** — FastAPI + Uvicorn
- **Frontend** — Streamlit
- **Containers** — Docker + Docker Compose
- **Language** — Python 3.11

---

## Where to take it next

- **More leagues/seasons** — drop JSON files into `data/matches/` and re-ingest
- **Better answers** — switch `CLAUDE_MODEL` to Sonnet or Opus
- **Live data** — replace the JSON loader with a StatsBomb, Opta, or Wyscout client
- **Persistent chat history** — add a PostgreSQL store
- **Cloud deployment** — the Docker setup works as-is on Railway, Render, or AWS ECS

---

*Built with the Anthropic Claude API · ChromaDB · sentence-transformers*
