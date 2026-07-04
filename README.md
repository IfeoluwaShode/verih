# VERIH

VERIH is a research-backed **health** Q&A app in two parts:

- `backend/`: FastAPI RAG API (OpenAlex discovery + PMC/PubMed retrieval + chunking + vector search + Gemini answer generation)
- `frontend/`: Expo React Native client for asking health questions and rendering answers with citations

> **Medical disclaimer:** VERIH summarises published research for educational purposes only. It is **not** medical advice and not a substitute for a qualified healthcare professional.

## How the app works

```text
Frontend sends POST /ask  { "question": "Is raw milk good?" }
        ↓
FastAPI validates request with QuestionRequest
        ↓
fetch_and_chunk_papers(question)
  → OpenAlex returns up to 15 relevant candidate papers (discovery + ranking)
  → pmid / pmcid are read directly off each OpenAlex work (no title matching)
  → Per candidate, full text is fetched CONCURRENTLY (richest first):
        1. PMC BioC full text (abstract + conclusion)   → source "PMC"
        2. OpenAlex publisher PDF (PyPDFLoader)          → source "OpenAlex"
     Bounded by MAX_FULLTEXT_PAPERS (5) and FETCH_TIME_BUDGET_S (35s).
  → Abstract floor for any paper without full text:
        PubMed EFetch abstract → else OpenAlex inverted-index abstract
  → Text is split into 500-char chunks (PDF chunks pass is_useful_chunk)
  → Chunks are tagged with paper_title + source + year metadata
        ↓
build_answer(question, chunks)
  → Chroma embeds chunks
  → over-retrieves, then caps chunks-per-paper for source diversity
  → Context is assembled from the selected chunks
  → Prompt is sent to Gemini (health-focused, grounded, allows "evidence is mixed")
  → Gemini returns a grounded, concise paragraph (~4-8 sentences)
        ↓
API returns: { "answer": "...", "sources": ["Paper A (2021)", "Paper B (2019)"] }
        ↓
Frontend displays synthesis + citations + medical disclaimer
```

### Tunable knobs (top of `backend/main.py`)

- `NUM_CANDIDATES` (15) — OpenAlex discovery pool size
- `MAX_FULLTEXT_PAPERS` (5) — stop after this many successful full-text fetches
- `FETCH_TIME_BUDGET_S` (35) — wall-clock cap on the full-text phase
- `MAX_CONCURRENCY` (6) — parallel fetch workers
- `MAX_CHUNKS_PER_PAPER` (2) / `ANSWER_CHUNKS` (5) — answer diversity controls

## Project structure

```text
verih/
├─ backend/
│  ├─ main.py
├─ frontend/
│  ├─ app/
│  │  ├─ _layout.tsx
│  │  ├─ index.tsx
│  └─ package.json
└─ .env
```

## Environment variables

Current root `.env` supports backend execution:

- `GEMINI_API_KEY` (required by backend)
- `OPEN_ALEX_API_KEY` (to get higher rate limits from OpenAlex)
- `NBCI_API_KEY` (optional NCBI key — lifts the NCBI limit from 3 to 10 req/sec for PubMed/PMC calls)
- `ALLOWED_ORIGINS` (CORS allowlist for backend)
- `LOG_LEVEL` (optional backend log level)

Frontend expects:

- `EXPO_PUBLIC_API_URL` (base URL for backend API)

### Recommended setup
- Do not commit any `.env` files.

## Run the project

### 1) Start backend (FastAPI)

From `backend/`:

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

### 2) Start frontend (Expo)

From `frontend/`:

```bash
npm install
npm run start
```

Set `frontend/.env`:

```bash
EXPO_PUBLIC_API_URL=http://localhost:8000
```

`localhost` works for local development on the same machine.  
If you test from a physical device or deploy the app, replace it with a reachable public URL (for example, your ngrok tunnel domain).

Then run on your target platform:

- `npm run android`
- `npm run ios`
- `npm run web`

## API contract

### `POST /ask`

Request body:

```json
{ "question": "Does coffee improve memory?" }
```

Response body:

```json
{
  "answer": "Across the retrieved studies, moderate caffeine intake is associated with modest short-term memory improvements, though the evidence is mixed and effect sizes are small. Some trials report no significant benefit, so findings should be interpreted with caution.",
  "sources": ["Paper title A (2021)", "Paper title B (2019)"]
}
```

## Notes

- CORS is locked to `ALLOWED_ORIGINS`; avoid `*`.
- `paper_cache/` is used by backend to avoid re-downloading PDFs. Cache is limited to 500 MB (oldest files deleted when exceeded).
- `EXPO_PUBLIC_API_URL=http://localhost:8000` is local-only; use an ngrok/public backend URL when testing outside your local machine.

##Pictures
<img width="838" height="929" alt="verih" src="https://github.com/user-attachments/assets/f0abb2f4-ef1d-452b-94d7-28130cf33102" />
