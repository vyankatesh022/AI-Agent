# AI Agent API (`ai-agent-api`)

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-14%2B-336791.svg)](https://www.postgresql.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-orange.svg)](https://github.com/langchain-ai/langgraph)
[![FAISS](https://img.shields.io/badge/FAISS-CPU_1.9%2B-0467DF.svg)](https://github.com/facebookresearch/faiss)
[![Tests](https://img.shields.io/badge/tests-41%20collected-blue.svg)](tests/)

Multi-tenant AI Agent backend and embedded web UI built with Python, FastAPI, PostgreSQL, and LangGraph. Features two-stage hybrid RAG (FAISS + PostgreSQL FTS with RRF and optional cross-encoder reranking), a bounded 12-node Agentic RAG workflow, multi-model LLM execution (Google Gemini & OpenAI), multimodal image input, multilingual voice interaction (STT & TTS), and deterministic defense-in-depth security controls.

---

## Table of Contents

- [Key Features](#key-features)
- [Architecture](#architecture)
- [Setup & Running](#setup--running)
- [Configuration](#configuration)
- [Web Interface](#web-interface)
- [API Reference](#api-reference)
- [RAG Evaluation](#rag-evaluation)
- [Security Controls](#security-controls)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)

---

## Key Features

- **Multi-Model LLMs**: Dynamic per-request selection across **Google Gemini** (`gemini-2.0-flash`, `gemini-1.5-flash`, `gemini-1.5-pro`) and **OpenAI** (`gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo`) via `LLMFactory` (`app/llm/factory.py`) with strict allowlist validation.
- **Multimodal Image Input**: Vision model support (`gpt-4o`, `gpt-4o-mini`, `gemini-2.0-flash`, `gemini-1.5-flash`, `gemini-1.5-pro`) with browser canvas compression and backend MIME allowlist (`image/jpeg`, `image/png`, `image/webp`), magic-byte, size, and dimension validation (`ImageValidator`).
- **Two-Stage Hybrid RAG**: Combines dense FAISS cosine search (`IndexFlatIP`) and sparse PostgreSQL `tsvector` keyword search (`ts_rank_cd`) using **Reciprocal Rank Fusion (RRF)** (default) or weighted linear fusion (0.6/0.4), PostgreSQL ownership/readiness revalidation, and optional CPU cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Bounded Agentic RAG**: Optional 12-node LangGraph workflow (`app/agent/agentic/`) handling query analysis, rewriting, decomposition, routing, retrieval, reranking, document grading, refinement, answer generation, grounding evaluation, and answer quality evaluation. Single-pass `RAGPipeline` remains available via `AGENTIC_RAG_ENABLED=false` or `"agentic_rag": false`.
- **Citation Verification**: Labels retrieved chunks `[S1]`, `[S2]`, ... and strips hallucinated tags via `CitationValidator` (`app/rag/citations.py`).
- **Multilingual Voice (STT & TTS)**: Configurable Speech-to-Text (`browser`, `openai`, optional local `faster-whisper`) and Text-to-Speech (`browser`, `openai`, optional local `pyttsx3`) across `auto`, `en`, `hi`, `mr`, `es`, `fr`, `de`, and `ja`, with magic-byte validation, ephemeral temp files, and Markdown normalization.
- **Conversations & Memory**: Auto-generated concise titles on the first exchange (for placeholder titles like `New Chat`), conversation deletion with cascade, and bounded SQL-isolated conversation memory (`MAX_CONVERSATION_MESSAGES`, `MAX_CONTEXT_TOKENS`).
- **Deterministic Tooling & Safety**: Read-only `SafeDatabaseTool` bounded by `ToolPolicyEnforcer`, `PromptGuard` injection blocking, sliding-window rate limiting, and structured log scrubbing (`SensitiveDataScrubber`).
- **Embedded Web GUI**: Zero-build Vanilla HTML5/CSS3/ES-module client mounted at `/ui/`.

---

## Architecture

### API Gateway & Middleware

```mermaid
flowchart TD
    Client["Client (Web GUI / REST)"] --> Gateway["FastAPI Gateway"]

    subgraph Middlewares["Middleware Stack (Execution Order)"]
        Gateway --> M1["RequestSizeLimitMiddleware (15MB; audio: MAX_AUDIO_SIZE_MB + 2MB)"]
        M1 --> M2["SecurityHeadersMiddleware (CSP, nosniff, DENY, Permissions-Policy)"]
        M2 --> M3["ObservabilityMiddleware (X-Request-ID, X-Response-Time-MS)"]
        M3 --> M4["CORSMiddleware (Allowlist)"]
    end

    subgraph Routers["API Routers"]
        M4 --> R1["/auth"]
        M4 --> R2["/conversations"]
        M4 --> R3["/agent"]
        M4 --> R4["/documents"]
        M4 --> R5["/speech"]
        M4 --> R6["/ui (Static Web GUI)"]
        M4 --> R7["/health & /ready"]
    end
```

### Standard LangGraph Agent (`app/agent/graph.py`)

```mermaid
flowchart TD
    Start([START]) --> Load["load_context"]
    Load --> Classify["classify_intent"]
    Classify -->|general_chat| LLM["normal_llm"]
    Classify -->|database_query| Tool["execute_tool (SafeDatabaseTool)"]
    Classify -->|document_search| RAG["rag_node (Agentic or Standard RAG)"]
    Tool --> Synth["synthesize_tool_response"]
    LLM --> End([END])
    Synth --> End
    RAG --> End
```

### Two-Stage Retrieval & Agentic RAG (`app/agent/agentic/`)

```mermaid
flowchart TD
    Start([START]) --> Analyze["1. Query Analyzer"]
    Analyze -->|ambiguous| Final["12. Final Response"]
    Analyze -->|clear| Rewrite["2. Query Rewriter"]
    Rewrite -->|complex| Decompose["3. Query Decomposer"]
    Rewrite -->|simple| Router["4. Retrieval Router"]
    Decompose --> Router
    Router --> Retrieve["5. Hybrid Retriever (FAISS + PG FTS + RRF)"]
    Retrieve --> Rerank["6. Reranker (Cross-Encoder / Mock)"]
    Rerank --> Grade["7. Document Grader"]
    Grade -->|sufficient| Generate["9. Answer Generator"]
    Grade -->|"insufficient (budget left)"| Refine["8. Retrieval Refinement"]
    Refine --> Retrieve
    Grade -->|exhausted| Final
    Generate --> Ground["10. Grounding Evaluator"]
    Ground -->|grounded| AnsEval["11. Answer Evaluator"]
    Ground -->|"unsupported (retries left)"| Generate
    Ground -->|exhausted| Final
    AnsEval -->|complete| Final
    AnsEval -->|"incomplete (budget left)"| Refine
    Final --> End([END])
```

Every retrieved chunk is revalidated against PostgreSQL (`documents.user_id == current_user.id` and `documents.status = 'ready'`) before reranking or generation (`app/retrieval/ownership.py`). Cross-encoder reranking runs off the event loop via `asyncio.to_thread` with timeout enforcement and automatic fallback to Stage 1 ranking.

---

## Setup & Running

### Prerequisites

- **Python** `3.10+`
- **PostgreSQL** `14+`
- At least one API key for **Google Gemini** or **OpenAI**

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
```

Optional local offline speech engines (not required for browser or OpenAI speech modes):

```bash
pip install faster-whisper   # Offline CPU STT
pip install pyttsx3          # Offline TTS
```

### Database & Environment

```bash
createdb -h localhost -p 5432 -U postgres ai_agent
cp .env.example .env
```

Edit `.env` to set at least `SECRET_KEY` (≥ 32 chars; generate with `openssl rand -hex 32`), `DATABASE_URL`, and `GOOGLE_API_KEY` and/or `OPENAI_API_KEY`. See `.env.example` for all supported variables.

### Run Server

Database tables are initialized automatically on startup:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Web UI**: `http://localhost:8000/ui/` (root `/` redirects here)
- **Swagger / ReDoc**: `http://localhost:8000/docs`, `http://localhost:8000/redoc`
- **Probes**: `http://localhost:8000/health`, `http://localhost:8000/ready`

---

## Configuration

All settings are validated via Pydantic Settings in `app/config.py`.

| Group | Variable | Default | Description |
|---|---|---|---|
| **Core** | `APP_NAME` | `AI Agent API` | Service name |
| | `APP_VERSION` | `0.6.0` | Service version |
| | `ENVIRONMENT` | `development` | `development`, `staging`, or `production` |
| | `SECRET_KEY` | *Required* | JWT signing key (≥ 32 chars) |
| | `DATABASE_URL` | *Required* | PostgreSQL URL (`postgresql+psycopg://...`) |
| | `ACCESS_TOKEN_EXPIRE_MINUTES` | `1440` | JWT lifetime in minutes |
| | `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL` |
| **LLM** | `LLM_PROVIDER` | `gemini` | Default provider (`gemini` or `openai`) |
| | `GOOGLE_API_KEY` / `OPENAI_API_KEY` | `None` | Provider API keys |
| | `GEMINI_MODEL` | `gemini-2.0-flash` | Default Gemini model |
| | `OPENAI_MODEL` | `gpt-4o-mini` | Default OpenAI model |
| | `LLM_TIMEOUT_SECONDS` / `LLM_MAX_RETRIES` | `30` / `2` | API timeout (1–300s) and retry count (0–5) |
| **Documents & Embeddings** | `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `gemini` / `gemini-embedding-2` | Embedding provider and model |
| | `DOCUMENT_STORAGE_PATH` / `FAISS_INDEX_PATH` | `data/documents` / `data/indexes` | Raw PDF and per-user FAISS storage roots |
| | `MAX_DOCUMENT_SIZE_MB` | `10` | Max PDF upload size (MB) |
| | `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `500` / `50` | Text chunking size and overlap (chars) |
| **Retrieval & Reranking** | `VECTOR_TOP_K` / `KEYWORD_TOP_K` / `RAG_TOP_K` | `4` / `4` / `4` | Standard hybrid candidate and final counts |
| | `VECTOR_RETRIEVAL_WEIGHT` / `KEYWORD_RETRIEVAL_WEIGHT` | `0.6` / `0.4` | Weights for `weighted` fusion |
| | `RETRIEVAL_CANDIDATE_K` | `20` | Stage 1 candidate depth per retriever |
| | `RETRIEVAL_FUSION_STRATEGY` / `RRF_K` | `rrf` / `60` | Fusion strategy (`rrf` or `weighted`) and RRF `k` |
| | `MAX_RAG_CONTEXT_CHARS` | `8000` | Character budget for assembled context |
| | `RERANKER_ENABLED` / `RERANKER_PROVIDER` | `true` / `cross_encoder` | `cross_encoder`, `mock`, or `none` |
| | `RERANKER_MODEL` / `RERANKER_DEVICE` | `cross-encoder/ms-marco-MiniLM-L-6-v2` / `cpu` | Reranker model ID and device (`cpu`, `cuda`, `mps`) |
| | `RERANKER_BATCH_SIZE` / `RERANKER_TOP_K` | `16` / `5` | Inference batch size and top retained chunks |
| | `RERANKER_TIMEOUT_SECONDS` | `15.0` | Timeout before Stage 1 fallback |
| | `RERANKER_MIN_RELEVANCE_SCORE` | `None` | Optional threshold override |
| | `RERANKER_FALLBACK_ON_ERROR` | `true` | Fall back to hybrid order on error/timeout |
| **Agentic RAG** | `AGENTIC_RAG_ENABLED` | `true` | Enable Agentic RAG workflow by default |
| | `MAX_RETRIEVAL_ITERATIONS` | `3` | Max retrieval/refinement passes |
| | `MAX_ANSWER_RETRIES` | `2` | Max generation retries on grounding failure |
| | `MAX_SUBQUERIES` | `3` | Max decomposed subqueries |
| | `RAG_EXECUTION_TIMEOUT_SECONDS` | `120.0` | End-to-end workflow timeout |
| | `MIN_GROUNDING_SCORE` | `0.5` | Minimum grounding score for acceptance |
| **Memory** | `MAX_CONVERSATION_MESSAGES` / `MAX_CONTEXT_TOKENS` | `10` / `4000` | Recent turns and char/token history budget |
| **Security & Limits** | `RATE_LIMIT_ENABLED` | `true` | Master rate-limit switch |
| | `RATE_LIMIT_LOGIN_PER_MINUTE` / `REGISTER` | `5` / `3` | Per-IP auth limits |
| | `RATE_LIMIT_AGENT_PER_MINUTE` / `UPLOAD` / `DEFAULT` | `20` / `10` / `60` | Per-user/default limits |
| | `MAX_REQUEST_SIZE_MB` / `MAX_MESSAGE_LENGTH` | `15` / `4000` | HTTP payload (MB) and chat message (chars) caps |
| | `MAX_TOOL_CALLS_PER_REQUEST` / `MAX_AGENT_GRAPH_ITERATIONS` | `5` / `10` | Tool loop and LangGraph recursion caps |
| | `CORS_ALLOWED_ORIGINS` | `http://localhost:8000,...` | Comma-separated CORS origin allowlist |
| **Images** | `MAX_IMAGE_SIZE_MB` / `MAX_IMAGE_DIMENSION` | `10` / `4096` | Decoded image size (MB) and pixel bounds |
| | `IMAGE_COMPRESSION_THRESHOLD_MB` / `QUALITY` | `1.0` / `0.82` | Client compression advisory threshold and quality |
| **Speech (STT/TTS)** | `STT_ENABLED` / `TTS_ENABLED` | `true` / `true` | Enable STT/TTS globally |
| | `STT_PROVIDER` / `TTS_PROVIDER` | `browser` / `browser` | `browser`, `openai`, `whisper`/`local`, or `mock` |
| | `STT_MODEL` / `TTS_MODEL` | `gpt-4o-mini-transcribe` / `gpt-4o-mini-tts` | Provider model identifiers |
| | `TTS_DEFAULT_VOICE` / `SPEECH_DEFAULT_LANGUAGE` | `alloy` / `auto` | Default voice and ISO language code |
| | `MAX_AUDIO_SIZE_MB` / `MAX_AUDIO_DURATION_SECONDS` | `25` / `120` | Audio upload size and duration limits |
| | `MAX_TTS_TEXT_LENGTH` / `SPEECH_TIMEOUT_SECONDS` | `4000` / `60` | Max TTS chars and provider timeout |
| | `RATE_LIMIT_STT_PER_MINUTE` / `RATE_LIMIT_TTS_PER_MINUTE` | `10` / `20` | Per-user speech quotas |
| | `TTS_CACHE_ENABLED` / `AUTO_VOICE_RESPONSE` | `false` / `false` | Optional TTS memory cache and auto-read default |
| | `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `cpu` / `int8` | Local `faster-whisper` settings |
| | `SPEECH_FALLBACK_ENABLED` | `true` | Fallback to secondary provider on failure |

---

## Web Interface

Served directly from `frontend/` at `/ui/` with no build step or Node.js dependencies:

- **Auth Views**: `/ui/login.html` and `/ui/register.html` (JWT stored in `localStorage`).
- **Chat & Sidebar**: Multi-turn Markdown chat, auto-generated titles, sidebar history with delete, and header toggle between **Agentic RAG** and **Standard RAG**.
- **Model Picker**: Populated dynamically from `GET /agent/models`.
- **Inline PDF Upload**: Attach and index PDFs directly from the composer (`📎`) with status bar (`#chat-upload-status`).
- **Image Attachment & Compression**: Attach via button, drag-and-drop, or paste; images over `1.0 MB` or `2048px` open a side-by-side optimization dialog (`#image-compression-modal`).
- **Voice & Speech UI**: Mic button with live status bar, timer, waveform, pause/stop/cancel controls, and a settings modal (`#voice-settings-modal`) for provider, language, voice, speed (`0.5x–2.0x`), auto-read, auto-send, Markdown filters (skip code blocks, URLs, `[S1]` tags), and audio file upload. Transcribed text lands in the editable chat box first unless *Auto-send* is enabled.
- **Citation Popovers**: Clickable `[S1]`, `[S2]` badges displaying source filename, page number, score, and excerpt.

---

## API Reference

Protected endpoints require `Authorization: Bearer <token>`. Access to another user's resource returns `404 Not Found` (IDOR protection) and logs `UNAUTHORIZED_ACCESS_ATTEMPT`.

### System Probes

| Method & Path | Auth | Description |
|---|---|---|
| `GET /health` | None | Liveness probe returning `status`, `service`, and `version` |
| `GET /ready` | None | Readiness probe executing `SELECT 1` (`503` if DB unreachable) |

### Authentication (`/auth`)

| Method & Path | Auth | Rate Limit | Body / Response |
|---|---|---|---|
| `POST /auth/register` | None | 3/min per IP | `{email, password}` → `201` `{id, email, created_at}` |
| `POST /auth/login` | None | 5/min per IP | `{email, password}` → `200` `{access_token, token_type}` |
| `GET /auth/me` | Bearer | — | `200` `{id, email, created_at}` |

### Conversations (`/conversations`)

| Method & Path | Auth | Description |
|---|---|---|
| `POST /conversations` | Bearer | Create conversation (`{title}`) → `201` |
| `GET /conversations` | Bearer | List caller's conversations (newest first) |
| `GET /conversations/{conversation_id}` | Bearer | Fetch conversation metadata (`404` if not owned) |
| `GET /conversations/{conversation_id}/messages` | Bearer | List chronological messages |
| `DELETE /conversations/{conversation_id}` | Bearer | Delete conversation and cascade-delete messages |

### AI Agent (`/agent`)

| Method & Path | Auth | Rate Limit | Description |
|---|---|---|---|
| `GET /agent/models` | None | — | List approved providers, models, and `vision_models` |
| `POST /agent/chat` | Bearer | 20/min per user | Run LangGraph agent with text and/or base64 image data URL |

`POST /agent/chat` request (at least one of `message` or `image` is required):

```json
{
  "conversation_id": "e9b25164-94c3-4d6c-bb9a-32fae0a29482",
  "message": "What is shown in this diagram?",
  "image": "data:image/jpeg;base64,...",
  "provider": "gemini",
  "model": "gemini-2.0-flash",
  "agentic_rag": true
}
```

Response includes `conversation_id`, `conversation_title` (set when auto-generated on the first exchange), `message`, `role`, `intent`, `provider`, `model`, `citations`, `sources`, and optional RAG metadata (`retrieval_strategy`, `retrieved_candidate_count`, `reranked_candidate_count`, `retrieval_iterations`, `grounding_status`, `relevance_scores`, `execution_duration_ms`, `execution_status`, `status_steps`).

### Documents & RAG (`/documents`)

| Method & Path | Auth | Rate Limit | Description |
|---|---|---|---|
| `POST /documents/upload` | Bearer | 10/min per user | Multipart PDF upload (`file`, max `MAX_DOCUMENT_SIZE_MB`) → `201` |
| `GET /documents` | Bearer | — | List caller's documents (`{documents, total}`) |
| `GET /documents/{document_id}` | Bearer | — | Fetch single document metadata |
| `DELETE /documents/{document_id}` | Bearer | — | Purge file, DB chunks, and FAISS index entry |
| `POST /documents/query` | Bearer | 20/min per user | Direct grounded RAG query |

`POST /documents/query` request (`top_k`, `provider`, `model`, `agentic_rag`, `rerank`, and `fusion_strategy` are optional):

```json
{
  "query": "What are the retention terms for inactive accounts?",
  "top_k": 4,
  "provider": "gemini",
  "model": "gemini-2.0-flash",
  "agentic_rag": true,
  "rerank": true,
  "fusion_strategy": "rrf"
}
```

### Speech (`/speech`)

All `/speech` endpoints require Bearer auth. Supported providers: STT (`browser`, `openai`, optional local `whisper`), TTS (`browser`, `openai` with voices `alloy`, `ash`, `ballad`, `coral`, `echo`, `fable`, `nova`, `onyx`, `sage`, `shimmer`, `verse`, optional local `local`).

| Method & Path | Rate Limit | Description |
|---|---|---|
| `GET /speech/providers` | — | List available STT/TTS providers, modes, and limits |
| `GET /speech/voices` | — | List supported languages and voices matching available providers |
| `POST /speech/transcribe` | 10/min per user | Multipart audio (`file`: WAV/MP3/WebM/M4A/OGG; optional `language`, `provider`, `duration_seconds`) using ephemeral temp storage |
| `POST /speech/synthesize` | 20/min per user | JSON (`text`; optional `provider`, `voice`, `language`, `speed`, `stream`, `normalize_markdown`, `skip_code_blocks`, `skip_urls`, `skip_citations`) returning audio or `StreamingResponse` |

### Quick CLI Example

```bash
# Register, log in, upload a PDF, create a chat, and query
curl -s -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email": "alice@example.com", "password": "Password123!"}'

TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "alice@example.com", "password": "Password123!"}' \
  | grep -o '"access_token":"[^"]*' | cut -d'"' -f4)

curl -s -X POST http://localhost:8000/documents/upload \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@sample-manual.pdf;type=application/pdf"

curl -s -X POST http://localhost:8000/documents/query \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize section 2.1", "top_k": 4}'
```

---

## RAG Evaluation

Deterministic offline evaluation under `app/rag/evaluation/` requires no external LLM API keys:

```bash
# Single configuration benchmark (exit 0 on pass, 1 on regression)
python3 -m app.rag.evaluation

# Compare all 6 configs: vector_only, keyword_only, hybrid_weighted,
# hybrid_rrf, hybrid_rrf_rerank, agentic_rag
python3 -m app.rag.evaluation --compare
```

Measured metrics: **Hit Rate@K** (threshold ≥ 0.75), **Citation Validity** (≥ 0.90), **Grounding Score** (≥ 0.65), plus diagnostic **Recall@K**, **Precision@K**, **MRR**, **NDCG@K**, faithfulness, answer correctness, latency, and token usage. Benchmark numbers are generated dynamically against your local PostgreSQL instance.

---

## Security Controls

Implemented in `app/security/` and `app/observability/`:

- **Auth & Hashing**: `Argon2id` password hashing (`argon2-cffi`) and signed expiring JWTs.
- **Tenant Isolation & IDOR Defense**: Every DB query filters by `user_id == current_user.id`; FAISS indexes live under `data/indexes/{user_id}/`; unauthorized resource access returns `404` and logs `UNAUTHORIZED_ACCESS_ATTEMPT`.
- **Prompt & Tool Safety**: `PromptGuard` intercepts jailbreaks and prompt-disclosure attempts; `SafeDatabaseTool` blocks raw SQL/shell execution and binds `user_id` server-side with `MAX_TOOL_CALLS_PER_REQUEST = 5`.
- **Upload Validation**: PDFs undergo size, `.pdf` extension, MIME, `%PDF-` magic-byte, and `pypdf` checks with UUID filenames and path-traversal guards. Images undergo MIME allowlist, magic-byte, size, and dimension checks and are never persisted as raw base64 (stored as `[Image Attached]`). Audio uses magic-byte validation and ephemeral temp files deleted immediately after transcription; mic access requires explicit user click (`https://` or `http://localhost`).
- **Rate Limiting & Payload Caps**: Memory-bounded sliding-window limiter (`SlidingWindowRateLimiter`, HTTP 429 + `Retry-After`) and `RequestSizeLimitMiddleware` (HTTP 413).
- **Headers & Log Scrubbing**: `SecurityHeadersMiddleware` sets `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy: geolocation=(), microphone=(self), camera=()`. `SensitiveDataScrubber` redacts Bearer tokens, API keys (`sk-...`, `AIza...`), passwords, JWTs, and base64 image data URLs from logs.

---

## Troubleshooting

- **Database connection refused / `/ready` returns 503**: Ensure PostgreSQL is running and `DATABASE_URL` credentials match (`psql -U postgres -d ai_agent`).
- **Missing LLM credentials**: Set `GOOGLE_API_KEY` (when `LLM_PROVIDER=gemini`) or `OPENAI_API_KEY` (when `LLM_PROVIDER=openai`) in `.env`.
- **HTTP 429 rate limit**: Honor `Retry-After`, tune `RATE_LIMIT_*` variables, or set `RATE_LIMIT_ENABLED=false` for local testing.
- **PDF upload rejected (HTTP 400)**: Confirm the file starts with `%PDF-`, is unencrypted/uncorrupted, and is within `MAX_DOCUMENT_SIZE_MB`.
- **CORS errors**: Add external frontend origins to `CORS_ALLOWED_ORIGINS` in `.env`.
- **Voice mic blocked**: Browsers require `https://` or `http://localhost` for `getUserMedia` / `MediaRecorder` and Web Speech API.
