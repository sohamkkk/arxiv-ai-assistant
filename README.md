# arXiv AI Assistant

*Production-oriented research reading desk with hybrid RAG and a multi-agent orchestrator.*

Find papers on arXiv, read their full text, ask grounded questions, compare work, and hand a goal to a specialist agent. Digests and answers cite passages you can check. Retrieval settings are chosen by ablation, not guesswork.

Repository: [github.com/sohamkkk/arxiv-ai-assistant](https://github.com/sohamkkk/arxiv-ai-assistant)

## What you get

| Surface | Purpose |
|---|---|
| **Discover** | Search arXiv, rank by your interests, watchlist briefings, save by ID/URL |
| **Library** | Status, tags, filters, BibTeX export |
| **Reader** | Focused / full-paper digests with quote checks; Ask with cited passages |
| **Synthesize** | Side-by-side compare + related-work paragraph |
| **Insights** | Timeline, categories, TF-IDF terms, topic map, co-author graph (computed, not LLM-guessed) |
| **Agent** | Goal → orchestrator → Discovery / Reader / Synthesis / Insights specialist with a visible tool trace |

### Core capabilities

- **Real papers.** arXiv Atom API + HTML full text (BeautifulSoup; ar5iv fallback). Citation counts from Semantic Scholar.
- **Hybrid retrieval.** BM25 + dense embeddings (fastembed) in FAISS, Reciprocal Rank Fusion, cross-encoder re-ranking — CPU-only.
- **Guardrails.** Prompt-attack / safety screening, relevance gate, passage injection scan, answer citation & number checks.
- **Agents (no LangChain).** Thin specialists that call the same tools as the UI. JSON tool loop over Groq’s OpenAI-compatible API.
- **Measured.** Ablation, vector-store benchmark, guardrail eval, and Ragas in [`eval/`](eval/README.md). Design write-up: [`report/report.pdf`](report/report.pdf).

On 77 evidence-labeled questions, the final hybrid + re-rank pipeline lifts library-scope **hit@budget from 71% → 87%** and **MRR from 0.52 → 0.66** vs a dense-only baseline.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp env.example .env          # set GROQ_API_KEY (free: https://console.groq.com/keys)
streamlit run streamlit_app.py
```

Or with `uv`:

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
cp env.example .env && source .venv/bin/activate
streamlit run streamlit_app.py
```

First save downloads a ~65 MB embedding model into `data/models` (CPU).

### Docker

```bash
cp env.example .env   # set GROQ_API_KEY
docker build -t arxiv-ai-assistant .
docker run --rm -p 8501:8501 --env-file .env -v "$PWD/data:/app/data" arxiv-ai-assistant
```

Open http://localhost:8501. Persist `data/` so the library and index survive restarts.

## Agent desk

The **Agent** page takes a natural-language goal.

1. **Orchestrator** picks a specialist (`discovery`, `reader`, `synthesis`, `insights`) — or you pin one.
2. The specialist runs a short **tool loop** (default 6 steps, `RA_AGENT_MAX_STEPS`).
3. Tools wrap existing modules: arXiv search, hybrid retrieve, digest, guarded Q&A, compare, briefing, library insights.
4. The UI shows the **trace** (thought → tool → observation → final answer).

This is intentional: agents compose the production pipeline; they do not reimplement RAG. No LangChain/ADK dependency — fewer moving parts, same measured retrieval.

Example goals:

- “Find recent hybrid retrieval papers in cs.IR and triage them for me.”
- “Digest the main method of paper 2309.15217 in my library.”
- “Compare my two newest papers and draft related work.”
- “Summarise my library by category and co-authorship.”

## Configuration

See [`env.example`](env.example). Important variables:

| Variable | Default | Role |
|---|---|---|
| `GROQ_API_KEY` | — | Required for digests, Q&A, agents |
| `RA_CHAT_MODEL` | `openai/gpt-oss-120b` | Chat model on Groq |
| `RA_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embeddings |
| `RA_CHUNKING` | `sentence-512` | Passage strategy (re-indexes on change) |
| `RA_RETRIEVAL` | `hybrid+rerank` | `dense` / `bm25` / `hybrid` / `hybrid+rerank` |
| `RA_AGENT_MAX_STEPS` | `6` | Agent tool-loop budget |
| `RA_LOG_LEVEL` | `INFO` | Stderr logging |
| `RA_DATA_DIR` | `./data` | Library, index, profile, model cache |

Streamlit Cloud: put the same keys in `.streamlit/secrets.toml` (not committed).

## Layout

```
streamlit_app.py              entry + navigation
app_pages/                    discover, library, reader, synthesize, insights, agent
research_assistant/
  agents.py                   orchestrator + specialist tool loop
  arxiv_client.py             arXiv Atom API (rate-limited)
  fulltext.py                 HTML extraction
  chunking.py                 six chunking strategies
  retrieval.py                BM25 + FAISS + RRF + re-rank
  guardrails.py               input / context / output checks
  llm.py                      Groq client, retries, JSON parse
  analysis.py                 digest, answer, compare, briefing
  metrics.py                  insights charts (deterministic)
  citations.py / export.py    Semantic Scholar, BibTeX, Markdown
  store.py / models.py        JSON library under data/
  config.py                   env-backed settings + logging
tests/                        unit + page tests (no network/model required for core)
eval/                         ablation, vector stores, guardrails, Ragas
report/                       LaTeX report + measurement script
Dockerfile                    container entrypoint on :8501
```

## Tests

```bash
python -m pytest -q
```

Coverage includes feed parsing, chunking, BM25/FAISS helpers, guardrails, metrics, page smoke tests, and the agent registry/tool wrappers (`tests/test_agents.py`).

## Production notes

- **Secrets.** Only `.env` / Streamlit secrets; never commit keys. Logs/traces redact `gsk_` / env-style key material.
- **Agent security.** Goals go through the same input guardrails as Ask; tool args validate arXiv ids and clip oversized strings before execution.
- **Logging.** `RA_LOG_LEVEL` → stderr (`configure_logging()` at startup). Agent routing is logged at INFO.
- **Rate limits.** Groq free tier (~8k tokens/min) and arXiv (≥3 s between calls) are respected with visible waits.
- **Health.** Docker `HEALTHCHECK` hits Streamlit’s `/_stcore/health`.
- **Data.** `data/` is local state (gitignored). Mount a volume in Docker.
- **Safety.** Guardrails reduce risk; they do not remove it. See eval results and README limits below.

## Limits worth knowing

- Full text needs an HTML version (arXiv/ar5iv). PDFs are not parsed; tables/figures are captions only.
- A matched quote confirms text presence, not that the claim logically follows.
- Similarity scores order results; they are not percentages.
- Authors match by exact name string (namesakes merge; spelling variants split).
- Agent step budget is finite; complex goals may need a pinned specialist or a higher `RA_AGENT_MAX_STEPS`.

## License

MIT — see [LICENSE](LICENSE).
