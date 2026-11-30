# TicketPilot — Support Ticket Triage Agent

An end-to-end, policy-grounded AI customer support triage system built with the **Google Gemini API (`google-genai`)** and **FastAPI** across the 4-week **SkillMe AI Engineer Virtual Internship**.

## Project Structure

```text
ticketpilot-week1/
├── policies/                # 5 company policy .txt documents (refund, shipping, cancel, warranty, escalation)
├── main.py                  # Week 1: Single & chained tool-calling LLM agent
├── rag.py                   # Week 3: Policy chunker, SHA-256 vector cache, cosine similarity search
├── tools.py                 # Week 2–3: 6-tool registry (classify, order, customer, refund, escalate, RAG)
├── triage_agent.py          # Week 2–4: Multi-round agent loop, safety cap, guardrails, request logging
├── api.py                   # Week 4: FastAPI service (/health, /triage, /triage/batch) + validation + rate limit
├── evaluate.py              # Week 4: Automated evaluation harness (validation, 12-ticket eval, batch load test)
├── eval_tickets.json        # Week 4: 12 ground-truth evaluation tickets with expected categories & policies
├── eval_report.json         # Generated evaluation report (12/12 — 100.0% accuracy)
├── triage_requests.log      # Structured JSONL audit log (timestamp, ticket_id, category, tools, latency)
├── tickets.json             # 13 sample support tickets
├── embeddings_cache.json    # SHA-256 hash-keyed vector cache (10/10 cache hits on re-run)
├── requirements.txt         # Python dependencies
├── .gitignore               # Excludes .env, .vscode/, and Python cache files
└── README.md
```

---

## Setup & Installation

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables**
   Create a `.env` file in the project root (excluded from Git via `.gitignore`):
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   ```

---

## Running the FastAPI Service (Week 4)

Start the API server locally:
```bash
uvicorn api:app --reload
```

Interactive Swagger docs are available at **`http://127.0.0.1:8000/docs`**.

### Endpoints
| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Confirms API readiness and reports RAG vector cache stats. |
| `POST /triage` | Validates input, runs the multi-tool RAG triage agent with guardrails, logs the request, and returns category, policy sources, tool trace, latency, and draft reply. |
| `POST /triage/batch` *(Stretch Goal)* | Processes a list of tickets concurrently and returns total batch latency, average per-ticket latency, and per-ticket results. |

### Sample Request (`POST /triage`)
```bash
curl -X POST [http://127.0.0.1:8000/triage](http://127.0.0.1:8000/triage) \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "DEMO-01",
    "customer_email": "priya.nair@example.com",
    "order_id": "A124",
    "subject": "Refund request for USB-C dock",
    "body": "My USB-C dock does not fit my desk. Can I return it for a refund?"
  }'
```

---

## Running the Evaluation Suite & Guardrails

Run the automated evaluation harness (exercises the live FastAPI endpoints directly via `TestClient` so the API and eval share the exact same code path):
```bash
python evaluate.py
```

### Latest Evaluation Results (`eval_report.json`)
- **Malformed Input Guardrail:** `PASS` (empty subject/body returns a clean `422` JSON validation error instead of a `500` crash).
- **Ground-Truth Accuracy:** **`12/12 (100.0%)`** across shipping, billing, bug, warranty, fraud/B2B escalation, and vague low-confidence tickets.
- **Guardrails & Safe Failure Modes:**
  - Rejects blank/malformed payloads with structured `422` responses and catches upstream API/tool exceptions cleanly (`503`/`504`) without crashing.
  - Enforces a sliding-window IP rate limit (`30 req / 60s`).
  - Forces `escalate_to_human` if a policy-related ticket skips `search_policy_docs`, if zero tools are called, or if category confidence/grounding is too low.
  - Logs every triage call to `triage_requests.log` in JSONL format (`timestamp`, `ticket_id`, `category`, `tools_called`, `escalated`, `guardrail_triggered`, `latency_ms`).
- **Eval Iteration & Tuning Fix:** Early runs misclassified vague or warranty-defect tickets and occasionally skipped policy retrieval on cancellation/refund inquiries. Expanding `classify_ticket_category` keyword rules, tightening `SYSTEM_PROMPT` rules for `search_policy_docs` and `escalate_to_human`, and adding the post-loop policy-grounding guardrail lifted evaluation accuracy to **100.0%**.
- **Stretch Goal (`/triage/batch`):** Verified with a 3-ticket concurrent load check returning HTTP `200`, per-ticket timing, and total batch latency.

---

## Known Limitations
- **In-Memory Mock Databases & Rate Limiter:** Order/customer records (`tools.py`) and IP rate-limit counters (`api.py`) are stored in memory; production deployment would back them with PostgreSQL and Redis.
- **Free-Tier LLM Latency Spikes:** Under Google AI Studio free-tier RPM limits, concurrent batch runs or rapid eval loops can trigger `429`/`503` backoffs, temporarily increasing tail latency.
- **Rule-Based Classifier Ceiling:** `classify_ticket_category` uses keyword matching, which is fast and transparent but less flexible than a fine-tuned classifier on heavily sarcastic or multi-intent tickets.
- **Local JSON Vector Store:** Pure-Python cosine similarity over `embeddings_cache.json` works well for small policy sets (~10–500 chunks), but larger enterprise knowledge bases would require a dedicated vector database (e.g., pgvector or Qdrant).

---

## Earlier Weekly Milestones
- **Week 1 (`main.py`):** First manual tool-calling loop with `lookup_order_status` and `lookup_customer` chaining.
- **Week 2 (`triage_agent.py`, `tools.py`):** Multi-round triage agent over `tickets.json`, `MAX_TOOL_ROUNDS = 5` safety cap, and `escalate_to_human` tracking.
- **Week 3 (`rag.py`, `policies/`):** 5-document policy knowledge base, SHA-256 vector caching (`10/10` cache hits), `search_policy_docs` tool, and `top_k=1` vs `top_k=3` sensitivity benchmark (`top_k_comparison.json`).