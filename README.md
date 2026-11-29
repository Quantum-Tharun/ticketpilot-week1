# TicketPilot — Support Ticket Triage Agent

An autonomous, policy-grounded Python customer support triage agent built with the **Google Gemini API (`google-genai`)** for the **SkillMe AI Engineer Virtual Internship**.

## Project Structure

```text
ticketpilot-week1/
├── policies/                # Week 3: 5 company policy .txt documents
│   ├── refund_policy.txt
│   ├── shipping_policy.txt
│   ├── cancellation_policy.txt
│   ├── warranty_policy.txt
│   └── escalation_policy.txt
├── main.py                  # Week 1: Single & chained tool-calling LLM agent
├── rag.py                   # Week 3: Policy chunker, SHA-256 vector cache, cosine search
├── tools.py                 # Week 2 & 3: 6-tool registry (order/customer/refund/escalate/RAG)
├── triage_agent.py          # Week 2 & 3: Multi-round agent loop, safety cap, sensitivity tests
├── tickets.json             # 13 sample support tickets (including uncovered-policy edge case)
├── embeddings_cache.json    # SHA-256 hash-keyed vector cache (avoids re-embedding on re-run)
├── triage_results.json      # Structured output of the full ticket batch
├── top_k_comparison.json    # Week 3 Stretch Goal: top_k=1 vs top_k=3 comparison results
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
   Create a `.env` file in the project root (ignored by Git via `.gitignore`):
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   ```

---

## Week 1: Tool-Calling LLM Agent (`main.py`)
- Built a manual tool-calling loop inspecting raw `function_call` payloads and execution outputs before generating final answers.
- Implemented `lookup_order_status(order_id)` with honest negative handling (`Z999`) and the **Stretch Goal** `lookup_customer(email)` for 3-step multi-tool chaining.

```bash
python main.py
```

---

## Week 2: Multi-Tool Triage Agent (`triage_agent.py`)
- Upgraded TicketPilot into a multi-round autonomous triage loop over `tickets.json` with a 5-tool registry (`classify_ticket_category`, `lookup_order_status`, `lookup_customer`, `check_refund_eligibility`, and **Stretch Goal** `escalate_to_human`).
- Added a deterministic **safety cap** (`MAX_TOOL_ROUNDS = 5`), prompt-tuning fixes for refund verification, and `ThreadPoolExecutor` concurrency with a thread-safe request pacer.

---

## Week 3: RAG for Policy-Grounded Replies (`rag.py` + `triage_agent.py`)

Combines **Retrieval-Augmented Generation (RAG)** with the Week 2 tool-calling loop so every policy claim is grounded in real company documents and traceable to exact chunks.

### Policy Knowledge Base & Vector Cache (`rag.py`)
- **Documents (`policies/`):** 5 `.txt` files (`refund_policy.txt`, `shipping_policy.txt`, `cancellation_policy.txt`, `warranty_policy.txt`, `escalation_policy.txt`) split into 10 focused overlapping chunks via `chunk_text()`.
- **Hash-Keyed Caching:** Every chunk is embedded once using Gemini embeddings and stored in `embeddings_cache.json` keyed by its **SHA-256 hash**. Re-running the agent achieves **10/10 cache hits (0 newly embedded)**.
- **Agentic Retrieval Tool:** Exposed `search_policy_docs(query, top_k=3)` using pure-Python cosine similarity as a callable tool—so the model invokes retrieval only on policy-related tickets (`7/13` tickets in the batch) rather than as a rigid pre-step.

### Grounding, Citations & Honesty
- Every drafted reply outputs a `Policy Sources:` line citing exact `filename#chunk-N` IDs (e.g., `refund_policy.txt#chunk-2, refund_policy.txt#chunk-3`).
- On `TKT-013` (asking about student discounts, Amazon price-matching, and Bitcoin payments—none of which exist in the docs), the agent honestly replies that it **cannot confirm** those policies instead of fabricating rules.

### Stretch Goal: `top_k=1` vs `top_k=3` Sensitivity Test (`top_k_comparison.json`)
Evaluated 3 multi-policy tickets (`SENS-01`, `SENS-02`, `SENS-03`) at `top_k=1` vs `top_k=3`:
- **Key Finding (`SENS-03` — Coffee spill warranty vs. 30-day return):** At `top_k=1`, retrieval returned only `refund_policy.txt#chunk-2` and missed `warranty_policy.txt#chunk-1`, forcing an incomplete answer. At `top_k=3`, the agent retrieved both the warranty liquid-spill exclusion and the original-condition return rule, producing a complete, accurate policy response.

### Run Week 3
```bash
python triage_agent.py
```