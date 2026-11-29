# TicketPilot — Support Ticket Triage Agent

An autonomous Python customer support triage agent built with the **Google Gemini API (`google-genai`)** for the **SkillMe AI Engineer Virtual Internship**.

## Project Structure

```text
ticketpilot-week1/
├── main.py             # Week 1: Single & chained tool-calling LLM agent
├── tools.py            # Week 2: Modular 5-tool registry, mock DBs, and Gemini schemas
├── triage_agent.py     # Week 2: Multi-round triage loop, safety cap, and metrics report
├── tickets.json        # Week 2: 12 sample support tickets across shipping, billing, bug, and escalation cases
├── requirements.txt    # Python dependencies
├── .gitignore          # Excludes .env, .vscode/, and Python cache files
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

### What is a Tool Call?
Instead of relying solely on pre-trained text generation (which leads to hallucinations on private order data), **tool calling (function calling)** allows an LLM to emit a structured JSON request specifying a local Python function and its arguments. The application executes that function against live data and returns the output to the model to synthesize a grounded final answer.

### Features Implemented
- **Explicit Tool-Calling Loop:** Disables automatic SDK execution to log raw `function_call` payloads and tool outputs at every step before generating the final response.
- **Core Tool (`lookup_order_status`):** Queries order status, carrier, tracking ID, and delivery estimates, with honest negative handling for unknown IDs (`Z999`).
- **Stretch Goal (`lookup_customer`):** Enables autonomous 3-step multi-tool chaining—resolving a customer's email to their order IDs and sequentially querying each order's status.
- **Resilience & Security:** Includes automatic retry and model fallback (`gemini-3.5-flash-lite` → `gemini-3.8-flash`) plus strict `.env`/`.gitignore` secret hygiene.

### Run Week 1
```bash
python main.py
```

---

## Week 2: Multi-Tool Triage Agent (`triage_agent.py`)

Upgrades TicketPilot into a multi-round autonomous triage agent that reads support tickets from `tickets.json`, classifies them, calls the right combination of tools to gather context, and drafts grounded replies.

### Toolset (`tools.py`)
| Tool | Purpose |
| :--- | :--- |
| `classify_ticket_category(text)` | Rule-based classifier returning `billing`, `shipping`, `bug`, or `other`. |
| `lookup_order_status(order_id)` | Fetches shipping status, carrier, tracking ID, and delivery dates. |
| `lookup_customer(email)` | Resolves a customer's email to their profile and associated order IDs. |
| `check_refund_eligibility(order_id)` | Evaluates cancellation status and our 30-day return window. |
| `escalate_to_human(reason)` *(Stretch Goal)* | Routes high-risk, fraud, legal, or B2B tickets to Tier-2 human support and tracks the escalation rate across the batch. |

### Multi-Round Tool-Calling Loop & Safety Cap
- The agent runs a `for round_num in range(1, max_rounds + 1)` loop (`MAX_TOOL_ROUNDS = 5`), feeding each round's `function_response` back into conversation history until the model returns a final non-tool-call message.
- Every tool call, argument payload, and tool output is logged to the console for full observability.
- If a confusing or multi-hop ticket exceeds `max_rounds`, the agent logs `[WARNING] Safety cap reached` and exits cleanly (verified deterministically via `verify_safety_cap()`).

### Prompt & Tool-Description Tuning Fix
- **Issue observed:** On refund inquiries mentioning an order ID (e.g., `TKT-002`, `TKT-012`), the agent initially called only `lookup_order_status` and guessed refund eligibility without checking the 30-day return rule.
- **Fix applied:** Added an explicit rule in `SYSTEM_PROMPT` (*"Always check BOTH `lookup_order_status` AND `check_refund_eligibility` before replying about any refund, cancellation, or return"*) and tightened `check_refund_eligibility`'s schema description.
- **Verified result:** Both tools are now called reliably before drafting refund responses.

### Run Week 2
```bash
python triage_agent.py
```
Prints full per-ticket tool traces, outputs a summary report (including multi-tool usage and human escalation rate), runs the safety-cap verification test, and saves structured results to `triage_results.json`.