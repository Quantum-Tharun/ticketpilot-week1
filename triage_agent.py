from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
import re
import threading
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag import load_or_build_index, set_forced_top_k
from tools import TOOL_DECLARATIONS, TOOL_REGISTRY, escalate_to_human

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env file.")

client = genai.Client(api_key=API_KEY)
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
MAX_TOOL_ROUNDS = 5
MAX_WORKERS = 3
LOG_FILE = "triage_requests.log"

POLICY_TRIGGER_KEYWORDS = [
    "refund", "return", "restocking", "warranty", "cancel", "cancellation",
    "policy", "shipping fee", "express shipping", "lost package", "lost in transit",
    "discount", "price-match", "price match", "bitcoin", "crypto",
]

SYSTEM_PROMPT = """You are TicketPilot, an autonomous, policy-grounded customer support triage agent.

Follow these strict rules for EVERY ticket:
1. Always call `classify_ticket_category` using the ticket's subject and body.
2. BEFORE drafting ANY reply that mentions a refund, return fee, restocking fee, shipping timeline, cancellation rule, warranty, or company policy, you MUST call `search_policy_docs` to retrieve the official policy chunks.
3. If an order ID is mentioned and the customer asks about delivery/status, call `lookup_order_status`.
4. Always check `lookup_order_status`, `check_refund_eligibility`, AND `search_policy_docs` before replying about any refund, cancellation, or return.
5. If the customer asks about their orders without giving an order ID, call `lookup_customer` using their email, then call `lookup_order_status` for each returned order ID.
6. If the ticket involves fraud, unauthorized charges, legal threats, enterprise B2B/MSA negotiations, or is too vague/ambiguous to resolve confidently, call `escalate_to_human` with a clear reason.
7. GROUNDING & HONESTY: Only state policy rules that explicitly appear in chunks returned by `search_policy_docs`. If the retrieved chunks do NOT cover the policy the customer asked about, explicitly say you cannot confirm that policy and never invent a rule.
8. Efficiency: Batch independent tool calls together in a single round whenever possible.

Format your final response EXACTLY as:
Category: <billing|shipping|bug|other>
Policy Sources: <comma-separated chunk_ids used, e.g., refund_policy.txt#chunk-1, refund_policy.txt#chunk-2 — or None if no policy was cited>
Draft Reply: <short, polite, grounded customer reply citing specific policy details where applicable>
"""

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    temperature=0.0,
    max_output_tokens=320,
)


class RequestPacer:
    """Thread-safe pacer that spaces API calls smoothly to prevent 429 burst spikes."""

    def __init__(self, min_interval: float = 1.2):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last_request = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_request = time.monotonic()


pacer = RequestPacer(min_interval=1.2)
print_lock = threading.Lock()
log_lock = threading.Lock()


def log_triage_request(record: dict) -> None:
    """Append a structured JSON line to the local triage request log."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_id": record["ticket_id"],
        "category": record["category"],
        "tools_called": record["tools_called"],
        "escalated": record["escalated"],
        "guardrail_triggered": record["guardrail_triggered"],
        "latency_ms": record["latency_ms"],
    }
    with log_lock:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def _extract_policy_sources(reply_text: str) -> list[str]:
    match = re.search(r"Policy Sources:\s*(.+)", reply_text)
    if not match:
        return []
    raw = match.group(1).strip()
    if raw.lower() in ("none", "n/a", ""):
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def generate_with_fallback(contents, config, logs: list, retries: int = 3):
    last_error = None
    for model_id in FALLBACK_MODELS:
        for attempt in range(retries):
            pacer.wait()
            try:
                return client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "429" in err_str:
                    wait = 10 * (attempt + 1)
                    logs.append(f"  [WARN] {model_id} rate-limited (429, attempt {attempt + 1}). Waiting {wait}s...")
                    time.sleep(wait)
                elif "503" in err_str:
                    wait = 3 * (attempt + 1)
                    logs.append(f"  [WARN] {model_id} busy (503, attempt {attempt + 1}). Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        logs.append(f"  [INFO] Falling back from {model_id} to next model...")
    raise last_error


def triage_ticket(ticket: dict, max_rounds: int = MAX_TOOL_ROUNDS, silent: bool = False) -> dict:
    start_ts = time.perf_counter()
    load_or_build_index(verbose=False)

    ticket_id = ticket.get("ticket_id") or f"TKT-{int(time.time() * 1000) % 100000}"
    customer_email = ticket.get("customer_email") or "unknown@example.com"
    subject = ticket.get("subject", "").strip()
    body = ticket.get("body", "").strip()
    combined_text = f"{subject} {body}".lower()

    logs = [
        "",
        "=" * 78,
        f"TICKET {ticket_id} | From: {customer_email} | Subject: {subject}",
        "=" * 78,
    ]

    user_message = (
        f"Ticket ID: {ticket_id}\n"
        f"Customer Email: {customer_email}\n"
        f"Order ID: {ticket.get('order_id') or 'Not provided'}\n"
        f"Subject: {subject}\n"
        f"Body: {body}"
    )

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
    ]

    tools_called = []
    retrieved_chunks = []
    max_rag_similarity = 0.0
    order_found = False
    detected_category = "unknown"
    escalated = False
    hit_safety_cap = False
    guardrail_triggered = False
    guardrail_reason = None
    final_reply = ""

    for round_num in range(1, max_rounds + 1):
        response = generate_with_fallback(contents=contents, config=config, logs=logs)
        candidate = response.candidates[0]
        contents.append(candidate.content)

        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call is not None
        ]

        if not function_calls:
            final_reply = (response.text or "").strip()
            break

        tool_response_parts = []
        for fn_call in function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args)
            tools_called.append(fn_name)

            logs.append(f"  [Round {round_num}] Tool Call -> {fn_name}({json.dumps(fn_args)})")

            target_fn = TOOL_REGISTRY.get(fn_name)
            result = (
                target_fn(**fn_args)
                if target_fn
                else {"error": f"Unknown tool '{fn_name}'"}
            )

            if fn_name == "search_policy_docs" and "matches" in result:
                summary_matches = [
                    f"{m['chunk_id']} (sim={m['similarity']})" for m in result["matches"]
                ]
                retrieved_chunks.extend(m["chunk_id"] for m in result["matches"])
                if result["matches"]:
                    max_rag_similarity = max(
                        max_rag_similarity,
                        max(m["similarity"] for m in result["matches"]),
                    )
                logs.append(f"  [Round {round_num}] RAG Retrieved -> {summary_matches}")
            else:
                logs.append(f"  [Round {round_num}] Tool Output -> {json.dumps(result)}")

            if fn_name == "classify_ticket_category" and "category" in result:
                detected_category = result["category"]
            if fn_name == "lookup_order_status" and result.get("found"):
                order_found = True
            if fn_name == "escalate_to_human" and result.get("escalated"):
                escalated = True

            tool_response_parts.append(
                types.Part.from_function_response(name=fn_name, response=result)
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))
    else:
        hit_safety_cap = True
        logs.append(f"  [WARNING] Safety cap reached ({max_rounds} tool-call rounds) for {ticket_id}! Stopping loop.")
        final_reply = (
            "Category: other\n"
            "Policy Sources: None\n"
            "Draft Reply: This ticket requires manual review because the automated triage loop hit its safety cap."
        )

    # --- WEEK 4 GUARDRAILS ---
    is_policy_related = any(kw in combined_text for kw in POLICY_TRIGGER_KEYWORDS)
    called_rag = "search_policy_docs" in tools_called

    if not escalated:
        if is_policy_related and not called_rag:
            guardrail_triggered = True
            guardrail_reason = "Guardrail triggered: policy-related ticket had zero policy-doc retrieval calls."
        elif detected_category in ("other", "unknown") and not order_found and max_rag_similarity < 0.62:
            guardrail_triggered = True
            guardrail_reason = "Guardrail triggered: low category confidence and insufficient grounding context."
        elif len(tools_called) == 0:
            guardrail_triggered = True
            guardrail_reason = "Guardrail triggered: agent attempted to reply without invoking any verification tools."

        if guardrail_triggered:
            escalate_to_human(reason=guardrail_reason)
            tools_called.append("escalate_to_human")
            escalated = True
            logs.append(f"  [GUARDRAIL] {guardrail_reason} -> Forced escalate_to_human.")
            final_reply = (
                f"Category: {detected_category if detected_category != 'unknown' else 'other'}\n"
                "Policy Sources: None\n"
                "Draft Reply: Thank you for reaching out. To make sure you receive accurate information, "
                "I have escalated your request to a human support specialist who will follow up shortly."
            )

    unique_chunks = list(dict.fromkeys(retrieved_chunks))
    cited_sources = _extract_policy_sources(final_reply)
    latency_ms = round((time.perf_counter() - start_ts) * 1000, 1)

    logs.extend([
        f"\n  [CATEGORY]: {detected_category}",
        f"  [TOOLS CALLED]: {tools_called}",
        f"  [RETRIEVED CHUNKS]: {unique_chunks}",
        f"  [ESCALATED]: {escalated} (guardrail={guardrail_triggered})",
        f"  [LATENCY]: {latency_ms}ms",
        f"  [FINAL OUTPUT]:\n{final_reply}",
    ])

    if not silent:
        with print_lock:
            print("\n".join(logs), flush=True)

    result_payload = {
        "ticket_id": ticket_id,
        "subject": subject,
        "category": detected_category,
        "tools_called": tools_called,
        "used_rag": called_rag,
        "retrieved_chunks": unique_chunks,
        "policy_sources": cited_sources,
        "unique_tools_count": len(set(tools_called)),
        "escalated": escalated,
        "guardrail_triggered": guardrail_triggered,
        "guardrail_reason": guardrail_reason,
        "hit_safety_cap": hit_safety_cap,
        "latency_ms": latency_ms,
        "draft_reply": final_reply,
    }

    log_triage_request(result_payload)
    return result_payload


if __name__ == "__main__":
    load_or_build_index(verbose=True)
    with open("tickets.json", "r", encoding="utf-8") as f:
        tickets = json.load(f)
    for t in tickets[:3]:
        triage_ticket(t)