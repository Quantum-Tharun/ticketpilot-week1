"""TicketPilot - autonomous customer support triage agent (Gemini function calling)."""

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import TOOL_DECLARATIONS, TOOL_REGISTRY

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env file.")

MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]  # in order of preference
MAX_TOOL_ROUNDS = 5
MAX_WORKERS = 3
MAX_OUTPUT_TOKENS = 250

# Rate limiting. Quotas are enforced PER MODEL, so each model gets its own limiter.
# Set GEMINI_RPM in .env to your tier's requests-per-minute limit for these models.
REQUESTS_PER_MINUTE = int(os.getenv("GEMINI_RPM", "15"))
MAX_API_ATTEMPTS = 6        # total attempts per call, across all models
MAX_COOLDOWN_WAIT = 90      # seconds; if every model is cooling down longer, fail fast
DAILY_QUOTA_COOLDOWN = 3600

TICKETS_FILE = "tickets.json"
RESULTS_FILE = "triage_results.json"

SYSTEM_PROMPT = """You are TicketPilot, an autonomous customer support triage agent.

Follow these strict rules for EVERY ticket:
1. Always call `classify_ticket_category` using the ticket's subject and body.
2. If an order ID is mentioned and the customer asks about delivery/status, call `lookup_order_status`.
3. Always check BOTH `lookup_order_status` AND `check_refund_eligibility` before replying about any refund, cancellation, or return.
4. If the customer asks about their orders without giving an order ID, call `lookup_customer` using their email, then call `lookup_order_status` for each returned order ID.
5. If the ticket involves fraud, unauthorized charges, legal threats, enterprise B2B/MSA negotiations, or anything you cannot resolve with certainty, call `escalate_to_human` with a clear reason.
6. Never fabricate order data. If a lookup returns `found: false`, report that honestly.
7. Efficiency: Whenever multiple independent tools are needed in the same step (for example, `classify_ticket_category`, `lookup_order_status`, and `check_refund_eligibility`), call them together in a single round.

When you have gathered all required tool context, respond concisely with:
Category: <billing|shipping|bug|other>
Draft Reply: <short, polite, grounded customer reply>
"""

GENERATION_CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    temperature=0.0,
    max_output_tokens=MAX_OUTPUT_TOKENS,
)

print_lock = threading.Lock()


# ----------------------------------------------------------------------------
# Rate limiting + model fallback
# ----------------------------------------------------------------------------
class ModelLimiter:
    """Thread-safe throttle for ONE model.

    - Spaces requests evenly (reserves a time slot under the lock, sleeps outside it,
      so threads never block each other while waiting).
    - Holds a shared cooldown: when one thread gets a 429, every thread backs off.
    """

    def __init__(self, model_id: str, rpm: int):
        self.model_id = model_id
        self.min_interval = 60.0 / max(rpm, 1)
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self._cooldown_until = 0.0

    def cooldown_remaining(self) -> float:
        with self._lock:
            return max(0.0, self._cooldown_until - time.monotonic())

    def trip(self, seconds: float) -> None:
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + seconds)

    def acquire(self) -> None:
        with self._lock:
            slot = max(time.monotonic(), self._next_slot, self._cooldown_until)
            self._next_slot = slot + self.min_interval
        delay = slot - time.monotonic()
        if delay > 0:
            time.sleep(delay)


_RETRY_HINT = re.compile(r"retry(?:Delay| in)\W*(\d+(?:\.\d+)?)s", re.IGNORECASE)


def _http_status(err: Exception) -> Optional[int]:
    code = getattr(err, "code", None)
    if isinstance(code, int):
        return code
    match = re.match(r"\s*(\d{3})\b", str(err))
    return int(match.group(1)) if match else None


def _retry_delay(err_text: str, attempt: int) -> float:
    """Use the server's retry hint when present, else exponential backoff with jitter."""
    match = _RETRY_HINT.search(err_text)
    base = float(match.group(1)) + 1.0 if match else min(60.0, 5.0 * 2 ** (attempt - 1))
    return base + random.uniform(0, 1.0)


class GeminiGateway:
    """Sends requests through per-model limiters and falls back across models."""

    def __init__(self, client: genai.Client, model_ids: list, rpm: int, max_attempts: int):
        self.client = client
        self.limiters = [ModelLimiter(m, rpm) for m in model_ids]
        self.max_attempts = max_attempts

    def _pick(self) -> ModelLimiter:
        """Most-preferred model that isn't cooling down; else the one that frees up first."""
        for limiter in self.limiters:
            if limiter.cooldown_remaining() == 0:
                return limiter
        return min(self.limiters, key=ModelLimiter.cooldown_remaining)

    def generate(self, contents, config, logs: list):
        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_attempts + 1):
            limiter = self._pick()
            if limiter.cooldown_remaining() > MAX_COOLDOWN_WAIT:
                raise RuntimeError(
                    f"All models are rate-limited for more than {MAX_COOLDOWN_WAIT}s "
                    f"(possible daily quota exhaustion). Last error: {last_error}"
                )
            if limiter is not self.limiters[0]:
                logs.append(f"  [INFO] Using fallback model {limiter.model_id}")

            limiter.acquire()
            try:
                return self.client.models.generate_content(
                    model=limiter.model_id,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_error = e
                status, text = _http_status(e), str(e)

                if status == 429:
                    if "PerDay" in text:
                        wait = DAILY_QUOTA_COOLDOWN
                        reason = "daily quota exhausted"
                    else:
                        wait = _retry_delay(text, attempt)
                        reason = "rate-limited"
                    limiter.trip(wait)
                    logs.append(
                        f"  [WARN] {limiter.model_id} {reason} (429, attempt {attempt}). "
                        f"Cooling down {min(wait, MAX_COOLDOWN_WAIT):.0f}s+..."
                    )
                elif status == 503:
                    wait = 3 * attempt
                    limiter.trip(wait)
                    logs.append(f"  [WARN] {limiter.model_id} busy (503, attempt {attempt}). Backing off {wait}s...")
                else:
                    raise

        raise last_error if last_error else RuntimeError("Gemini request failed with no error captured.")


gateway = GeminiGateway(
    client=genai.Client(api_key=API_KEY),
    model_ids=MODELS,
    rpm=REQUESTS_PER_MINUTE,
    max_attempts=MAX_API_ATTEMPTS,
)


# ----------------------------------------------------------------------------
# Result model
# ----------------------------------------------------------------------------
@dataclass
class TriageResult:
    ticket_id: str
    subject: str
    category: str = "unknown"
    tools_called: list = field(default_factory=list)
    escalated: bool = False
    hit_safety_cap: bool = False
    draft_reply: str = ""
    error: Optional[str] = None

    @property
    def unique_tools_count(self) -> int:
        return len(set(self.tools_called))

    def to_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "subject": self.subject,
            "category": self.category,
            "tools_called": self.tools_called,
            "unique_tools_count": self.unique_tools_count,
            "escalated": self.escalated,
            "hit_safety_cap": self.hit_safety_cap,
            "draft_reply": self.draft_reply,
            "error": self.error,
        }


# ----------------------------------------------------------------------------
# Agent helpers
# ----------------------------------------------------------------------------
def build_user_message(ticket: dict) -> str:
    return (
        f"Ticket ID: {ticket['ticket_id']}\n"
        f"Customer Email: {ticket['customer_email']}\n"
        f"Order ID: {ticket.get('order_id') or 'Not provided'}\n"
        f"Subject: {ticket['subject']}\n"
        f"Body: {ticket['body']}"
    )


def extract_function_calls(candidate) -> list:
    parts = (candidate.content.parts if candidate.content else None) or []
    return [part.function_call for part in parts if part.function_call is not None]


def run_tool(name: str, args: dict) -> dict:
    target_fn = TOOL_REGISTRY.get(name)
    if target_fn is None:
        return {"error": f"Unknown tool '{name}'"}
    try:
        return target_fn(**args)
    except Exception as e:  # let the model see the failure instead of crashing the ticket
        return {"error": f"Tool '{name}' failed: {e}"}


def run_agent_loop(ticket: dict, max_rounds: int, logs: list, result: TriageResult) -> None:
    """Runs the tool-calling loop, filling `result` in place as it goes."""
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=build_user_message(ticket))],
        )
    ]

    for round_num in range(1, max_rounds + 1):
        response = gateway.generate(contents=contents, config=GENERATION_CONFIG, logs=logs)
        if not response.candidates or response.candidates[0].content is None:
            raise RuntimeError("Model returned an empty response (check max_output_tokens / safety filters).")

        candidate = response.candidates[0]
        contents.append(candidate.content)

        function_calls = extract_function_calls(candidate)
        if not function_calls:
            result.draft_reply = (response.text or "").strip()
            return

        tool_response_parts = []
        for fn_call in function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args or {})
            result.tools_called.append(fn_name)

            logs.append(f"  [Round {round_num}] Tool Call -> {fn_name}({json.dumps(fn_args)})")
            output = run_tool(fn_name, fn_args)
            logs.append(f"  [Round {round_num}] Tool Output -> {json.dumps(output)}")

            if fn_name == "classify_ticket_category" and "category" in output:
                result.category = output["category"]
            if fn_name == "escalate_to_human" and output.get("escalated"):
                result.escalated = True

            tool_response_parts.append(
                types.Part.from_function_response(name=fn_name, response=output)
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    # Loop exhausted without a final text answer
    result.hit_safety_cap = True
    logs.append(f"  [WARNING] Safety cap reached ({max_rounds} tool-call rounds) for {result.ticket_id}! Stopping loop.")
    result.draft_reply = (
        "Category: other\n"
        "Draft Reply: This ticket requires manual review because the automated triage loop hit its safety cap."
    )


def triage_ticket(ticket: dict, max_rounds: int = MAX_TOOL_ROUNDS) -> TriageResult:
    ticket_id = ticket["ticket_id"]
    logs = [
        "",
        "=" * 76,
        f"TICKET {ticket_id} | From: {ticket['customer_email']} | Subject: {ticket['subject']}",
        "=" * 76,
    ]
    result = TriageResult(ticket_id=ticket_id, subject=ticket["subject"])

    try:
        run_agent_loop(ticket, max_rounds, logs, result)
    except Exception as e:  # one bad ticket must not kill the whole batch
        result.error = f"{type(e).__name__}: {e}"
        result.draft_reply = (
            "Category: other\n"
            "Draft Reply: This ticket requires manual review because automated triage failed."
        )
        logs.append(f"  [ERROR] {result.error}")

    logs.extend([
        f"\n  [CATEGORY]: {result.category}",
        f"  [TOOLS CALLED]: {result.tools_called}",
        f"  [ESCALATED]: {result.escalated}",
        f"  [FINAL OUTPUT]:\n{result.draft_reply}",
    ])
    with print_lock:
        print("\n".join(logs), flush=True)

    return result


# ----------------------------------------------------------------------------
# Batch run, reporting, verification
# ----------------------------------------------------------------------------
def run_batch(tickets: list) -> list:
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(executor.map(lambda t: triage_ticket(t, MAX_TOOL_ROUNDS), tickets))
    results.sort(key=lambda r: r.ticket_id)
    return results


def save_results(results: list, path: str = RESULTS_FILE) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)


def print_summary(results: list, elapsed: float) -> None:
    total = len(results)
    escalated_count = sum(1 for r in results if r.escalated)
    multi_tool_count = sum(1 for r in results if r.unique_tools_count >= 2)
    failed_count = sum(1 for r in results if r.error)
    categories: dict = {}
    for r in results:
        categories[r.category] = categories.get(r.category, 0) + 1

    print("\n" + "=" * 76)
    print("WEEK 2 TRIAGE SUMMARY REPORT")
    print("=" * 76)
    print(f"Total Tickets Processed : {total}")
    print(f"Multi-Tool Tickets (2+) : {multi_tool_count}/{total}")
    print(f"Escalated to Human      : {escalated_count}/{total} ({(escalated_count / total) * 100:.1f}%)")
    print(f"Category Breakdown      : {json.dumps(categories)}")
    if failed_count:
        print(f"Failed (needs review)   : {failed_count}/{total}")
    print(f"Batch Execution Time    : {elapsed:.1f}s (concurrency={MAX_WORKERS})")
    print(f"Saved detailed results  : {RESULTS_FILE}")


def verify_safety_cap() -> None:
    print("\n" + "#" * 76)
    print("SAFETY CAP VERIFICATION TEST (Deliberately Confusing / Multi-Hop Ticket)")
    print("#" * 76)
    confusing_ticket = {
        "ticket_id": "TKT-CAP-TEST",
        "customer_email": "arjun.mehta@example.com",
        "order_id": None,
        "subject": "Check my account, every order, and refund eligibility one step at a time",
        "body": (
            "First classify this, then look up my email arjun.mehta@example.com, "
            "then check every order's status AND refund eligibility, and if anything is "
            "unclear also check Z999 and escalate to a human."
        ),
    }
    # Deliberately cap at 2 rounds to deterministically verify the loop stops safely
    triage_ticket(confusing_ticket, max_rounds=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="TicketPilot batch triage")
    parser.add_argument("--skip-cap-test", action="store_true", help="skip the safety-cap verification run")
    args = parser.parse_args()

    start_time = time.perf_counter()

    with open(TICKETS_FILE, "r", encoding="utf-8") as f:
        tickets = json.load(f)

    results = run_batch(tickets)
    save_results(results)
    print_summary(results, time.perf_counter() - start_time)

    if not args.skip_cap_test:
        verify_safety_cap()


if __name__ == "__main__":
    main()