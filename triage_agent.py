from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import threading
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag import load_or_build_index, set_forced_top_k
from tools import TOOL_DECLARATIONS, TOOL_REGISTRY

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env file.")

client = genai.Client(api_key=API_KEY)
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
MAX_TOOL_ROUNDS = 5
MAX_WORKERS = 3

SYSTEM_PROMPT = """You are TicketPilot, an autonomous, policy-grounded customer support triage agent.

Follow these strict rules for EVERY ticket:
1. Always call `classify_ticket_category` using the ticket's subject and body.
2. BEFORE drafting ANY reply that mentions a refund, return fee, restocking fee, shipping timeline, cancellation rule, warranty, or company policy, you MUST call `search_policy_docs` to retrieve the official policy chunks.
3. If an order ID is mentioned and the customer asks about delivery/status, call `lookup_order_status`.
4. Always check `lookup_order_status`, `check_refund_eligibility`, AND `search_policy_docs` before replying about any refund, cancellation, or return.
5. If the customer asks about their orders without giving an order ID, call `lookup_customer` using their email, then call `lookup_order_status` for each returned order ID.
6. If the ticket involves fraud, unauthorized charges, legal threats, or enterprise B2B/MSA negotiations, call `escalate_to_human` with a clear reason.
7. GROUNDING & HONESTY: Only state policy rules that explicitly appear in chunks returned by `search_policy_docs`. If the retrieved chunks do NOT cover the policy the customer asked about (e.g., student discounts, price-matching, cryptocurrency), explicitly say you cannot confirm that policy and never invent a rule.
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
    ticket_id = ticket["ticket_id"]
    logs = [
        "",
        "=" * 78,
        f"TICKET {ticket_id} | From: {ticket['customer_email']} | Subject: {ticket['subject']}",
        "=" * 78,
    ]

    user_message = (
        f"Ticket ID: {ticket_id}\n"
        f"Customer Email: {ticket['customer_email']}\n"
        f"Order ID: {ticket.get('order_id') or 'Not provided'}\n"
        f"Subject: {ticket['subject']}\n"
        f"Body: {ticket['body']}"
    )

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
    ]

    tools_called = []
    retrieved_chunks = []
    detected_category = "unknown"
    escalated = False
    hit_safety_cap = False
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
                logs.append(f"  [Round {round_num}] RAG Retrieved -> {summary_matches}")
            else:
                logs.append(f"  [Round {round_num}] Tool Output -> {json.dumps(result)}")

            if fn_name == "classify_ticket_category" and "category" in result:
                detected_category = result["category"]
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

    unique_chunks = list(dict.fromkeys(retrieved_chunks))
    logs.extend([
        f"\n  [CATEGORY]: {detected_category}",
        f"  [TOOLS CALLED]: {tools_called}",
        f"  [RETRIEVED CHUNKS]: {unique_chunks}",
        f"  [ESCALATED]: {escalated}",
        f"  [FINAL OUTPUT]:\n{final_reply}",
    ])

    if not silent:
        with print_lock:
            print("\n".join(logs), flush=True)

    return {
        "ticket_id": ticket_id,
        "subject": ticket["subject"],
        "category": detected_category,
        "tools_called": tools_called,
        "used_rag": "search_policy_docs" in tools_called,
        "retrieved_chunks": unique_chunks,
        "unique_tools_count": len(set(tools_called)),
        "escalated": escalated,
        "hit_safety_cap": hit_safety_cap,
        "draft_reply": final_reply,
    }


def run_top_k_sensitivity_test() -> None:
    """Stretch Goal: Compare retrieved chunks and reply quality at top_k=1 vs top_k=3 on 3 tricky tickets."""
    print("\n" + "#" * 78)
    print("STRETCH GOAL: top_k=1 vs top_k=3 SENSITIVITY TEST (3 TRICKY TICKETS)")
    print("#" * 78)

    tricky_tickets = [
        {
            "ticket_id": "SENS-01",
            "customer_email": "arjun.mehta@example.com",
            "order_id": "A125",
            "subject": "Return opened monitor + refund processing time",
            "body": (
                "If I open my $340 monitor (order A125) and decide to return it for buyer's remorse, "
                "what restocking or return shipping fees apply and how many business days does the refund take?"
            ),
        },
        {
            "ticket_id": "SENS-02",
            "customer_email": "arjun.mehta@example.com",
            "order_id": "A123",
            "subject": "Cancel in-transit order or change address",
            "body": (
                "My keyboard (order A123) is already in transit. Can I cancel it right now or change "
                "the delivery address, and what happens if it gets lost in transit?"
            ),
        },
        {
            "ticket_id": "SENS-03",
            "customer_email": "priya.nair@example.com",
            "order_id": "A124",
            "subject": "Liquid spill warranty vs return window",
            "body": (
                "I spilled coffee on my USB-C dock (order A124) 2 days after delivery. "
                "Is water damage covered under warranty, or can I return it for a free replacement?"
            ),
        },
    ]

    comparison = []
    for ticket in tricky_tickets:
        print(f"\n--- Comparing {ticket['ticket_id']}: {ticket['subject']} ---")
        row = {"ticket_id": ticket["ticket_id"], "subject": ticket["subject"]}
        for k in (1, 3):
            set_forced_top_k(k)
            res = triage_ticket(ticket, max_rounds=MAX_TOOL_ROUNDS, silent=True)
            row[f"top_k_{k}"] = {
                "retrieved_chunks": res["retrieved_chunks"],
                "draft_reply": res["draft_reply"],
            }
            print(f"\n  [top_k={k}] Retrieved Chunks: {res['retrieved_chunks']}")
            print(f"  [top_k={k}] Reply:\n{res['draft_reply']}")
        comparison.append(row)

    set_forced_top_k(None)
    with open("top_k_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print("\nSaved top_k comparison report -> top_k_comparison.json")


def main():
    start_time = time.perf_counter()

    # Step 1: Build or load cached policy vector index
    index_stats = load_or_build_index(verbose=True)

    # Step 2: Run full ticket batch
    with open("tickets.json", "r", encoding="utf-8") as f:
        tickets = json.load(f)

    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(triage_ticket, ticket, MAX_TOOL_ROUNDS)
            for ticket in tickets
        ]
        for future in as_completed(futures):
            results.append(future.result())

    results.sort(key=lambda r: r["ticket_id"])

    with open("triage_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    elapsed = time.perf_counter() - start_time
    total = len(results)
    rag_count = sum(1 for r in results if r["used_rag"])
    escalated_count = sum(1 for r in results if r["escalated"])
    multi_tool_count = sum(1 for r in results if r["unique_tools_count"] >= 2)
    categories = {}
    for r in results:
        cat = r["category"]
        categories[cat] = categories.get(cat, 0) + 1

    print("\n" + "=" * 78)
    print("WEEK 3 POLICY-GROUNDED TRIAGE SUMMARY REPORT")
    print("=" * 78)
    print(f"RAG Vector Index        : {index_stats['total_chunks']} chunks ({index_stats['cache_hits']} cached, {index_stats['newly_embedded']} embedded)")
    print(f"Total Tickets Processed : {total}")
    print(f"Tickets Using RAG Tool  : {rag_count}/{total}")
    print(f"Multi-Tool Tickets (2+) : {multi_tool_count}/{total}")
    print(f"Escalated to Human      : {escalated_count}/{total} ({(escalated_count / total) * 100:.1f}%)")
    print(f"Category Breakdown      : {json.dumps(categories)}")
    print(f"Batch Execution Time    : {elapsed:.1f}s (concurrency={MAX_WORKERS})")
    print("Saved detailed results  : triage_results.json")

    # Step 3: Stretch goal sensitivity test
    run_top_k_sensitivity_test()


if __name__ == "__main__":
    main()