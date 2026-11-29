import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import TOOL_DECLARATIONS, TOOL_REGISTRY

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env file.")

client = genai.Client(api_key=API_KEY)
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """You are TicketPilot, an autonomous customer support triage agent.

Follow these strict rules for EVERY ticket:
1. Always call `classify_ticket_category` first using the ticket's subject and body.
2. If an order ID is mentioned and the customer asks about delivery/status, call `lookup_order_status`.
3. Always check BOTH `lookup_order_status` AND `check_refund_eligibility` before replying about any refund, cancellation, or return.
4. If the customer asks about their orders without giving an order ID, call `lookup_customer` using their email, then call `lookup_order_status` for each returned order ID.
5. If the ticket involves fraud, unauthorized charges, legal threats, enterprise B2B/MSA negotiations, or anything you cannot resolve with certainty, call `escalate_to_human` with a clear reason.
6. Never fabricate order data. If a lookup returns `found: false`, report that honestly.

When you have gathered all required tool context, respond cleanly with:
Category: <billing|shipping|bug|other>
Draft Reply: <short, polite, grounded customer reply>
"""

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    temperature=0.0,
)


def generate_with_fallback(contents, config, retries=3):
    last_error = None
    for model_id in FALLBACK_MODELS:
        for attempt in range(retries):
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
                    wait = 12 * (attempt + 1)
                    print(f"  [WARN] {model_id} rate-limited (429, attempt {attempt + 1}). Waiting {wait}s...")
                    time.sleep(wait)
                elif "503" in err_str:
                    wait = 4 * (attempt + 1)
                    print(f"  [WARN] {model_id} busy (503, attempt {attempt + 1}). Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        print(f"  [INFO] Falling back from {model_id} to next model...")
    raise last_error


def triage_ticket(ticket: dict, max_rounds: int = MAX_TOOL_ROUNDS) -> dict:
    ticket_id = ticket["ticket_id"]
    print("\n" + "=" * 76)
    print(f"TICKET {ticket_id} | From: {ticket['customer_email']} | Subject: {ticket['subject']}")
    print("=" * 76)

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
    detected_category = "unknown"
    escalated = False
    hit_safety_cap = False
    final_reply = ""

    for round_num in range(1, max_rounds + 1):
        response = generate_with_fallback(contents=contents, config=config)
        candidate = response.candidates[0]
        contents.append(candidate.content)

        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call is not None
        ]

        if not function_calls:
            final_reply = response.text.strip()
            break

        tool_response_parts = []
        for fn_call in function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args)
            tools_called.append(fn_name)

            print(f"  [Round {round_num}] Tool Call -> {fn_name}({json.dumps(fn_args)})")

            target_fn = TOOL_REGISTRY.get(fn_name)
            result = (
                target_fn(**fn_args)
                if target_fn
                else {"error": f"Unknown tool '{fn_name}'"}
            )
            print(f"  [Round {round_num}] Tool Output -> {json.dumps(result)}")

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
        print(f"  [WARNING] Safety cap reached ({max_rounds} tool-call rounds) for {ticket_id}! Stopping loop.")
        final_reply = (
            "Category: other\n"
            "Draft Reply: This ticket requires manual review because the automated triage loop hit its safety cap."
        )

    print(f"\n  [CATEGORY]: {detected_category}")
    print(f"  [TOOLS CALLED]: {tools_called}")
    print(f"  [ESCALATED]: {escalated}")
    print(f"  [FINAL OUTPUT]:\n{final_reply}")

    return {
        "ticket_id": ticket_id,
        "subject": ticket["subject"],
        "category": detected_category,
        "tools_called": tools_called,
        "unique_tools_count": len(set(tools_called)),
        "escalated": escalated,
        "hit_safety_cap": hit_safety_cap,
        "draft_reply": final_reply,
    }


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


def main():
    with open("tickets.json", "r", encoding="utf-8") as f:
        tickets = json.load(f)

    results = []
    for i, ticket in enumerate(tickets):
        result = triage_ticket(ticket, max_rounds=MAX_TOOL_ROUNDS)
        results.append(result)
        if i < len(tickets) - 1:
            time.sleep(4)

    with open("triage_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    total = len(results)
    escalated_count = sum(1 for r in results if r["escalated"])
    multi_tool_count = sum(1 for r in results if r["unique_tools_count"] >= 2)
    categories = {}
    for r in results:
        cat = r["category"]
        categories[cat] = categories.get(cat, 0) + 1

    print("\n" + "=" * 76)
    print("WEEK 2 TRIAGE SUMMARY REPORT")
    print("=" * 76)
    print(f"Total Tickets Processed : {total}")
    print(f"Multi-Tool Tickets (2+) : {multi_tool_count}/{total}")
    print(f"Escalated to Human      : {escalated_count}/{total} ({(escalated_count / total) * 100:.1f}%)")
    print(f"Category Breakdown      : {json.dumps(categories)}")
    print("Saved detailed results  : triage_results.json")

    time.sleep(4)
    verify_safety_cap()


if __name__ == "__main__":
    main()