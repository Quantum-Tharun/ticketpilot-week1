import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env file.")

client = genai.Client(api_key=API_KEY)
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

ORDERS_DB = {
    "A123": {
        "order_id": "A123",
        "customer_email": "arjun.mehta@example.com",
        "item": "Mechanical Keyboard (Keychron K2)",
        "status": "In Transit",
        "carrier": "BlueDart",
        "tracking_number": "BD99812734",
        "estimated_delivery": "2026-11-30",
    },
    "A124": {
        "order_id": "A124",
        "customer_email": "priya.nair@example.com",
        "item": "USB-C Docking Station",
        "status": "Delivered",
        "carrier": "Delhivery",
        "tracking_number": "DL44510922",
        "delivered_on": "2026-11-26",
    },
    "A125": {
        "order_id": "A125",
        "customer_email": "arjun.mehta@example.com",
        "item": "27-inch 4K IPS Monitor",
        "status": "Processing",
        "carrier": "Pending Assignment",
        "estimated_delivery": "2026-12-03",
    },
    "A126": {
        "order_id": "A126",
        "customer_email": "rahul.verma@example.com",
        "item": "Noise-Cancelling Headphones",
        "status": "Cancelled",
        "refund_status": "Completed",
    },
    "A127": {
        "order_id": "A127",
        "customer_email": "sneha.iyer@example.com",
        "item": "Ergonomic Laptop Stand",
        "status": "Out for Delivery",
        "carrier": "BlueDart",
        "tracking_number": "BD99819001",
        "estimated_delivery": "2026-11-28",
    },
}

CUSTOMERS_DB = {
    "arjun.mehta@example.com": {
        "customer_id": "CUST-001",
        "name": "Arjun Mehta",
        "email": "arjun.mehta@example.com",
        "tier": "Gold",
        "order_ids": ["A123", "A125"],
    },
    "priya.nair@example.com": {
        "customer_id": "CUST-002",
        "name": "Priya Nair",
        "email": "priya.nair@example.com",
        "tier": "Standard",
        "order_ids": ["A124"],
    },
    "rahul.verma@example.com": {
        "customer_id": "CUST-003",
        "name": "Rahul Verma",
        "email": "rahul.verma@example.com",
        "tier": "Silver",
        "order_ids": ["A126"],
    },
    "sneha.iyer@example.com": {
        "customer_id": "CUST-004",
        "name": "Sneha Iyer",
        "email": "sneha.iyer@example.com",
        "tier": "Gold",
        "order_ids": ["A127"],
    },
}


def lookup_order_status(order_id: str) -> dict:
    """Look up the current shipping and delivery status of a customer order by its exact order ID (e.g., 'A123')."""
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if not order:
        return {
            "found": False,
            "order_id": normalized_id,
            "error": f"Order '{normalized_id}' was not found in the database.",
        }
    return {"found": True, "order": order}


def lookup_customer(email: str) -> dict:
    """Look up a customer profile, loyalty tier, and associated order IDs using their email address."""
    normalized_email = email.strip().lower()
    customer = CUSTOMERS_DB.get(normalized_email)
    if not customer:
        return {
            "found": False,
            "email": normalized_email,
            "error": f"No customer record found for '{normalized_email}'.",
        }
    return {"found": True, "customer": customer}


TOOL_REGISTRY = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}

tool_declarations = [
    types.FunctionDeclaration(
        name="lookup_order_status",
        description="Look up the current shipping and delivery status of an order by its order ID (e.g., A123).",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "order_id": types.Schema(
                    type=types.Type.STRING,
                    description="The unique alphanumeric order identifier, such as 'A123'.",
                )
            },
            required=["order_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="lookup_customer",
        description="Look up a customer's account details and list of order IDs by their email address.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "email": types.Schema(
                    type=types.Type.STRING,
                    description="The customer's registered email address.",
                )
            },
            required=["email"],
        ),
    ),
]

config = types.GenerateContentConfig(
    system_instruction=(
        "You are TicketPilot, a precise customer support triage agent. "
        "Always verify order and customer details using the provided tools before answering. "
        "Never guess or fabricate order statuses. If a tool returns 'found: False', state clearly that the record does not exist."
    ),
    tools=[types.Tool(function_declarations=tool_declarations)],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    temperature=0.0,
)


def generate_with_fallback(contents, config, retries=2):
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
                if "503" in str(e) or "429" in str(e):
                    wait = 2 * (attempt + 1)
                    print(f"[WARN] {model_id} busy (attempt {attempt + 1}). Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        print(f"[INFO] Falling back from {model_id} to next model...")
    raise last_error


def run_agent(user_query: str) -> None:
    print("=" * 72)
    print(f"USER QUERY: {user_query}")
    print("=" * 72)

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_query)],
        )
    ]

    step = 1
    while True:
        response = generate_with_fallback(contents=contents, config=config)

        candidate = response.candidates[0]
        contents.append(candidate.content)

        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call is not None
        ]

        if not function_calls:
            print(f"\n[FINAL ASSISTANT RESPONSE]\n{response.text}\n")
            break

        tool_response_parts = []
        for fn_call in function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args)

            print(f"\n[STEP {step} - RAW LLM TOOL CALL]")
            print(json.dumps({"tool_name": fn_name, "arguments": fn_args}, indent=2))

            target_fn = TOOL_REGISTRY.get(fn_name)
            result = (
                target_fn(**fn_args)
                if target_fn
                else {"error": f"Unknown tool '{fn_name}'"}
            )

            print(f"[STEP {step} - TOOL EXECUTION OUTPUT]")
            print(json.dumps(result, indent=2))

            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response=result,
                )
            )
            step += 1

        contents.append(types.Content(role="user", parts=tool_response_parts))


if __name__ == "__main__":
    # Test 1: Known Order ID (Core Requirement)
    run_agent("What's the status of order A123?")

    # Test 2: Unknown Order ID (Honest Negative Handling)
    run_agent("Can you check order Z999 for me?")

    # Test 3: Multi-Tool Chaining (Stretch Goal)
    run_agent(
        "Check the account for arjun.mehta@example.com and tell me the shipping status of all his orders."
    )