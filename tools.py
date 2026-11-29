from google.genai import types
from rag import search_policy_docs

ORDERS_DB = {
    "A123": {
        "order_id": "A123",
        "customer_email": "arjun.mehta@example.com",
        "item": "Mechanical Keyboard (Keychron K2)",
        "status": "In Transit",
        "carrier": "BlueDart",
        "tracking_number": "BD99812734",
        "estimated_delivery": "2026-11-30",
        "days_since_delivery": None,
        "amount_usd": 89.00,
    },
    "A124": {
        "order_id": "A124",
        "customer_email": "priya.nair@example.com",
        "item": "USB-C Docking Station",
        "status": "Delivered",
        "carrier": "Delhivery",
        "tracking_number": "DL44510922",
        "delivered_on": "2026-11-26",
        "days_since_delivery": 2,
        "amount_usd": 65.00,
    },
    "A125": {
        "order_id": "A125",
        "customer_email": "arjun.mehta@example.com",
        "item": "27-inch 4K IPS Monitor",
        "status": "Processing",
        "carrier": "Pending Assignment",
        "estimated_delivery": "2026-12-03",
        "days_since_delivery": None,
        "amount_usd": 340.00,
    },
    "A126": {
        "order_id": "A126",
        "customer_email": "rahul.verma@example.com",
        "item": "Noise-Cancelling Headphones",
        "status": "Cancelled",
        "refund_status": "Completed",
        "days_since_delivery": None,
        "amount_usd": 199.00,
    },
    "A127": {
        "order_id": "A127",
        "customer_email": "sneha.iyer@example.com",
        "item": "Ergonomic Laptop Stand",
        "status": "Out for Delivery",
        "carrier": "BlueDart",
        "tracking_number": "BD99819001",
        "estimated_delivery": "2026-11-28",
        "days_since_delivery": None,
        "amount_usd": 45.00,
    },
    "A128": {
        "order_id": "A128",
        "customer_email": "vikram.rao@example.com",
        "item": "4K Streaming Webcam",
        "status": "Delivered",
        "carrier": "Delhivery",
        "tracking_number": "DL11200891",
        "delivered_on": "2026-09-20",
        "days_since_delivery": 69,
        "amount_usd": 120.00,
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
    "vikram.rao@example.com": {
        "customer_id": "CUST-005",
        "name": "Vikram Rao",
        "email": "vikram.rao@example.com",
        "tier": "Standard",
        "order_ids": ["A128"],
    },
}


def lookup_order_status(order_id: str) -> dict:
    """Look up the current shipping and delivery status of an order by its order ID."""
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
    """Look up a customer profile and list of order IDs by email address."""
    normalized_email = email.strip().lower()
    customer = CUSTOMERS_DB.get(normalized_email)
    if not customer:
        return {
            "found": False,
            "email": normalized_email,
            "error": f"No customer record found for '{normalized_email}'.",
        }
    return {"found": True, "customer": customer}


def classify_ticket_category(text: str) -> dict:
    """Classify a support ticket into billing, shipping, bug, or other using keyword rules."""
    lowered = text.lower()
    rules = {
        "billing": [
            "refund", "charge", "charged", "invoice", "invoicing", "billing",
            "credit card", "payment", "return", "fraud", "cancel", "discount", "price",
        ],
        "shipping": [
            "ship", "shipping", "delivery", "deliver", "arriving", "arrive",
            "tracking", "carrier", "transit", "package", "where is my", "order",
        ],
        "bug": [
            "bug", "crash", "crashes", "error", "500", "freeze", "freezes",
            "broken", "flicker", "flickers", "glitch", "button",
        ],
    }

    scores = {}
    matched = {}
    for category, keywords in rules.items():
        hits = [kw for kw in keywords if kw in lowered]
        scores[category] = len(hits)
        matched[category] = hits

    best_category = max(scores, key=scores.get)
    if scores[best_category] == 0:
        return {"category": "other", "matched_keywords": []}

    return {
        "category": best_category,
        "matched_keywords": matched[best_category],
    }


def check_refund_eligibility(order_id: str) -> dict:
    """Check whether an order is eligible for a refund based on status and our 30-day return window."""
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if not order:
        return {
            "found": False,
            "eligible": False,
            "order_id": normalized_id,
            "reason": f"Order '{normalized_id}' was not found.",
        }

    status = order["status"]
    if status == "Cancelled":
        return {
            "found": True,
            "eligible": False,
            "order_id": normalized_id,
            "reason": f"Order is already cancelled. Refund status: {order.get('refund_status', 'Unknown')}.",
        }
    if status == "Processing":
        return {
            "found": True,
            "eligible": True,
            "order_id": normalized_id,
            "reason": "Order has not shipped yet and is eligible for immediate cancellation and full refund.",
        }
    if status in ("In Transit", "Out for Delivery"):
        return {
            "found": True,
            "eligible": True,
            "order_id": normalized_id,
            "reason": "Eligible for a full refund within 30 days once delivered.",
        }
    if status == "Delivered":
        days = order.get("days_since_delivery", 999)
        if days <= 30:
            return {
                "found": True,
                "eligible": True,
                "order_id": normalized_id,
                "reason": f"Delivered {days} days ago (within the 30-day return window).",
            }
        return {
            "found": True,
            "eligible": False,
            "order_id": normalized_id,
            "reason": f"Delivered {days} days ago, which exceeds the 30-day refund window.",
        }

    return {
        "found": True,
        "eligible": False,
        "order_id": normalized_id,
        "reason": "Order state requires manual billing review.",
    }


def escalate_to_human(reason: str) -> dict:
    """Escalate a ticket to a human support specialist when the agent cannot resolve it safely or confidently."""
    return {
        "escalated": True,
        "queue": "tier-2-human-support",
        "reason": reason,
        "status": "Queued for immediate specialist review",
    }


TOOL_REGISTRY = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
}

TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="classify_ticket_category",
        description="Classify a support ticket into 'billing', 'shipping', 'bug', or 'other'. Call this first for every ticket.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "text": types.Schema(
                    type=types.Type.STRING,
                    description="The ticket subject and body text combined.",
                )
            },
            required=["text"],
        ),
    ),
    types.FunctionDeclaration(
        name="search_policy_docs",
        description=(
            "Search TicketPilot's official internal policy documents (refunds, restocking fees, shipping, "
            "cancellations, warranties, escalations). ALWAYS call this before drafting any reply that mentions "
            "a refund, fee, deadline, warranty, shipping rule, or policy."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "query": types.Schema(
                    type=types.Type.STRING,
                    description="Focused natural-language search query describing the policy rule needed.",
                ),
                "top_k": types.Schema(
                    type=types.Type.INTEGER,
                    description="Number of top policy chunks to retrieve (default 3).",
                ),
            },
            required=["query"],
        ),
    ),
    types.FunctionDeclaration(
        name="lookup_order_status",
        description="Look up the current shipping and delivery status of an order by its exact order ID (e.g., A123).",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "order_id": types.Schema(
                    type=types.Type.STRING,
                    description="The unique alphanumeric order ID, such as 'A123'.",
                )
            },
            required=["order_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="lookup_customer",
        description="Look up a customer's profile and list of order IDs using their email address when no order ID is provided.",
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
    types.FunctionDeclaration(
        name="check_refund_eligibility",
        description="Check if an order is eligible for a refund or return under our 30-day policy. Always call this before answering any refund or return question.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "order_id": types.Schema(
                    type=types.Type.STRING,
                    description="The order ID to check for refund eligibility.",
                )
            },
            required=["order_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="escalate_to_human",
        description=(
            "Escalate a ticket to a human specialist. Use this for legal threats, suspected fraud/double-charging, "
            "enterprise B2B contract/MSA requests, or whenever you lack confidence to resolve the issue."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "reason": types.Schema(
                    type=types.Type.STRING,
                    description="Clear explanation of why human intervention is required.",
                )
            },
            required=["reason"],
        ),
    ),
]