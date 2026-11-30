from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from rag import load_or_build_index
from triage_agent import MAX_TOOL_ROUNDS, MAX_WORKERS, triage_ticket

app = FastAPI(
    title="TicketPilot Triage API",
    description="Policy-grounded, multi-tool LLM support ticket triage agent with guardrails and batch benchmarking.",
    version="1.0.0",
)

# Basic sliding-window rate limiter (30 requests per 60 seconds per client IP)
RATE_LIMIT_MAX_REQUESTS = 30
RATE_LIMIT_WINDOW_SECONDS = 60
_client_requests: dict[str, deque] = defaultdict(deque)


def _check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    window = _client_requests[client_ip]
    while window and (now - window[0]) > RATE_LIMIT_WINDOW_SECONDS:
        window.popleft()
    if len(window) >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({RATE_LIMIT_MAX_REQUESTS} requests per {RATE_LIMIT_WINDOW_SECONDS}s). Please retry shortly.",
        )
    window.append(now)


@app.on_event("startup")
def startup_event():
    load_or_build_index(verbose=True)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return a clean, readable 422 JSON error for malformed or empty ticket payloads."""
    errors = [
        {"field": " -> ".join(str(loc) for loc in err["loc"]), "message": err["msg"]}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid ticket payload",
            "details": errors,
        },
    )


class TicketRequest(BaseModel):
    ticket_id: Optional[str] = Field(default=None, description="Optional unique ticket identifier")
    customer_email: Optional[str] = Field(default="unknown@example.com", description="Customer email address")
    order_id: Optional[str] = Field(default=None, description="Optional order ID (e.g., A123)")
    subject: str = Field(..., description="Non-empty ticket subject line")
    body: str = Field(..., description="Non-empty ticket body text")

    @field_validator("subject", "body")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Field cannot be empty or whitespace.")
        return value.strip()


class BatchTriageRequest(BaseModel):
    tickets: list[TicketRequest] = Field(..., min_length=1, max_length=25)


@app.get("/health")
def health_check():
    stats = load_or_build_index(verbose=False)
    return {"status": "ok", "rag_index": stats}


@app.post("/triage")
def triage_endpoint(payload: TicketRequest, request: Request):
    client_ip = request.client.host if request.client else "local"
    _check_rate_limit(client_ip)

    try:
        result = triage_ticket(payload.model_dump(), max_rounds=MAX_TOOL_ROUNDS, silent=True)
        return {
            "ticket_id": result["ticket_id"],
            "category": result["category"],
            "policy_sources": result["policy_sources"],
            "retrieved_chunks": result["retrieved_chunks"],
            "draft_reply": result["draft_reply"],
            "tools_called": result["tools_called"],
            "escalated": result["escalated"],
            "guardrail_triggered": result["guardrail_triggered"],
            "guardrail_reason": result["guardrail_reason"],
            "latency_ms": result["latency_ms"],
        }
    except TimeoutError:
        return JSONResponse(
            status_code=504,
            content={"error": "Agent timeout", "message": "The upstream LLM took too long to respond. Please retry."},
        )
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={
                "error": "Triage processing failed safely",
                "message": f"An upstream tool or model error occurred: {type(exc).__name__}",
            },
        )


@app.post("/triage/batch")
def triage_batch_endpoint(payload: BatchTriageRequest, request: Request):
    """Stretch Goal: Batch triage endpoint with total latency and per-ticket timing."""
    client_ip = request.client.host if request.client else "local"
    _check_rate_limit(client_ip)

    batch_start = time.perf_counter()
    results = []

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(triage_ticket, t.model_dump(), MAX_TOOL_ROUNDS, True)
                for t in payload.tickets
            ]
            for future in as_completed(futures):
                res = future.result()
                results.append(
                    {
                        "ticket_id": res["ticket_id"],
                        "category": res["category"],
                        "tools_called": res["tools_called"],
                        "escalated": res["escalated"],
                        "guardrail_triggered": res["guardrail_triggered"],
                        "latency_ms": res["latency_ms"],
                        "draft_reply": res["draft_reply"],
                    }
                )
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={
                "error": "Batch triage failed safely",
                "message": f"An upstream error occurred: {type(exc).__name__}",
            },
        )

    results.sort(key=lambda r: r["ticket_id"])
    total_latency_ms = round((time.perf_counter() - batch_start) * 1000, 1)
    avg_latency_ms = round(sum(r["latency_ms"] for r in results) / len(results), 1)

    return {
        "total_tickets": len(results),
        "total_latency_ms": total_latency_ms,
        "avg_ticket_latency_ms": avg_latency_ms,
        "results": results,
    }