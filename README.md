# TicketPilot — Week 1: Tool-Calling LLM Agent

A Python tool-calling customer support triage agent built with the **Google Gemini API (`google-genai`)** for Week 1 of the **SkillMe AI Engineer Virtual Internship**.

## What is a Tool Call?
Instead of relying solely on pre-trained text generation (which causes hallucinations on private data), **tool calling (function calling)** allows an LLM to output a structured JSON request specifying a local Python function and arguments. The application executes that function against live data and feeds the result back to the model to synthesize a grounded, accurate response.

## Features Implemented
- **Explicit Tool-Calling Loop:** Disables automatic SDK execution to inspect and log raw `function_call` payloads and tool outputs at every turn.
- **Core Tool (`lookup_order_status`):** Queries order status, carrier, tracking ID, and delivery estimates.
- **Stretch Goal (`lookup_customer`):** Enables multi-step tool chaining—resolving a customer's email to their order IDs and sequentially querying each order's shipping status.
- **Zero-Secret Hygiene:** API credentials are isolated in `.env` and excluded via `.gitignore`.

## Setup & Run

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd ticketpilot-week1