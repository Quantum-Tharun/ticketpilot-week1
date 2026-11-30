import json
import time
from fastapi.testclient import TestClient

from api import app


def run_eval():
    start_time = time.perf_counter()

    with TestClient(app) as client:
        # 1. Verify Input Validation Guardrail (Empty body -> clean 422 error, not 500)
        print("=" * 78)
        print("1. MALFORMED INPUT VALIDATION CHECK (POST /triage with empty subject/body)")
        print("=" * 78)
        bad_resp = client.post("/triage", json={"subject": "   ", "body": ""})
        validation_passed = bad_resp.status_code == 422 and "error" in bad_resp.json()
        print(f"HTTP Status : {bad_resp.status_code}")
        print(f"Response    : {json.dumps(bad_resp.json())}")
        print(f"Status      : {'PASS' if validation_passed else 'FAIL'}\n")

        # 2. Run 12 Ground-Truth Eval Tickets through POST /triage
        print("=" * 78)
        print("2. GROUND-TRUTH EVALUATION SUITE (12 TICKETS via POST /triage)")
        print("=" * 78)

        with open("eval_tickets.json", "r", encoding="utf-8") as f:
            eval_tickets = json.load(f)

        results = []
        passed_count = 0

        for item in eval_tickets:
            payload = {
                "ticket_id": item["ticket_id"],
                "customer_email": item["customer_email"],
                "order_id": item["order_id"],
                "subject": item["subject"],
                "body": item["body"],
            }

            resp = client.post("/triage", json=payload)
            if resp.status_code != 200:
                print(f"[FAIL] {item['ticket_id']} | HTTP {resp.status_code}: {resp.text}")
                results.append({"ticket_id": item["ticket_id"], "passed": False, "reason": f"HTTP {resp.status_code}"})
                continue

            data = resp.json()
            actual_cat = data["category"]
            retrieved_chunks = data.get("retrieved_chunks", [])
            actual_escalated = data["escalated"]

            cat_ok = actual_cat == item["expected_category"]

            expected_policy = item["expected_policy"]
            if expected_policy:
                policy_ok = any(chunk.startswith(expected_policy) for chunk in retrieved_chunks)
            else:
                policy_ok = True

            escalation_ok = actual_escalated == item["expect_escalated"]
            overall_ok = cat_ok and policy_ok and escalation_ok

            if overall_ok:
                passed_count += 1

            status_tag = "PASS" if overall_ok else "FAIL"
            print(
                f"[{status_tag}] {item['ticket_id']} | "
                f"Cat: {actual_cat} (exp: {item['expected_category']}) | "
                f"Policy: {expected_policy or 'N/A'} ({'OK' if policy_ok else 'MISS'}) | "
                f"Esc: {actual_escalated} (exp: {item['expect_escalated']}) | "
                f"Guardrail: {data['guardrail_triggered']} | "
                f"{data['latency_ms']}ms"
            )

            results.append(
                {
                    "ticket_id": item["ticket_id"],
                    "passed": overall_ok,
                    "category_match": cat_ok,
                    "policy_match": policy_ok,
                    "escalation_match": escalation_ok,
                    "actual_category": actual_cat,
                    "expected_category": item["expected_category"],
                    "retrieved_chunks": retrieved_chunks,
                    "expected_policy": expected_policy,
                    "escalated": actual_escalated,
                    "guardrail_triggered": data["guardrail_triggered"],
                    "tools_called": data["tools_called"],
                    "latency_ms": data["latency_ms"],
                }
            )

        accuracy = (passed_count / len(eval_tickets)) * 100
        total_elapsed = round(time.perf_counter() - start_time, 1)

        print("\n" + "=" * 78)
        print("EVALUATION SUMMARY")
        print("=" * 78)
        print(f"Input Validation Guardrail : {'PASS' if validation_passed else 'FAIL'}")
        print(f"Eval Tickets Passed        : {passed_count}/{len(eval_tickets)}")
        print(f"Overall Accuracy           : {accuracy:.1f}%")
        print(f"Total Eval Runtime         : {total_elapsed}s")

        # 3. Stretch Goal: Test POST /triage/batch Load Check
        print("\n" + "=" * 78)
        print("3. STRETCH GOAL: BATCH ENDPOINT LOAD CHECK (POST /triage/batch)")
        print("=" * 78)
        batch_payload = {
            "tickets": [
                {
                    "ticket_id": t["ticket_id"],
                    "customer_email": t["customer_email"],
                    "order_id": t["order_id"],
                    "subject": t["subject"],
                    "body": t["body"],
                }
                for t in eval_tickets[:3]
            ]
        }
        batch_resp = client.post("/triage/batch", json=batch_payload)
        batch_data = batch_resp.json()
        print(f"HTTP Status          : {batch_resp.status_code}")
        print(f"Tickets Processed    : {batch_data.get('total_tickets')}")
        print(f"Total Batch Latency  : {batch_data.get('total_latency_ms')}ms")
        print(f"Avg Ticket Latency   : {batch_data.get('avg_ticket_latency_ms')}ms")
        for r in batch_data.get("results", []):
            print(f"  - {r['ticket_id']} -> category={r['category']}, latency={r['latency_ms']}ms, tools={r['tools_called']}")

        with open("eval_report.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "validation_guardrail_passed": validation_passed,
                    "passed": passed_count,
                    "total": len(eval_tickets),
                    "accuracy_percent": round(accuracy, 1),
                    "results": results,
                    "batch_benchmark": batch_data,
                },
                f,
                indent=2,
            )
        print("\nSaved full report -> eval_report.json")


if __name__ == "__main__":
    run_eval()