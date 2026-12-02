"""Verify the running web chat using a temporary test plan."""
import json
import httpx

with httpx.Client(base_url="http://127.0.0.1:5045", timeout=180) as client:
    assert client.get("/").status_code == 200
    response = client.post("/api/plans", json={"name": "API smoke test"})
    response.raise_for_status()
    plan_id = response.json()["plan_id"]
    try:
        response = client.post(f"/api/plans/{plan_id}/conversations", json={"title": "API smoke test"})
        response.raise_for_status()
        conv_id = response.json()["conversation_id"]
        response = client.post(f"/api/conversations/{conv_id}/messages", json={"content": "Reply with OK only."})
        response.raise_for_status()
        assert "event: done" in response.text and "event: error" not in response.text, response.text
        status = client.get("/api/status").json()
        assert status["main_ready"] and not status["error"], status
        print("PASS: homepage, database, memory, web chat SSE, remote model")
        print(json.dumps(status))
    finally:
        client.delete(f"/api/plans/{plan_id}").raise_for_status()
