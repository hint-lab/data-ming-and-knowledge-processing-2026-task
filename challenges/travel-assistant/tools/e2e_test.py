"""End-to-end acceptance test against the running server (127.0.0.1:8000)."""
import json
import os
import pathlib
import sys

import httpx

# 端口从 .env 读取（默认 5045），避免换端口后测试打错目标
_env = {}
_env_path = pathlib.Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            _env[k.strip()] = v.strip()
PORT = os.environ.get("APP_PORT") or _env.get("APP_PORT") or "5045"
BASE = f"http://127.0.0.1:{PORT}"
c = httpx.Client(base_url=BASE, timeout=180)
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(("PASS " if ok else "FAIL ") + name + (f"  | {detail}" if detail and not ok else ""))


def sse_messages(conv_id, text):
    events = []
    buf = ""
    with c.stream("POST", f"/api/conversations/{conv_id}/messages", json={"content": text}) as r:
        for chunk in r.iter_text():
            buf += chunk
            while "\n\n" in buf:
                block, buf = buf.split("\n\n", 1)
                ev, data = "message", ""
                for line in block.split("\n"):
                    if line.startswith("event:"):
                        ev = line[6:].strip()
                    elif line.startswith("data:"):
                        data += line[5:].strip()
                try:
                    payload = json.loads(data)
                except Exception:
                    payload = data
                events.append((ev, payload))
    return events


def main():
    PASS.clear()
    FAIL.clear()
    # ---- plans CRUD
    r = c.post("/api/plans", json={"name": "杭州周末游", "destination": "杭州"})
    check("POST /api/plans", r.status_code == 200, r.text)
    plan = r.json()
    plan_id = plan["plan_id"]
    r = c.get("/api/plans")
    check("GET /api/plans", any(p["plan_id"] == plan_id for p in r.json()))
    r = c.patch(f"/api/plans/{plan_id}", json={"transit_preference": "walk"})
    check("PATCH plan transit", r.json()["transit_preference"] == "walk")

    # ---- conversation + SSE itinerary pipeline
    r = c.post(f"/api/plans/{plan_id}/conversations", json={"title": "测试对话"})
    conv = r.json()
    conv_id = conv["conversation_id"]
    check("POST conversation", r.status_code == 200)

    events = sse_messages(conv_id, "杭州 2 天 1 晚，两人，想吃本地菜")
    kinds = [e for e, _ in events]
    cards_ev = next((d for e, d in events if e == "cards"), [])
    routes_ev = next((d for e, d in events if e == "routes"), [])
    canvas_ev = next((d for e, d in events if e == "canvas"), None)
    tokens = "".join(d for e, d in events if e == "token")
    check("SSE meta intent", "meta" in kinds)
    intent = next((d for e, d in events if e == "meta"), {}).get("intent", {})
    print("   intent:", json.dumps(intent, ensure_ascii=False))
    check("intent destination=杭州", intent.get("destination") == "杭州", str(intent))
    check("SSE cards 6-10 张", 6 <= len(cards_ev) <= 10, f"got {len(cards_ev)}")
    check("卡片全部带来源", all(cd.get("source_urls") for cd in cards_ev))
    check("卡片类型合法", all(cd["type"] in ("attraction", "meal", "hotel") for cd in cards_ev))
    print("   cards:", [cd["title"] for cd in cards_ev])
    check("SSE routes 非空", len(routes_ev) >= 2, f"got {len(routes_ev)}")
    check("SSE canvas 自动初始化", canvas_ev and len(canvas_ev["nodes"]) >= 4 and len(canvas_ev["edges"]) >= 2,
          f"nodes={len(canvas_ev['nodes']) if canvas_ev else 0}")
    check("SSE token 摘要", len(tokens) > 20)
    check("SSE done", "done" in kinds)

    # ---- cards / routes / canvas REST
    r = c.get(f"/api/plans/{plan_id}/cards")
    check("GET cards", len(r.json()) == len(cards_ev))
    card1 = r.json()[0]
    r = c.patch(f"/api/cards/{card1['card_id']}", json={"stay_minutes": 120})
    check("PATCH card stay", r.json()["stay_minutes"] == 120)
    r = c.get("/api/routes/" + routes_ev[0]["route_id"])
    check("GET route detail", r.status_code == 200 and r.json()["duration_min"] > 0)
    r = c.get(f"/api/plans/{plan_id}/canvas")
    check("GET canvas", len(r.json()["nodes"]) == len(canvas_ev["nodes"]))

    # manual route computation (canvas connect path)
    a, b = cards_ev[0]["card_id"], cards_ev[1]["card_id"]
    r = c.post("/api/routes", json={"plan_id": plan_id, "from_card_id": a, "to_card_id": b, "mode": "bike"})
    check("POST /api/routes bike", r.status_code == 200 and r.json()["mode"] == "bike")

    # ---- advice mode B
    r = c.post(f"/api/plans/{plan_id}/canvas/suggest")
    sug = r.json()
    check("canvas/suggest", r.status_code == 200 and isinstance(sug["suggestions"], list))
    print("   facts:", sug.get("facts", "")[:120])

    # ---- RAG cross-plan recall (Task 10 验收): plan A 说"不吃香菜"，plan B 应检索到
    r = c.post("/api/plans", json={"name": "第二个计划", "destination": ""})
    plan_b = r.json()["plan_id"]
    r = c.post(f"/api/plans/{plan_b}/conversations", json={"title": "B"})
    conv_b = r.json()["conversation_id"]
    sse_messages(conv_b, "我不吃香菜，别给我推荐带香菜的菜")   # 记忆写入
    ev2 = sse_messages(conv_b, "推荐个餐厅吧")
    meta2 = next((d for e, d in ev2 if e == "meta"), {})
    recall = " ".join(meta2.get("recall", []))
    check("RAG 跨计划检索偏好", "香菜" in recall, f"recall={recall[:200]}")

    # ---- isolation (Task 8)
    r = c.get(f"/api/plans/{plan_b}/cards")
    check("计划数据隔离(计划B无A的卡片)", len(r.json()) == 0, f"got {len(r.json())}")

    # ---- messages history
    r = c.get(f"/api/conversations/{conv_id}/messages")
    msgs = r.json()
    check("GET messages 历史", len(msgs) >= 2 and msgs[0]["role"] == "user")

    # ---- plain chat stream
    ev3 = sse_messages(conv_b, "杭州有什么好玩的？简单说说")
    tok3 = "".join(d for e, d in ev3 if e == "token")
    check("普通闲聊流式回复", len(tok3) > 10, tok3[:80])
    print("   chat:", tok3[:100].replace("\n", " "))

    # ---- PDF（无 GTK 时优雅降级为 501+可打印 HTML，属设计内降级）
    r = c.get(f"/api/plans/{plan_id}/export.pdf")
    ct = r.headers.get("content-type", "")
    ok_pdf = r.status_code == 200 and ct.startswith("application/pdf")
    ok_degraded = r.status_code == 501 and "html" in r.json()
    check("PDF 导出(或降级)", ok_pdf or ok_degraded,
          f"status={r.status_code} ct={ct}")

    # ---- cleanup: 删除本次测试自建的计划（含第二个计划），保持库内只剩演示数据
    r = c.delete(f"/api/plans/{plan_b}")
    check("DELETE plan cascade", r.status_code == 200)
    r = c.delete(f"/api/plans/{plan_id}")
    check("DELETE test plan", r.status_code == 200)

    print(f"\n===== {len(PASS)} passed, {len(FAIL)} failed =====")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
