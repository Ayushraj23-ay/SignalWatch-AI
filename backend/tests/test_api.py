"""Integration: upload -> run -> clusters -> timeline -> alerts -> review -> export."""
from datetime import datetime, timedelta, timezone

from conftest import make_csv


def demo_csv() -> bytes:
    rows, start = [], datetime(2026, 1, 1, tzinfo=timezone.utc)
    bg = ["the app is slow to load", "app pages load very slowly", "delivery is late again", "my parcel delivery is delayed"]
    inc = ["payment successful but order not placed", "money debited but order not created", "paid but no order was placed"]
    for d in range(30):
        for i, t in enumerate(bg):
            rows.append(f"{t} {d},{(start + timedelta(days=d, hours=i)).isoformat()},app")
        if d >= 25:
            for j in range(12):
                rows.append(f"{inc[j % 3]} #{d}-{j},{(start + timedelta(days=d, hours=j, minutes=5)).isoformat()},ticket")
    rows.append(",2026-01-05T00:00:00Z,app")  # rejected: empty text
    return make_csv(rows)


CONFIG = {"embedding_model": "tfidf",
          "clustering": {"method": "threshold", "min_cluster_size": 5, "distance_threshold": 0.7},
          "detector": {"name": "robust_mad", "min_history": 5, "min_count": 3}}


def upload(client, data=None, name="demo.csv"):
    return client.post("/api/datasets/upload", files={"file": (name, data or demo_csv(), "text/csv")}, data={"name": "demo"})


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_upload_errors_are_clear(client):
    r = upload(client, b"foo,bar\n1,2\n")
    assert r.status_code == 422 and r.json()["detail"]["code"] == "MISSING_COLUMNS"
    r = upload(client, make_csv(["x,2026-01-01T00:00:00Z,a"] * 1), name="evil.exe")
    assert r.json()["detail"]["code"] == "UNSUPPORTED_FILE_TYPE"
    r = upload(client, b"text,timestamp\n" + b"a" * 300000 + b",2026-01-01T00:00:00Z\n")
    assert r.json()["detail"]["code"] == "FILE_TOO_LARGE"
    r = upload(client, make_csv(["hello,bad-date,a"]))
    assert r.json()["detail"]["code"] == "NO_VALID_ROWS"
    assert client.get("/api/datasets/99999").status_code == 404


def test_full_workflow(client):
    r = upload(client)
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["quality_report"]["rejected"] == 1 and ds["quality_report"]["reasons"] == {"EMPTY_TEXT": 1}

    r = client.post("/api/runs", json={"dataset_id": ds["id"], "config": CONFIG})
    assert r.status_code == 202
    run_id = r.json()["id"]
    run = client.get(f"/api/runs/{run_id}").json()  # TestClient runs background tasks before returning
    assert run["status"] == "completed", run
    assert run["model_id"].startswith("tfidf") and run["config_json"]["pipeline_version"] == "1.0"
    assert run["config_json"]["detector"]["version"] == "1.0"

    # idempotency: same dataset + config returns the same run
    again = client.post("/api/runs", json={"dataset_id": ds["id"], "config": CONFIG})
    assert again.status_code == 200 and again.json()["id"] == run_id

    clusters = client.get(f"/api/runs/{run_id}/clusters?page_size=2").json()
    assert clusters["total"] >= 2 and len(clusters["items"]) <= 2
    cid = clusters["items"][0]["cluster_id"]
    msgs = client.get(f"/api/runs/{run_id}/clusters/{cid}/messages?page=1&page_size=3").json()
    assert len(msgs["items"]) == 3 and msgs["items"][0]["timestamp"].endswith("Z") or "+00:00" in msgs["items"][0]["timestamp"]
    assert client.get(f"/api/runs/{run_id}/clusters/-1/messages").status_code == 200

    tl = client.get(f"/api/runs/{run_id}/timeline", params={"cluster_id": cid}).json()
    assert len(tl) == 30 and all(p["cluster_id"] == cid for p in tl)

    alerts = client.get("/api/alerts", params={"run_id": run_id}).json()
    assert alerts["total"] >= 1
    detail = client.get(f"/api/alerts/{alerts['items'][0]['id']}").json()
    ev = detail["evidence"]
    for key in ("window_start", "window_end", "observed", "baseline", "detector", "representative_messages"):
        assert ev[key] is not None
    assert any("order" in m["text"] for m in ev["representative_messages"])
    assert "root cause" in detail["summary"]["text"] and detail["summary"]["grounding_problems"] == []

    aid = detail["id"]
    r = client.post(f"/api/alerts/{aid}/review", json={"decision": "confirmed", "note": "checked logs", "reviewer": "analyst"})
    assert r.status_code == 201
    persisted = client.get(f"/api/alerts/{aid}").json()  # survives "page reload"
    assert persisted["status"] == "confirmed" and persisted["reviews"][0]["note"] == "checked logs"
    assert client.post(f"/api/alerts/{aid}/review", json={"decision": "maybe"}).status_code == 422
    assert client.get("/api/alerts", params={"status": "confirmed", "run_id": run_id}).json()["total"] == 1

    export = client.get(f"/api/runs/{run_id}/export").json()
    assert export["clusters"] and export["alerts"]
    text = str(export).lower()
    assert "secret" not in text and "database_url" not in text and "sqlite" not in text

    assert client.delete(f"/api/datasets/{ds['id']}").status_code == 204
    assert client.get(f"/api/runs/{run_id}").status_code == 404


def test_failed_run_reports_safe_error(client):
    ds = upload(client).json()
    cfg = {**CONFIG, "clustering": {"method": "threshold", "min_cluster_size": 5}, "window": "hour",
           "detector": {"name": "robust_mad", "window": 400}}
    assert client.post("/api/runs", json={"dataset_id": ds["id"], "config": cfg}).status_code == 422  # validated by Pydantic
    r = client.post("/api/runs", json={"dataset_id": ds["id"], "config": {**CONFIG, "embedding_model": "../../etc/passwd"}})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "INVALID_REQUEST"
    assert client.post("/api/runs", json={"dataset_id": 424242}).status_code == 404
