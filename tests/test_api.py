from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import create_app


def test_api_endpoints():
    app = create_app(project_root=PROJECT_ROOT)
    client = app.test_client()

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert b"AI MODEL ARENA" in r_root.data

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    status_json = r_status.get_json()
    assert status_json["dataset_ready"] is True
    assert status_json["total_competitors"] == 6

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    assert len(r_models.get_json()["models"]) == 6

    r_results = client.get("/api/results")
    assert r_results.status_code == 200
    assert "competitors" in r_results.get_json()

    r_lb = client.get("/api/leaderboard")
    assert r_lb.status_code == 200
    assert "leaderboard" in r_lb.get_json()

    r_one = client.get("/api/model/chatgpt")
    assert r_one.status_code == 200
    assert r_one.get_json()["ai_key"] == "chatgpt"

    r_missing = client.get("/api/model/nonexistent")
    assert r_missing.status_code == 404

    missing_submission = client.post("/api/generate-submission", json={"ai_name": "antigravity"})
    assert missing_submission.status_code == 400
    assert "Cannot generate submission" in missing_submission.get_json()["error"]

    unknown_run = client.post("/api/run/not-a-competitor")
    assert unknown_run.status_code == 404

