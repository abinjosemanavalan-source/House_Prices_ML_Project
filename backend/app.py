"""
backend/app.py
Flask application serving the AI Model Arena dashboard and REST API.
"""

from __future__ import annotations
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from evaluation.evaluator import ArenaEvaluator
from evaluation.leaderboard import build_leaderboard_rows


def create_app(project_root: Optional[Path] = None) -> Flask:
    root = (
        Path(project_root)
        if project_root is not None
        else Path(__file__).resolve().parent.parent
    )
    frontend_dir = root / "frontend"

    app = Flask(
        __name__,
        static_folder=str(frontend_dir),
        static_url_path="",
    )

    evaluator = ArenaEvaluator(project_root=root)
    job_lock = threading.Lock()
    job_state: Dict[str, Any] = {
        "is_running": False,
        "mode": None,
        "current_model": None,
        "last_error": None,
    }

    def _on_status(ai_key: str, status: str) -> None:
        with job_lock:
            if status == "RUNNING":
                job_state["current_model"] = ai_key
            elif job_state["current_model"] == ai_key:
                job_state["current_model"] = None

    def _run_all_worker() -> None:
        try:
            evaluator.evaluate_all(on_status=_on_status)
        except Exception as exc:
            with job_lock:
                job_state["last_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            with job_lock:
                job_state["is_running"] = False
                job_state["mode"] = None
                job_state["current_model"] = None

    def _run_one_worker(ai_key: str) -> None:
        try:
            evaluator.evaluate_competitor(ai_key=ai_key, on_status=_on_status)
        except Exception as exc:
            with job_lock:
                job_state["last_error"] = f"{type(exc).__name__}: {exc}"
                state = evaluator.load_or_init_state()
                failed = state["competitors"].get(ai_key)
                if failed and failed.get("status") in ("NOT RUN", "RUNNING"):
                    failed["status"] = "FAILED"
                    failed["error"] = job_state["last_error"]
                    evaluator.save_state(state)
        finally:
            with job_lock:
                job_state["is_running"] = False
                job_state["mode"] = None
                job_state["current_model"] = None

    @app.get("/")
    def index():
        return send_from_directory(frontend_dir, "index.html")

    @app.get("/favicon.ico")
    def favicon():
        return "", 204

    @app.get("/api/status")
    def api_status():
        state = evaluator.load_or_init_state()
        comps = state["competitors"]
        train_path = root / "data" / "raw" / "train.csv"
        test_path = root / "data" / "raw" / "test.csv"
        train_ok = train_path.exists()
        test_ok = test_path.exists()
        train_rows = len(pd.read_csv(train_path)) if train_ok else 0
        test_rows = len(pd.read_csv(test_path)) if test_ok else 0

        success_rmses = [
            c["mean_rmse"]
            for c in comps.values()
            if c.get("status") == "SUCCESS" and c.get("mean_rmse") is not None
        ]
        with job_lock:
            running_snapshot = dict(job_state)

        return jsonify(
            {
                "competition": state["competition"],
                "dataset_ready": train_ok and test_ok,
                "train_rows": train_rows,
                "test_rows": test_rows,
                "last_evaluation_time": state.get("last_evaluation_time"),
                "total_evaluation_time_sec": state.get("total_evaluation_time_sec", 0.0),
                "total_competitors": len(comps),
                "models_succeeded": sum(1 for c in comps.values() if c.get("status") == "SUCCESS"),
                "models_failed": sum(1 for c in comps.values() if c.get("status") == "FAILED"),
                "models_not_provided": sum(1 for c in comps.values() if c.get("status") == "NOT PROVIDED"),
                "best_rmse": min(success_rmses) if success_rmses else None,
                "job": running_snapshot,
            }
        )

    @app.get("/api/models")
    def api_models():
        state = evaluator.load_or_init_state()
        return jsonify({"models": list(state["competitors"].values())})

    @app.get("/api/results")
    def api_results():
        state = evaluator.load_or_init_state()
        with job_lock:
            state["job"] = dict(job_state)
        return jsonify(state)

    @app.get("/api/leaderboard")
    def api_leaderboard():
        state = evaluator.load_or_init_state()
        rows = build_leaderboard_rows(state["competitors"])
        return jsonify({"leaderboard": rows})

    @app.get("/api/model/<ai_name>")
    def api_model_detail(ai_name: str):
        state = evaluator.load_or_init_state()
        key = ai_name.lower()
        if key not in state["competitors"]:
            return jsonify({"error": f"Unknown competitor '{ai_name}'"}), 404
        return jsonify(state["competitors"][key])

    @app.post("/api/run-all")
    def api_run_all():
        with job_lock:
            if job_state["is_running"]:
                return (
                    jsonify(
                        {
                            "error": "An evaluation job is already running.",
                            "job": dict(job_state),
                        }
                    ),
                    409,
                )
            job_state["is_running"] = True
            job_state["mode"] = "run-all"
            job_state["current_model"] = None
            job_state["last_error"] = None

        t = threading.Thread(target=_run_all_worker, daemon=True)
        t.start()
        return jsonify({"message": "Started full Arena evaluation.", "status": "RUNNING"}), 202

    @app.post("/api/run/<ai_name>")
    def api_run_one(ai_name: str):
        key = ai_name.lower()
        state = evaluator.load_or_init_state()
        if key not in state["competitors"]:
            return jsonify({"error": f"Unknown competitor '{ai_name}'"}), 404

        with job_lock:
            if job_state["is_running"]:
                return (
                    jsonify(
                        {
                            "error": "An evaluation job is already running.",
                            "job": dict(job_state),
                        }
                    ),
                    409,
                )
            job_state["is_running"] = True
            job_state["mode"] = f"run-{key}"
            job_state["current_model"] = key
            job_state["last_error"] = None

        t = threading.Thread(target=_run_one_worker, args=(key,), daemon=True)
        t.start()
        return jsonify({"message": f"Started evaluation for {key}.", "status": "RUNNING"}), 202

    @app.post("/api/generate-submission")
    def api_generate_submission():
        payload = request.get_json(silent=True) or {}
        ai_key = (payload.get("ai_name") or payload.get("ai_key") or "best").lower()

        if ai_key == "best":
            state = evaluator.load_or_init_state()
            lb = build_leaderboard_rows(state["competitors"])
            ranked = [r for r in lb if r.get("rank") is not None]
            if not ranked:
                return jsonify({"error": "No successfully evaluated models available yet."}), 400
            ai_key = ranked[0]["ai_key"]

        try:
            info = evaluator.generate_submission(ai_key)
            info["download_url"] = f"/api/download-submission/{info['filename']}"
            return jsonify(info), 200
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

    @app.get("/api/download-submission/<filename>")
    def api_download_submission(filename: str):
        safe_name = Path(filename).name
        if not safe_name.endswith("_submission.csv"):
            return jsonify({"error": "Invalid submission filename."}), 400
        sub_dir = root / "outputs" / "submissions"
        target = sub_dir / safe_name
        if not target.exists():
            return jsonify({"error": "Submission file not found."}), 404
        return send_from_directory(sub_dir, safe_name, as_attachment=True)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)

