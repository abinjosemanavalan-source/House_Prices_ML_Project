"""
run_arena.py
Entry point to launch the AI Model Arena Flask dashboard.
"""

from __future__ import annotations
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import create_app


def main() -> None:
    host = "127.0.0.1"
    port = 5000
    print("=" * 60)
    print("  AI MODEL ARENA — House Prices Prediction")
    print(f"  Dashboard URL: http://{host}:{port}")
    print("  Trigger evaluations directly from the dashboard UI.")
    print("=" * 60)
    app = create_app(project_root=PROJECT_ROOT)
    app.run(host=host, port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()

