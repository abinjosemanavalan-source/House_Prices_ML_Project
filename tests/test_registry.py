from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from evaluation.model_registry import discover_competitors, load_competitor_module


AI_MODELS_DIR = PROJECT_ROOT / "ai_models"


def test_discover_all_six_competitors():
    specs = discover_competitors(AI_MODELS_DIR)
    keys = [s.key for s in specs]
    assert keys == ["chatgpt", "gemini", "claude", "deepseek", "antigravity", "github_copilot"]


def test_missing_and_empty_competitors_marked_not_provided():
    specs = {s.key: s for s in discover_competitors(AI_MODELS_DIR)}
    assert specs["antigravity"].provided is False
    assert specs["github_copilot"].provided is False
    with pytest.raises(FileNotFoundError):
        load_competitor_module(specs["antigravity"])
    with pytest.raises(FileNotFoundError):
        load_competitor_module(specs["github_copilot"])


def test_deepseek_standalone_script_is_blocked_before_execution():
    specs = {s.key: s for s in discover_competitors(AI_MODELS_DIR)}
    assert specs["deepseek"].provided is True
    assert "Blocked filesystem side effect" in specs["deepseek"].error
    with pytest.raises(RuntimeError, match="Blocked filesystem side effect"):
        load_competitor_module(specs["deepseek"])


def test_static_safety_review_blocks_network_dynamic_execution_and_writes(tmp_path):
    from evaluation.model_registry import _static_safety_check

    assert "unsafe import 'socket'" in _static_safety_check("import socket")
    assert "unsafe call 'exec'" in _static_safety_check("exec('print(1)')")
    assert "filesystem side effect" in _static_safety_check("from pathlib import Path\nPath('x').write_text('data')")


@pytest.mark.parametrize("ai_key", ["chatgpt", "gemini", "claude"])
def test_valid_competitors_interface_smoke(ai_key):
    specs = {s.key: s for s in discover_competitors(AI_MODELS_DIR)}
    mod = load_competitor_module(specs[ai_key])
    est = mod.build_model()
    meta = mod.get_metadata()
    assert hasattr(est, "fit") and hasattr(est, "predict")
    assert isinstance(meta, dict)
    assert "ai_name" in meta and "model_name" in meta

