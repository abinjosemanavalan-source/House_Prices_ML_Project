"""
model_registry.py
Discovers, validates, and safely loads approved AI competitor modules from ai_models/.
"""

from __future__ import annotations
import ast
import hashlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional


COMPETITORS: List[Dict[str, str]] = [
    {"key": "chatgpt", "display_name": "ChatGPT"},
    {"key": "gemini", "display_name": "Gemini"},
    {"key": "claude", "display_name": "Claude"},
    {"key": "deepseek", "display_name": "DeepSeek"},
    {"key": "antigravity", "display_name": "Antigravity"},
    {"key": "github_copilot", "display_name": "GitHub Copilot"},
]

FORBIDDEN_CALLS = {"os.system", "subprocess.run", "subprocess.Popen", "subprocess.call", "eval", "exec", "__import__", "compile", "open", "Path.mkdir"}
FORBIDDEN_METHODS = {"mkdir", "write_text", "write_bytes", "to_csv", "to_pickle", "unlink", "rmdir", "remove", "rename"}
FORBIDDEN_IMPORTS = {"socket", "requests", "urllib", "http", "ftplib", "telnetlib", "subprocess", "ctypes", "importlib", "multiprocessing"}


@dataclass
class CompetitorSpec:
    key: str
    display_name: str
    model_path: Path
    provided: bool
    source_hash: Optional[str]
    error: Optional[str] = None


def compute_source_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a model.py file."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def _static_safety_check(source_code: str) -> Optional[str]:
    """Perform a lightweight AST check to block dangerous shell/eval calls."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return f"SyntaxError in model.py (line {exc.lineno}): {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name.split(".", 1)[0] for alias in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".", 1)[0]]
            blocked = next((name for name in names if name in FORBIDDEN_IMPORTS), None)
            if blocked:
                return f"Blocked unsafe import '{blocked}' in model.py"
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name):
                    func_name = f"{node.func.value.id}.{node.func.attr}"
                else:
                    func_name = node.func.attr
                if node.func.attr in FORBIDDEN_METHODS and not (node.func.attr == "mkdir" and isinstance(node.func.value, ast.Name) and node.func.value.id in {"plt", "sns"}):
                    return f"Blocked filesystem side effect '{node.func.attr}()' in model.py"
            if func_name in FORBIDDEN_CALLS:
                return f"Blocked unsafe call '{func_name}' in model.py"
    return None


def discover_competitors(ai_models_dir: Path) -> List[CompetitorSpec]:
    """Inspect all six registered competitor directories without executing them."""
    specs: List[CompetitorSpec] = []
    for comp in COMPETITORS:
        key = comp["key"]
        display_name = comp["display_name"]
        comp_dir = ai_models_dir / key
        model_path = comp_dir / "model.py"

        if not comp_dir.exists() or not model_path.exists():
            specs.append(
                CompetitorSpec(
                    key=key,
                    display_name=display_name,
                    model_path=model_path,
                    provided=False,
                    source_hash=None,
                    error="No model.py provided in competitor directory.",
                )
            )
            continue

        content = model_path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            specs.append(
                CompetitorSpec(
                    key=key,
                    display_name=display_name,
                    model_path=model_path,
                    provided=False,
                    source_hash=None,
                    error="model.py is empty (0 bytes).",
                )
            )
            continue

        safety_err = _static_safety_check(content)
        specs.append(
            CompetitorSpec(
                key=key,
                display_name=display_name,
                model_path=model_path,
                provided=True,
                source_hash=compute_source_hash(model_path),
                error=safety_err,
            )
        )
    return specs


def load_competitor_module(spec: CompetitorSpec) -> ModuleType:
    """Safely import a validated competitor model.py and verify required interface."""
    if not spec.provided:
        raise FileNotFoundError(spec.error or "Competitor implementation not provided.")
    if spec.error:
        raise RuntimeError(spec.error)

    module_name = f"ai_models_{spec.key}_model"
    module_spec = importlib.util.spec_from_file_location(module_name, spec.model_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Could not create module spec for {spec.model_path}")

    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)

    if not hasattr(module, "build_model") or not callable(module.build_model):
        raise AttributeError(
            f"{spec.display_name} model.py is missing required callable 'build_model()'."
        )
    if not hasattr(module, "get_metadata") or not callable(module.get_metadata):
        raise AttributeError(
            f"{spec.display_name} model.py is missing required callable 'get_metadata()'."
        )
    return module


def normalize_metadata(raw_meta: Dict[str, Any], display_name: str) -> Dict[str, Any]:
    """Normalize diverse competitor metadata dicts into a consistent Arena schema."""
    algorithm = raw_meta.get("algorithm") or raw_meta.get("model_type") or "Ensemble / Custom"
    description = raw_meta.get("description") or raw_meta.get("reasoning") or ""
    return {
        "ai_name": raw_meta.get("ai_name", display_name),
        "model_name": raw_meta.get("model_name", f"{display_name} Model"),
        "algorithm": algorithm,
        "features_used": raw_meta.get("features_used", []),
        "feature_engineering": raw_meta.get("feature_engineering", []),
        "preprocessing": raw_meta.get("preprocessing", []),
        "description": description,
    }

