"""Verify robot_mapping stays completely free of GDK, HAL, or application-repo imports."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_ROOTS = {
    "agibot_gdk",
    "move_odom",
    "robot_hal",
    "robot_mapping_gdk",
    "robot_navigation",
    "robot_navigation_service",
    "wholebody",
}


def test_source_tree_imports_zero_hardware_or_application_modules() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "robot_mapping"
    files = sorted(src_root.rglob("*.py"))
    assert files
    for py_file in files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_ROOTS, f"{py_file}: imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_ROOTS, f"{py_file}: imports from {node.module}"
