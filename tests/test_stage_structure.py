"""Verify the stage-based package layout and its documentation contract."""

import ast
import importlib
from pathlib import Path
import unittest

from scripts.pipeline.registry import STAGE_SPECS


class StageStructureTests(unittest.TestCase):
    """Protect the explicit stage registry and documented script boundaries."""

    def test_registry_declares_all_stage_dependencies(self):
        """Keep stages 2–5 dependent on collection and stage 6 on stage 5."""
        self.assertEqual(set(STAGE_SPECS), set(range(1, 7)))
        self.assertEqual(STAGE_SPECS[1].depends_on, ())
        for number in range(2, 6):
            self.assertEqual(STAGE_SPECS[number].depends_on, (1,))
        self.assertEqual(STAGE_SPECS[6].depends_on, (1, 5))

    def test_every_stage_module_exposes_a_runner(self):
        """Ensure the orchestrator can load one callable runner per stage."""
        for specification in STAGE_SPECS.values():
            module = importlib.import_module(specification.module)
            self.assertTrue(callable(module.run), specification.module)

    def test_script_modules_and_callables_are_documented(self):
        """Require file, class, function, and method explanations across scripts."""
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        missing = []
        for path in scripts.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            if ast.get_docstring(tree) is None:
                missing.append(f"{path}: module")
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and ast.get_docstring(node) is None:
                    missing.append(f"{path}:{node.lineno}: {node.name}")
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
