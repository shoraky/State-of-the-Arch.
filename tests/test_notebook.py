import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/train.ipynb"


def notebook_function(name):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec")
    raise AssertionError(f"Notebook function missing: {name}")


class NotebookTest(unittest.TestCase):
    def test_training_requires_successful_setup(self):
        namespace = {"_runtime_ready": False}
        exec(notebook_function("run_model"), namespace)
        with self.assertRaisesRegex(RuntimeError, "Setup did not complete"):
            namespace["run_model"]("resnet")

    def test_logger_keeps_failed_process_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            namespace = {"LOGS_DIR": root, "SOURCE_DIR": root,
                         "subprocess": subprocess, "os": os}
            exec(notebook_function("run_logged"), namespace)
            code = "import os,sys; print('unbuffered=' + os.environ['PYTHONUNBUFFERED']); sys.exit(7)"
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "exited with 7"):
                    namespace["run_logged"]([sys.executable, "-c", code], "failed")
            self.assertEqual((root / "failed.log").read_text().strip(), "unbuffered=1")

    def test_logger_preserves_dynamic_progress(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            namespace = {"LOGS_DIR": root, "SOURCE_DIR": root,
                         "subprocess": subprocess, "os": os}
            exec(notebook_function("run_logged"), namespace)
            # A subprocess pipe must preserve CR rather than turn it into new lines.
            code = "import sys; sys.stdout.write(chr(13)+'step 1'+chr(13)+'step 2'+chr(10))"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                namespace["run_logged"]([sys.executable, "-c", code], "progress")
            self.assertIn("\rstep 1\rstep 2", output.getvalue())
            self.assertIn(b"\rstep 1\rstep 2", (root / "progress.log").read_bytes())


if __name__ == "__main__":
    unittest.main()
