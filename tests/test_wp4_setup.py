import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("setup_cuda",ROOT/"scripts/setup_cuda.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class SetupTests(unittest.TestCase):
    def seed_root(self,root,windows=False):
        for path in ("requirements-cuda.txt","requirements-notebook.txt","main.ipynb","wp4/train.py"):
            p=root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text("synthetic")
        interpreter=root/".venv"/("Scripts/python.exe" if windows else "bin/python")
        interpreter.parent.mkdir(parents=True);interpreter.write_text("synthetic")
        (root/".venv/pyvenv.cfg").write_text("synthetic")
        return interpreter

    def test_setup_orders_cuda_then_science_and_registers_local_kernel(self):
        for system in ("Windows","Linux"):
            with self.subTest(system=system),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);interpreter=self.seed_root(root,system=="Windows");calls=[]
                def run(args,**kwargs):
                    calls.append(args)
                    return SimpleNamespace(stdout="[3, 12]" if "-c" in args else "synthetic==1\n")
                with patch.object(module,"validate_host"),patch.object(module.platform,"system",return_value=system), \
                     patch.object(module.subprocess,"run",side_effect=run),patch("builtins.print"):
                    self.assertEqual(module.setup(root),interpreter.resolve())
                self.assertIn("requirements-cuda.txt",calls[1][-1])
                self.assertIn("requirements-notebook.txt",calls[2][-1])
                self.assertEqual(calls[3][1:],["-m","pip","check"])
                self.assertIn("--sys-prefix",calls[4]);self.assertNotIn("--user",calls[4])
                self.assertNotIn("--train",str(calls));self.assertNotIn("--download",str(calls))
                self.assertIn("synthetic==1",(root/".venv/installed-requirements-history.txt").read_text())

    def test_unknown_venv_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.seed_root(root);(root/".venv/pyvenv.cfg").unlink()
            with patch.object(module,"validate_host"),patch.object(module.platform,"system",return_value="Linux"), \
                 patch.object(module.subprocess,"run") as run,patch.object(module.venv.EnvBuilder,"create") as create:
                with self.assertRaisesRegex(RuntimeError,"nothing was overwritten"):module.setup(root)
            run.assert_not_called();create.assert_not_called()

    def test_wrong_existing_python_rejects_before_installation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.seed_root(root)
            with patch.object(module,"validate_host"),patch.object(module.platform,"system",return_value="Linux"), \
                 patch.object(module.subprocess,"run",return_value=SimpleNamespace(stdout="[3, 11]")) as run:
                with self.assertRaisesRegex(RuntimeError,"Python 3.12"):module.setup(root)
            self.assertEqual(run.call_count,1)

    def test_host_validation_requires_python312_and_cuda_os(self):
        with patch.object(module.sys,"version_info",(3,11)):
            with self.assertRaisesRegex(RuntimeError,"Python 3.12"):module.validate_host()
        with patch.object(module.sys,"version_info",(3,12)),patch.object(module.platform,"system",return_value="Darwin"):
            with self.assertRaisesRegex(RuntimeError,"Windows/Linux"):module.validate_host()

    def test_requirements_and_vscode_paths_are_portable(self):
        cuda=(ROOT/"requirements-cuda.txt").read_text()
        self.assertIn("https://download.pytorch.org/whl/cu128",cuda)
        self.assertIn("torch==2.9.1+cu128",cuda)
        self.assertIn("-r requirements-wp4.txt",(ROOT/"requirements-notebook.txt").read_text())
        settings=json.loads((ROOT/".vscode/settings.json").read_text())
        self.assertEqual(settings["jupyter.notebookFileRoot"],"${workspaceFolder}")
        tasks=json.loads((ROOT/".vscode/tasks.json").read_text())["tasks"][0]
        self.assertEqual(tasks["windows"]["args"][0],"-3.12")
        for p in (ROOT/".vscode").glob("*.json"):json.loads(p.read_text())
