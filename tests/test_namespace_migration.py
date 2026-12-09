from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from archive_sources import locked_archive_prefix, locked_source_directory
from release_support import (install_batch_optimization, optimization_sources,
                             read_json, verify_benchmark_source, verify_sources)


def fixture_lock(files):
    return {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}


class NamespaceMigrationTests(unittest.TestCase):
    def test_module_cli_and_public_entrypoint(self):
        import request2forget
        self.assertEqual(request2forget.__version__, "0.4.0")
        result = subprocess.run([sys.executable, "-m", "request2forget", "--help"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Request2Forget:", result.stdout)
        self.assertIn("annotations", result.stdout)
        result = subprocess.run([sys.executable, "-m", "request2forget", "plan"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["requests"], 10000)
        self.assertEqual(plan["human_unique_requests"], 300)

    def test_original_benchmark_maps_to_current_source_without_rewriting_locks(self):
        original_path = ROOT / "provenance/scientific_code.lock.json"
        release_path = ROOT / "provenance/release_code.lock.json"
        before = (original_path.read_bytes(), release_path.read_bytes())
        original = json.loads(before[0])
        current = json.loads(before[1])
        self.assertNotEqual(original, current)
        result = verify_benchmark_source(original, current, ROOT)
        self.assertEqual(result["mode"], "verified_namespace_migration")
        self.assertFalse(result["historical_code_lock_replaced"])
        self.assertEqual(verify_benchmark_source(current, current, ROOT)["mode"], "identical_source")
        self.assertEqual((original_path.read_bytes(), release_path.read_bytes()), before)

    def test_unrecognized_benchmark_and_current_lock_are_rejected(self):
        original = read_json(ROOT / "provenance/scientific_code.lock.json")
        current = read_json(ROOT / "provenance/release_code.lock.json")
        unknown = copy.deepcopy(original)
        unknown["graph.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "no verified mapping"):
            verify_benchmark_source(unknown, current, ROOT)
        with self.assertRaisesRegex(ValueError, "prepared run"):
            verify_benchmark_source(original, original, ROOT)

    def test_mutated_mapping_cannot_approve_different_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            shutil.copytree(ROOT / "request2forget", project / "request2forget")
            (project / "scripts").mkdir()
            shutil.copyfile(ROOT / "scripts/batch_unlearning.py", project / "scripts/batch_unlearning.py")
            (project / "provenance").mkdir()
            for name in ("runtime_support.json", "namespace_migration.json", "scientific_code.lock.json", "release_code.lock.json"):
                shutil.copyfile(ROOT / "provenance" / name, project / "provenance" / name)
            verify_sources(project)
            migration_path = project / "provenance/namespace_migration.json"
            migration = read_json(migration_path)
            migration["original_modules"]["graph.py"] = "0" * 64
            migration_path.write_text(json.dumps(migration), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "migration manifest differs"):
                verify_sources(project)

    def test_archive_sources_follow_hashes_under_either_directory_name(self):
        files = {"__init__.py": b"# software fixture\n", "graph.py": b"value = 1\n"}
        code_lock = fixture_lock(files)
        for prefix in ("source/executed_request2forget/", "source/archived_package_v0/"):
            stream = io.BytesIO()
            with ZipFile(stream, "w") as archive:
                for name, content in files.items():
                    archive.writestr(prefix + name, content)
            stream.seek(0)
            with ZipFile(stream) as archive:
                self.assertEqual(locked_archive_prefix(archive, code_lock), prefix)

    def test_archive_tampering_and_ambiguous_source_are_rejected(self):
        files = {"__init__.py": b"# software fixture\n", "graph.py": b"value = 1\n"}
        code_lock = fixture_lock(files)
        for mode in ("tampered", "ambiguous"):
            stream = io.BytesIO()
            with ZipFile(stream, "w") as archive:
                for name, content in files.items():
                    archive.writestr("source/one/" + name,
                                     content + b"# mutation\n" if mode == "tampered" else content)
                    if mode == "ambiguous":
                        archive.writestr("source/two/" + name, content)
            stream.seek(0)
            with ZipFile(stream) as archive, self.assertRaises(ValueError):
                locked_archive_prefix(archive, code_lock)

    def test_collector_prefers_locked_historical_snapshot_over_changed_local_code(self):
        files = {"__init__.py": b"# software fixture\n", "graph.py": b"value = 1\n"}
        code_lock = fixture_lock(files)
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            run = project / "fixture_run"
            snapshot = run / "provenance/executable_source/archived_package_v0"
            current = project / "request2forget"
            snapshot.mkdir(parents=True)
            current.mkdir()
            for name, content in files.items():
                (snapshot / name).write_bytes(content)
                (current / name).write_bytes(content + b"# changed\n")
            self.assertEqual(locked_source_directory(project, run, code_lock), snapshot)
            (snapshot / "graph.py").write_bytes(b"value = 2\n")
            with self.assertRaisesRegex(RuntimeError, "exact code lock"):
                locked_source_directory(project, run, code_lock)

    def test_runtime_optimization_rebinds_only_current_package_aliases(self):
        import request2forget
        original_source, optimized_source, manifest = optimization_sources(ROOT)
        original = lambda: None
        graph = ModuleType("request2forget.graph")
        graph.train_original = original
        downstream = ModuleType("request2forget.unlearning")
        downstream.train_original = original
        unrelated = ModuleType("unrelated_package")
        unrelated.train_original = original
        with mock.patch.dict(sys.modules, {graph.__name__: graph, downstream.__name__: downstream,
                                           unrelated.__name__: unrelated}), \
                mock.patch.object(request2forget, "graph", graph, create=True), \
                mock.patch("release_support.inspect.getsource", return_value=original_source):
            result = install_batch_optimization(ROOT)
        self.assertIsNot(graph.train_original, original)
        self.assertIs(downstream.train_original, graph.train_original)
        self.assertIs(unrelated.train_original, original)
        self.assertIn("request2forget.graph", result["rebound_modules"])
        self.assertIn("request2forget.unlearning", result["rebound_modules"])
        self.assertEqual(result["selection_equivalence_checks"], 585)


if __name__ == "__main__":
    unittest.main()
