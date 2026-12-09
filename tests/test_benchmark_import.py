import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from import_benchmark import commit_files, registry_matches, safe_file, validate_requests, VARIANTS


class BenchmarkImportTests(unittest.TestCase):
    def test_request_join_checks_with_small_software_fixture(self):
        scenario = dict(scenario_id="fixture", dataset="movielens", requester="u:fixture", split="test")
        requests = [dict(request_id="fixture_" + name, scenario_id="fixture", dataset="movielens",
                         requester="u:fixture", split="test", variant=name, text="Software fixture.") for name in VARIANTS]
        req, sc = validate_requests(requests, [scenario], "movielens", expected=5)
        self.assertEqual((len(req), len(sc)), (5, 1))
        with self.assertRaises(ValueError):
            validate_requests(requests, [scenario], "movielens") 
        requests[0]["scenario_id"] = "unknown"
        with self.assertRaises(ValueError):
            validate_requests(requests, [scenario], "movielens", expected=5)

    def test_registry_accepts_only_line_ending_equivalence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "registry.jsonl"
            path.write_bytes(b'{"fixture":1}\n')
            expected = hashlib.sha256(b'{"fixture":1}\r\n').hexdigest()
            self.assertTrue(registry_matches(path, expected))
            path.write_bytes(b'{"fixture":2}\n')
            self.assertFalse(registry_matches(path, expected))

    def test_commit_preserves_bytes_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            run.mkdir()
            values = {"annotation/gold.jsonl": b'{"fixture":true}\r\n', "benchmark_import.json": b"{}\n"}
            commit_files(run, values)
            self.assertEqual((run / "annotation/gold.jsonl").read_bytes(), values["annotation/gold.jsonl"])
            with self.assertRaises(ValueError):
                commit_files(run, values)
            self.assertEqual((run / "annotation/gold.jsonl").read_bytes(), values["annotation/gold.jsonl"])

    def test_interrupted_commit_rolls_back_only_its_new_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            run.mkdir()
            (run / "keep.txt").write_text("prepared input")
            original = os.link
            calls = []
            def interrupt(source, destination):
                if calls:
                    raise OSError("fixture interruption")
                calls.append(destination)
                return original(source, destination)
            with mock.patch("import_benchmark.os.link", side_effect=interrupt):
                with self.assertRaises(OSError):
                    commit_files(run, {"annotation/first": b"first", "annotation/second": b"second"})
            self.assertEqual((run / "keep.txt").read_text(), "prepared input")
            self.assertFalse((run / "annotation").exists())
            self.assertEqual(sorted(p.name for p in Path(temporary).iterdir()), ["run"])

    def test_unsafe_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            for path in ("../outside", "/absolute", "C:drive-relative", "folder\\file"):
                with self.assertRaises(ValueError):
                    safe_file(Path(temporary), path)


if __name__ == "__main__":
    unittest.main()
