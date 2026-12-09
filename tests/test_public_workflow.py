from __future__ import annotations
import copy
from contextlib import redirect_stdout
import io
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from configure_run import configure
from release_support import optimization_sources, selection_function, validate_selection, verify_sources
from run_batches import driver_arguments, parser
from use_paper_settings import check_inputs, install_settings, scientific_configuration
from collect_completed_batches import collect, REQUIRED, TAGS


class PublicCommandTests(unittest.TestCase):
    def test_paper_batch_grids(self):
        counts = driver_arguments(parser().parse_args(["plan", "counts"]))
        fractions = driver_arguments(parser().parse_args(["run", "fractions"]))
        self.assertEqual(counts[:2], ["plan", "large"])
        self.assertEqual(counts[counts.index("--sizes") + 1], "1,5,10,50,100,200,500")
        self.assertEqual(counts[counts.index("--tag") + 1], "paper_counts_scopefix_v032")
        self.assertEqual(fractions[:2], ["run", "fractions"])
        self.assertEqual(fractions[fractions.index("--fractions") + 1], "0.05,0.10,0.20,0.40")
        for arguments in (counts, fractions):
            self.assertEqual(arguments[arguments.index("--variants") + 1], "all")
            self.assertEqual(arguments[arguments.index("--systems") + 1], "all")
            self.assertEqual(arguments[arguments.index("--draws") + 1], "3")

    def test_invalid_shard_and_tag(self):
        for arguments in (["run", "counts", "--tag", "../other"],
                          ["run", "fractions", "--shard", "1/1"],
                          ["run", "counts", "--shard", "a/b"],
                          ["plan", "counts", "--draws", "0"]):
            with self.assertRaises(ValueError):
                driver_arguments(parser().parse_args(arguments))

    def test_real_scientific_sources_match_run(self):
        result = verify_sources(ROOT)
        self.assertEqual(result["scientific_modules"], 24)
        self.assertTrue(result["scientific_source_verified"])
        self.assertTrue(result["batch_driver_verified"])

    def test_recorded_optimization_preserves_selection(self):
        original, optimized, _ = optimization_sources(ROOT)
        self.assertEqual(validate_selection(original, optimized), 585)
        from types import SimpleNamespace
        bundle = SimpleNamespace(rows=[{"record_id": "a"}, {"record_id": "b"}, {"record_id": "c"}],
                                 train_indices=[2, 0, 1])
        select = selection_function(optimized)
        self.assertEqual(select(bundle, ["a", "a", "outside"]), [2, 1])
        self.assertEqual(select(bundle, ["a", "b", "c"]), [])
        self.assertEqual(select(bundle, ["a"], [1, 0]), [1, 0])

    def test_source_tampering_blocks_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            for folder in ("request2forget", "provenance", "scripts"):
                (project / folder).mkdir()
            for source in (ROOT / "request2forget").glob("*.py"):
                shutil.copyfile(source, project / "request2forget" / source.name)
            for name in ("runtime_support.json", "namespace_migration.json", "scientific_code.lock.json", "release_code.lock.json"):
                shutil.copyfile(ROOT / "provenance" / name, project / "provenance" / name)
            shutil.copyfile(ROOT / "scripts/batch_unlearning.py", project / "scripts/batch_unlearning.py")
            verify_sources(project)
            with (project / "request2forget/graph.py").open("ab") as stream:
                stream.write(b"\n# changed\n")
            with self.assertRaises(RuntimeError):
                verify_sources(project)

    def test_local_paths_preserve_protocol_and_frozen_runs(self):
        import yaml
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            (project / "configs").mkdir()
            shutil.copyfile(ROOT / "configs/paper.yaml", project / "configs/paper.yaml")
            yelp = project / "official yelp"
            yelp.mkdir()
            for stem in ("yelp_academic_dataset_business", "yelp_academic_dataset_review"):
                (yelp / (stem + ".json")).write_text("", encoding="utf-8")
            result = configure("configs/paper.yaml", "configs/local.yaml", yelp, project=project)
            self.assertEqual(result["configuration"], str(project / "configs/local.yaml"))
            config = yaml.safe_load((project / "configs/local.yaml").read_text())
            base = yaml.safe_load((project / "configs/paper.yaml").read_text())
            scientific = copy.deepcopy(config)
            scientific["run_dir"] = base["run_dir"]
            scientific["upstream_dir"] = base["upstream_dir"]
            for dataset in ("movielens", "yelp"):
                scientific["datasets"][dataset]["path"] = base["datasets"][dataset]["path"]
            self.assertEqual(scientific, base)
            run = Path(result["run_dir"])
            run.mkdir(parents=True)
            (run / "config.lock.json").write_text(json.dumps(config))
            before = (project / "configs/local.yaml").read_bytes()
            configure("configs/paper.yaml", "configs/local.yaml", yelp, project=project)
            self.assertEqual((project / "configs/local.yaml").read_bytes(), before)
            with self.assertRaises(RuntimeError):
                configure("configs/paper.yaml", "configs/local.yaml", yelp,
                          movielens_dir="another-source", project=project)
            self.assertEqual((project / "configs/local.yaml").read_bytes(), before)

    def test_missing_dataset_does_not_create_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            (project / "configs").mkdir()
            shutil.copyfile(ROOT / "configs/paper.yaml", project / "configs/paper.yaml")
            with self.assertRaises(FileNotFoundError):
                configure("configs/paper.yaml", "configs/local.yaml", "missing", project=project)
            self.assertFalse((project / "configs/local.yaml").exists())

    def test_paper_settings_idempotence_and_conflicts(self):
        source = ROOT / "protocol/tuning/selected.json"
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            cfg = {"run_dir": str(run)}
            with mock.patch("use_paper_settings.check_inputs", return_value=(source, {})):
                result = install_settings(cfg, ROOT)
                self.assertEqual(result["action"], "installed")
                destination = run / "tuning/selected.json"
                self.assertEqual(destination.read_bytes(), source.read_bytes())
                self.assertEqual(install_settings(cfg, ROOT)["action"], "already_matches")
                destination.write_text("{}")
                with self.assertRaises(RuntimeError):
                    install_settings(cfg, ROOT)
                self.assertEqual(destination.read_text(), "{}")

    def test_paper_settings_do_not_replace_downstream_inputs(self):
        source = ROOT / "protocol/tuning/selected.json"
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "unlearning").mkdir()
            (run / "unlearning/analysis_inputs.lock.json").write_text('{"tuning":"existing hash"}')
            with mock.patch("use_paper_settings.check_inputs", return_value=(source, {})):
                with self.assertRaises(RuntimeError):
                    install_settings({"run_dir": str(run)}, ROOT)
                self.assertFalse((run / "tuning/selected.json").exists())

    def test_paper_settings_reject_different_scientific_protocol(self):
        import yaml
        config = yaml.safe_load((ROOT / "configs/paper.yaml").read_text())
        protocol = json.loads((ROOT / "protocol/paper_settings.json").read_text())
        self.assertEqual(scientific_configuration(config), protocol["scientific_configuration"])
        config["seed"] += 1
        with self.assertRaisesRegex(RuntimeError, "scientific configuration differs"):
            check_inputs(config, ROOT)

    def test_paper_settings_reject_changed_model_revision(self):
        import yaml
        config = yaml.safe_load((ROOT / "configs/paper.yaml").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            upstream = Path(temporary)
            config["upstream_dir"] = str(upstream)
            models = json.loads((ROOT / "upstream/models.lock.json").read_text())
            models["qwen"]["revision"] = "different_revision"
            (upstream / "models.lock.json").write_text(json.dumps(models))
            with self.assertRaisesRegex(RuntimeError, "Model revisions differ"):
                check_inputs(config, ROOT)

    def test_fresh_run_collector_includes_verified_source_and_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            run = parent / "fixture_run"
            run.mkdir()
            shutil.copyfile(ROOT / "provenance/release_code.lock.json", run / "code.lock.json")
            for tag in TAGS:
                directory = run / "batch_extension" / tag
                for relative in REQUIRED:
                    target = directory / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text("status,requested_budget\n", encoding="utf-8")
                (directory / "status.json").write_text(json.dumps(dict(recorded_rows=0, expected_rows=0,
                    statuses={}, execution_complete=True, missing_rows=0)))
                (directory / "plan.json").write_text(json.dumps(dict(options={}, expected_rows=0)))
                (directory / "runtime").mkdir()
                (directory / "runtime/fixture.json").write_text('{"fixture":"software-test-only"}')
            with redirect_stdout(io.StringIO()):
                archive = collect(ROOT, run, parent / "fixture_results.zip")
            with ZipFile(archive) as zipped:
                names = set(zipped.namelist())
                self.assertIn("source/executed_request2forget/graph.py", names)
                self.assertIn("batch_extension/" + TAGS[0] + "/runtime/fixture.json", names)
                self.assertNotIn("provenance/checks/baseline_populations.csv", names)
                manifest = json.loads(zipped.read("COLLECTION_MANIFEST.json"))
                self.assertEqual(manifest["collector_version"], "1.1.0")

    def test_fresh_result_collection_and_analysis_without_historical_files(self):
        """A tiny labelled software fixture checks file/API compatibility, not science."""
        sys.path.insert(0, str(ROOT))
        spec = importlib.util.spec_from_file_location("fixture_batch_driver", ROOT / "scripts/batch_unlearning.py")
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            run = parent / "SOFTWARE_FIXTURE_NOT_RESEARCH"
            run.mkdir()
            shutil.copyfile(ROOT / "provenance/release_code.lock.json", run / "code.lock.json")
            for track, tag in (("large", "paper_counts_scopefix_v032"), ("fractions", "paper_fractions_scopefix_v032")):
                directory = run / "batch_extension" / tag
                (directory / "cases").mkdir(parents=True)
                (directory / "jobs").mkdir()
                case = dict(case_id="software_fixture_" + track, dataset="movielens", track=track,
                    reference_basis="SOFTWARE_FIXTURE_NOT_RESEARCH", draw=2,
                    requested_budget=0.1 if track == "fractions" else 1, batch_requests=1,
                    requesters=1, reference_application_count=40, reference_training_count=40,
                    training_record_count=400, actual_reference_fraction=0.1,
                    reference_training_set_hash="fixture_reference", distinct_reference_sets=1,
                    duplicate_target_fraction=0.0, reference_valid=True)
                conditions = []
                for index, source in enumerate(("reference", "random_reference_size", "predicted", "random_predicted_size", "unchanged")):
                    language = source in {"predicted", "random_predicted_size"}
                    cond = dict(condition_id="fixture_condition_" + str(index), source=source,
                        variant="template" if language else "shared",
                        system="sql" if language else ("reference" if source == "reference" else "random" if source.startswith("random") else "none"),
                        resolver_model="qwen" if language else "none", training_count=0 if source == "unchanged" else 40,
                        training_fraction=0.0 if source == "unchanged" else 0.1,
                        training_set_hash="fixture_set_" + str(index), application_count=0 if source == "unchanged" else 40,
                        all_unresolved=False, request_execution_coverage=1.0, mean_individual_exact_set=0.5,
                        union_metrics=dict(precision=0.8, recall=0.8, exact_set=False, missing=5, extra=5))
                    conditions.append(cond)
                case["conditions"] = conditions
                case_file = directory / "cases/fixture.json"
                case_file.write_text(json.dumps(case), encoding="utf-8")
                options = dict(backbones=["gcn"], seeds=[11], methods=["retrain", "utu"])
                plan = dict(options=options, cases=[dict(file=str(case_file), sha256=hashlib.sha256(case_file.read_bytes()).hexdigest())],
                            expected_rows=9, skipped=[])
                (directory / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
                for cond, backbone, seed, method in driver.jobs_for(case, options):
                    row = {k: v for k, v in case.items() if k != "conditions"}
                    row.update({k: v for k, v in cond.items() if k != "union_metrics"})
                    row.update(backbone=backbone, seed=seed, method=method, status="ok", utility_auc=0.7,
                        retained_test_auc=0.68, intended_score_gap_to_reference=0.02,
                        operator_gap_on_supplied_training_set=0.0 if method == "retrain" else 0.03,
                        mapping_only_gap_on_reference=0.01, retained_score_gap_to_reference=0.02,
                        intended_attack_auc=0.51, intended_attack_mean=0.5, retained_test_positives=200)
                    key = driver.job_key(case, cond, backbone, seed, method)
                    (directory / "jobs" / (key + ".json")).write_text(json.dumps(row), encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    driver.plan_reports(plan, directory)
                    with mock.patch("pandas.DataFrame.to_latex", return_value="% software fixture\n"):
                        driver.status_and_report(plan, directory, True)
            with redirect_stdout(io.StringIO()):
                archive = collect(ROOT, run, parent / "fixture.zip")
            result = subprocess.run([sys.executable, str(ROOT / "scripts/analyze_batches.py"),
                                     "--archive", str(archive), "--output", str(parent / "analysis")],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            integrity = json.loads((parent / "analysis/integrity.json").read_text())
            self.assertFalse(integrity["optional_baseline_populations_available"])
            self.assertEqual(integrity["code_mismatches"], [])
            self.assertEqual([series["raw_rows"] for series in integrity["series"]], [9, 9])


if __name__ == "__main__":
    unittest.main()
