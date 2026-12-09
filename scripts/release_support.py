from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace


PROJECT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_sources(project: Path = PROJECT) -> dict:
    """Verify current release bytes and their recorded experimental-source mapping."""
    manifest = read_json(project / "provenance/runtime_support.json")
    expected = manifest["scientific_modules"]
    actual = {p.name: sha256(p) for p in (project / "request2forget").glob("*.py")}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(n for n in set(expected) & set(actual) if expected[n] != actual[n])
    batch = project / "scripts/batch_unlearning.py"
    driver_ok = batch.is_file() and sha256(batch) == manifest["batch_driver_sha256"]
    report = dict(scientific_modules=len(actual), missing=missing, extra=extra,
                  changed=changed, scientific_source_verified=actual == expected,
                  batch_driver_verified=driver_ok)
    if actual != expected or not driver_ok:
        raise RuntimeError("Source verification failed: " + json.dumps(report, sort_keys=True))
    migration_path = project / "provenance/namespace_migration.json"
    if sha256(migration_path) != manifest["namespace_migration_sha256"]:
        raise RuntimeError("The namespace migration manifest differs from the release record.")
    migration = read_json(migration_path)
    original_lock = project / "provenance/scientific_code.lock.json"
    release_lock = project / "provenance/release_code.lock.json"
    verified = (
        migration.get("schema") == "request2forget.namespace_migration.v1"
        and migration.get("original_modules") == read_json(original_lock)
        and migration.get("release_modules") == read_json(release_lock) == actual
        and migration.get("original_lock_sha256") == sha256(original_lock)
        and migration.get("release_lock_sha256") == sha256(release_lock)
    )
    if not verified:
        raise RuntimeError("The experimental and release code locks do not match the verified namespace migration.")
    report["namespace_migration_verified"] = True
    return report


def verify_benchmark_source(benchmark_code: dict, run_code: dict, project: Path = PROJECT) -> dict:
    verify_sources(project)
    release_code = read_json(project / "provenance/release_code.lock.json")
    if run_code != release_code:
        raise ValueError("The prepared run's code lock differs from this verified release.")
    migration_path = project / "provenance/namespace_migration.json"
    migration = read_json(migration_path)
    if benchmark_code == run_code:
        mode = "identical_source"
    elif benchmark_code == migration["original_modules"]:
        mode = "verified_namespace_migration"
    else:
        raise ValueError("Benchmark scientific source has no verified mapping to this release.")
    return dict(mode=mode, namespace_migration_sha256=sha256(migration_path),
                benchmark_modules=benchmark_code, release_modules=run_code,
                historical_code_lock_replaced=False)


def optimization_sources(project: Path = PROJECT) -> tuple[str, str, dict]:
    expected = read_json(project / "provenance/runtime_support.json")
    directory = project / "provenance/performance_set_hoist_v1"
    path = directory / "manifest.json"
    if sha256(path) != expected["optimization_manifest_sha256"]:
        raise RuntimeError("The recorded optimization manifest has changed.")
    manifest = read_json(path)
    sources = []
    for variant in ("original", "optimized"):
        source = (directory / f"train_original.{variant}.py").read_text(encoding="utf-8").strip()
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if digest != manifest[f"{variant}_function_sha256"]:
            raise RuntimeError(f"The {variant} train_original source has changed.")
        sources.append(source)
    old, new = sources
    original_line = "retained=[i for i in bundle.train_indices if bundle.rows[i]['record_id'] not in set(remove_ids)]"
    replacement = "removal_lookup=set(remove_ids)\n        retained=[i for i in bundle.train_indices if bundle.rows[i]['record_id'] not in removal_lookup]"
    if old.count(original_line) != 1 or old.replace(original_line, replacement) != new:
        raise RuntimeError("The replacement changes more than the recorded membership-set construction.")
    if sha256(project / "request2forget/graph.py") != manifest["original_graph_sha256"]:
        raise RuntimeError("The optimization does not match this graph implementation.")
    return old, new, manifest


def selection_function(source: str):
    function = ast.parse(source).body[0]
    if not isinstance(function, ast.FunctionDef) or function.name != "train_original":
        raise RuntimeError("Unexpected optimization source.")
    branches = [n for n in function.body if isinstance(n, ast.If)
                and ast.unparse(n.test) == "train_override is None"]
    if len(branches) != 1:
        raise RuntimeError("Cannot identify the retained-index selection branch.")
    test_function = ast.parse("def retained(bundle, remove_ids, train_override=None):\n    pass\n").body[0]
    test_function.body = [copy.deepcopy(branches[0]),
                          ast.Return(value=ast.Name(id="retained", ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[test_function], type_ignores=[]))
    namespace = {}
    exec(compile(module, "<retained-index-validation>", "exec"), namespace)
    return namespace["retained"]


def validate_selection(original: str, optimized: str) -> int:
    old, new = selection_function(original), selection_function(optimized)
    rng = random.Random(1729)
    checks = 0
    for size in (0, 1, 2, 11, 101):
        rows = [{"record_id": f"record:{n}"} for n in range(size)]
        order = list(range(size))
        rng.shuffle(order)
        bundle = SimpleNamespace(rows=rows, train_indices=order)
        ids = [row["record_id"] for row in rows]
        removals = [[], ids, ids[::2], ids[::2] * 2, ["outside:registry"]]
        for _ in range(8):
            removals.append([i for i in ids if rng.random() < 0.5])
        for remove in removals:
            for values in (remove, tuple(remove), set(remove)):
                for override in (None, [], list(reversed(order))):
                    if old(bundle, values, override) != new(bundle, values, override):
                        raise RuntimeError("Retained-index equivalence check failed.")
                    checks += 1
    return checks


def install_batch_optimization(project: Path = PROJECT) -> dict:
    verify_sources(project)
    original_source, optimized_source, manifest = optimization_sources(project)
    checks = validate_selection(original_source, optimized_source)
    from request2forget import graph
    original = graph.train_original
    if inspect.getsource(original).strip() != original_source:
        raise RuntimeError("The loaded train_original function differs from its recorded source.")
    namespace = {}
    exec(compile(optimized_source, "<request2forget-set-hoist-v1>", "exec"), original.__globals__, namespace)
    replacement = namespace["train_original"]
    rebound = []
    for name, module in list(sys.modules.items()):
        if (name == "request2forget" or name.startswith("request2forget.")) and module is not None:
            if getattr(module, "train_original", None) is original:
                setattr(module, "train_original", replacement)
                rebound.append(name)
    if graph.train_original is not replacement:
        raise RuntimeError("The batch optimization was not installed.")
    return dict(optimization="set_hoist_v1", source_files_modified=False,
                original_graph_sha256=manifest["original_graph_sha256"],
                original_function_sha256=manifest["original_function_sha256"],
                optimized_function_sha256=manifest["optimized_function_sha256"],
                selection_equivalence_checks=checks, rebound_modules=rebound,
                scientific_policy=manifest["scientific_policy"],
                cache_policy=manifest["cache_policy"], timing_policy=manifest["timing_policy"])
