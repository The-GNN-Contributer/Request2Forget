from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

from release_support import PROJECT, read_json, sha256, verify_benchmark_source
from use_paper_settings import check_inputs, scientific_configuration

VERSION = "scopefix_v032"
DATASETS = ("movielens", "yelp")
VARIANTS = {"template", "qwen_paraphrase", "qwen_direct", "mistral_paraphrase", "mistral_direct"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_file(base: Path, relative: str) -> Path:
    part = Path(relative)
    require(not part.is_absolute() and ".." not in part.parts and "\\" not in relative and ":" not in relative,
            "Unsafe benchmark path: " + relative)
    path = base / part
    for candidate in (path, *path.parents):
        if candidate.exists() or candidate.is_symlink():
            info = candidate.lstat()
            require(not stat.S_ISLNK(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & 0x400),
                    "Links and reparse points are not accepted: " + str(candidate))
    require(path.is_file(), "Missing benchmark file: " + relative)
    return path


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def indexed(values, key):
    result = {}
    for value in values:
        require(isinstance(value, dict) and isinstance(value.get(key), str) and value[key], "Missing identifier: " + key)
        require(value[key] not in result, "Duplicate identifier: " + value[key])
        result[value[key]] = value
    return result


def validate_requests(requests, scenarios, dataset, expected=5000):
    req = indexed(requests, "request_id")
    sc = indexed(scenarios, "scenario_id")
    require(len(req) == expected and len(sc) * 5 == expected, "Unexpected request/scenario counts: " + dataset)
    variants = {}
    for request in req.values():
        sid = request.get("scenario_id")
        require(sid in sc, "Unknown request scenario")
        scenario = sc[sid]
        require(request.get("dataset") == scenario.get("dataset") == dataset, "Dataset join mismatch")
        require(request.get("split") == scenario.get("split"), "Split join mismatch")
        require(request.get("requester") == scenario.get("requester"), "Requester join mismatch")
        require(isinstance(request.get("text"), str) and request["text"].strip(), "Empty request text")
        variants.setdefault(sid, []).append(request.get("variant"))
    require(all(len(v) == 5 and set(v) == VARIANTS for v in variants.values()), "Incomplete five-variant scenario")
    if expected == 5000:
        require(Counter(s["split"] for s in sc.values()) == {"development": 200, "test": 800}, "Unexpected scenario partition")
    return req, sc


def registry_matches(path: Path, expected: str) -> bool:
    """Accept only byte identity or the LF/CRLF representation of identical bytes."""
    data = path.read_bytes()
    normalized = data.replace(b"\r\n", b"\n")
    return expected in {hashlib.sha256(value).hexdigest() for value in
                        (data, normalized, normalized.replace(b"\n", b"\r\n"))}


def asset_mapping():
    result = {"references/human.jsonl": "annotation/gold.jsonl",
              "references/annotation_key.jsonl": "private/annotation_key.jsonl",
              "references/agreement.json": "annotation/agreement.json",
              "references/status.json": "annotation/status.json",
              "references/history/before_review.jsonl": "recovery/gold.before_recheck.jsonl"}
    for dataset in DATASETS:
        result[f"requests/{dataset}.jsonl"] = f"generation/{dataset}/requests.jsonl"
        result[f"registries/{dataset}/item_catalog.json"] = f"annotation/catalogs/{dataset}.json"
    for reviewer in ("A", "B", "adjudication"):
        for name in ("tasks.jsonl", "labels.jsonl"):
            result[f"references/original/{reviewer}/{name}"] = f"annotation/{reviewer}/{name}"
    for name in ("tasks.jsonl", "labels.jsonl", "changes.csv", "screening.json", "finalized.json"):
        result[f"references/history/review/{name}"] = f"recovery/reference_recheck/{name}"
    return result


def inspect_benchmark(cfg: dict, benchmark: Path, project: Path = PROJECT):
    check_inputs(cfg, project)
    run = Path(cfg["run_dir"])
    forbidden = ["generation", "annotation", "resolution", "unlearning", "benchmark_import.json",
                 "private/annotation_key.jsonl", "recovery/gold.before_recheck.jsonl", "recovery/reference_recheck"]
    forbidden += [f"stages/generate_{d}.json" for d in DATASETS]
    for relative in forbidden:
        path = run / relative
        require(not path.exists(), "Import requires a fresh prepared run; existing output: " + relative)
    benchmark = benchmark.absolute()
    if benchmark.name == VERSION and not (benchmark / "manifest.json").is_file():
        benchmark = benchmark.parent
    manifest_path = safe_file(benchmark, "manifest.json")
    manifest = read_json(manifest_path)
    require(manifest.get("schema") == "request2forget.frozen_benchmark_export.v1" and manifest.get("version") == VERSION,
            "Unsupported frozen benchmark schema/version")
    require(manifest.get("counts", {}).get("requests") == 10000 and
            manifest["counts"].get("human_references") == 300 and
            manifest["counts"].get("construction_scenarios") == 2000, "Unexpected frozen benchmark counts")
    entries = indexed(manifest["files"], "path")
    for relative, entry in entries.items():
        path = safe_file(benchmark, relative)
        require(path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"], "Benchmark checksum mismatch: " + relative)

    def file(relative):
        key = VERSION + "/" + relative
        require(key in entries, "Required file is not in the benchmark manifest: " + key)
        return safe_file(benchmark, key)

    source_compatibility = verify_benchmark_source(
        read_json(file("provenance/code.lock.json")), read_json(run / "code.lock.json"), project)
    require(read_json(file("provenance/experiment.json")) == scientific_configuration(cfg), "Benchmark scientific configuration differs")
    require(read_json(file("provenance/tuning.json")) == read_json(project / "protocol/tuning/selected.json"), "Benchmark tuning version differs")
    requests, scenarios, universes = {}, {}, {}
    for dataset in DATASETS:
        reference_registry = read_json(file(f"registries/{dataset}/manifest.json"))
        require(registry_matches(run / "data" / dataset / "records.jsonl", reference_registry["registry_sha256"]),
                "Prepared registry differs from the frozen benchmark: " + dataset)
        local_scenarios = rows(run / "private" / dataset / "scenarios.jsonl")
        frozen_scenarios = rows(file(f"construction/{dataset}.jsonl"))
        require(local_scenarios == frozen_scenarios, "Prepared construction scenarios differ: " + dataset)
        req, sc = validate_requests(rows(file(f"requests/{dataset}.jsonl")), frozen_scenarios, dataset)
        require(not set(req) & set(requests) and not set(sc) & set(scenarios), "Cross-dataset ID collision")
        requests.update(req); scenarios.update(sc)
        registry = rows(run / "data" / dataset / "records.jsonl")
        universes[dataset] = {r["record_id"] for r in registry}
        catalog = sorted({r["item_name"] for r in registry})
        require(read_json(file(f"registries/{dataset}/item_catalog.json")) == catalog, "Item catalog differs from prepared registry")
    key = indexed(rows(file("references/annotation_key.jsonl")), "annotation_id")
    gold = indexed(rows(file("references/human.jsonl")), "annotation_id")
    require(len(gold) == 300 and set(gold) == set(key), "Expected 300 joined human references")
    for aid, ref in gold.items():
        require(ref["request_id"] in requests and ref["scenario_id"] in scenarios, "Unknown human-reference request/scenario")
        require(all(ref[k] == key[aid][k] for k in ("request_id", "scenario_id", "dataset")), "Reference/key join mismatch")
        require(requests[ref["request_id"]]["scenario_id"] == ref["scenario_id"], "Reference/request join mismatch")
        require(isinstance(ref.get("plan"), dict), "Reference semantic plan is missing")
        if ref["reference_status"] == "verified":
            require(isinstance(ref.get("target_ids"), list) and set(ref["target_ids"]) <= universes[ref["dataset"]],
                    "Human-reference targets are outside the prepared registry")
    require(Counter((r["dataset"], r["reference_status"]) for r in gold.values()) ==
            {("movielens", "verified"): 139, ("yelp", "verified"): 141,
             ("movielens", "ambiguous_or_unsupported"): 11, ("yelp", "ambiguous_or_unsupported"): 9},
            "Frozen reference outcome counts differ")
    for role, expected in (("A", 300), ("B", 300), ("adjudication", 67)):
        tasks = indexed(rows(file(f"references/original/{role}/tasks.jsonl")), "annotation_id")
        labels = indexed(rows(file(f"references/original/{role}/labels.jsonl")), "annotation_id")
        require(len(tasks) == expected and set(tasks) == set(labels) and set(tasks) <= set(gold), "Annotation history joins differ: " + role)
        require(all(t["request"] == requests[key[aid]["request_id"]]["text"] for aid, t in tasks.items()), "Annotation task/request text mismatch")
    review_tasks = indexed(rows(file("references/history/review/tasks.jsonl")), "annotation_id")
    review_labels = indexed(rows(file("references/history/review/labels.jsonl")), "annotation_id")
    require(len(review_tasks) == 62 and set(review_tasks) == set(review_labels) and set(review_tasks) <= set(gold), "Review history joins differ")
    previous = indexed(rows(file("references/history/before_review.jsonl")), "annotation_id")
    require(set(previous) == set(gold), "Pre-review reference IDs differ")
    final = read_json(file("references/history/review/finalized.json"))
    require(final["gold_sha"] == sha256(file("references/human.jsonl")) and
            final["inputs"]["original_gold"] == sha256(file("references/history/before_review.jsonl")) and
            final["inputs"]["review_labels"] == sha256(file("references/history/review/labels.jsonl")), "Final-reference provenance hashes differ")
    inputs = read_json(file("provenance/analysis_inputs.lock.json"))
    require(inputs["annotation_gold"] == final["gold_sha"] and inputs["tuning"] == sha256(file("provenance/tuning.json")), "Frozen evaluation input hashes differ")
    status = read_json(file("references/status.json"))
    require(status.get("status") == "complete" and status.get("unique_requests") == 300 and status.get("resolved") == 280,
            "Frozen human-reference status is incomplete")
    assets = {destination: file(source).read_bytes() for source, destination in asset_mapping().items()}
    # Check staged bytes again so a changed source cannot be committed after validation.
    for source, destination in asset_mapping().items():
        require(hashlib.sha256(assets[destination]).hexdigest() == entries[VERSION + "/" + source]["sha256"], "Benchmark changed during import")
    record = dict(schema="request2forget.benchmark_import.v1", version=VERSION,
                  imported_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=sha256(manifest_path),
                  requests=10000, human_references=300, final_reference_sha256=final["gold_sha"],
                  imports={name: hashlib.sha256(data).hexdigest() for name, data in assets.items()},
                  construction_scenarios="existing prepared scenarios verified; unchanged",
                  source_compatibility=source_compatibility,
                  model_execution=False, reference_reannotation=False)
    for dataset in DATASETS:
        assets[f"stages/generate_{dataset}.json"] = (json.dumps(dict(status="imported", benchmark=VERSION,
            request_sha256=record["imports"][f"generation/{dataset}/requests.jsonl"]), indent=2) + "\n").encode()
    assets["benchmark_import.json"] = (json.dumps(record, indent=2) + "\n").encode()
    return assets, record


def commit_files(run: Path, assets: dict):
    """Create new files only; roll back this import on an interrupted commit."""
    for name in assets:
        require(not (run / name).exists(), "Refusing to replace existing input: " + name)
    stage = Path(tempfile.mkdtemp(prefix=".request2forget-import-", dir=run.parent))
    created, directories = [], []
    try:
        for number, (name, data) in enumerate(assets.items()):
            target = stage / str(number)
            target.write_bytes(data)
        for number, name in enumerate(assets):
            destination = run / name
            missing = []
            parent = destination.parent
            while not parent.exists():
                missing.append(parent); parent = parent.parent
            for directory in reversed(missing):
                directory.mkdir(); directories.append(directory)
            os.link(stage / str(number), destination)
            created.append(destination)
    except BaseException:
        for path in reversed(created):
            path.unlink()
        for directory in reversed(directories):
            directory.rmdir()
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--benchmark", required=True, type=Path, help="Export root containing manifest.json and scopefix_v032/.")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args(argv)
    os.chdir(PROJECT)
    sys.path.insert(0, str(PROJECT))
    from request2forget.common import load_config
    cfg = load_config(args.config)
    assets, record = inspect_benchmark(cfg, args.benchmark)
    if not args.check_only:
        commit_files(Path(cfg["run_dir"]), assets)
    print(json.dumps(dict(status="verified" if args.check_only else "imported", version=VERSION,
        run_dir=cfg["run_dir"], requests=record["requests"], human_references=record["human_references"],
        final_reference_sha256=record["final_reference_sha256"]), indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print("BENCHMARK IMPORT STOPPED: " + str(error), file=sys.stderr)
        raise SystemExit(2)
