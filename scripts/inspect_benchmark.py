from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys


VERSION = "scopefix_v032"
DATASETS = ("movielens", "yelp")
VARIANTS = {"template", "qwen_paraphrase", "qwen_direct", "mistral_paraphrase", "mistral_direct"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def indexed(values, key):
    result = {}
    for value in values:
        require(isinstance(value, dict), "Expected objects for " + key)
        identifier = value.get(key)
        require(isinstance(identifier, str) and identifier, "Missing identifier: " + key)
        require(identifier not in result, "Duplicate " + key + ": " + identifier)
        result[identifier] = value
    return result


def safe_file(root, relative):
    require(isinstance(relative, str) and relative, "Empty manifest path")
    part = PurePosixPath(relative)
    require(not part.is_absolute() and ".." not in part.parts
            and "\\" not in relative and ":" not in relative
            and str(part) == relative, "Unsafe manifest path: " + relative)
    path = root
    for component in part.parts:
        path = path / component
        require(not path.is_symlink(), "Symbolic link in benchmark path: " + relative)
    require(path.is_file(), "Missing benchmark file: " + relative)
    require(path.resolve().is_relative_to(root.resolve()), "Path escapes benchmark: " + relative)
    return path


def inspect(benchmark):
    benchmark = Path(benchmark).absolute()
    require(not benchmark.is_symlink(), "Benchmark root must be a regular directory")
    manifest_path = safe_file(benchmark, "manifest.json")
    manifest = read_json(manifest_path)
    require(manifest.get("schema") == "request2forget.frozen_benchmark_export.v1"
            and manifest.get("version") == VERSION, "Unsupported benchmark schema or version")
    entries = indexed(manifest["files"], "path")
    for relative, entry in entries.items():
        path = safe_file(benchmark, relative)
        require(isinstance(entry.get("bytes"), int) and entry["bytes"] >= 0,
                "Invalid file size: " + relative)
        require(isinstance(entry.get("sha256"), str)
                and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]),
                "Invalid SHA-256 value: " + relative)
        require(path.stat().st_size == entry["bytes"], "File size mismatch: " + relative)
        require(sha256(path) == entry["sha256"], "File checksum mismatch: " + relative)

    with safe_file(benchmark, "inventory.csv").open(encoding="utf-8-sig", newline="") as stream:
        inventory = list(csv.DictReader(stream))
    expected_inventory = [{k: str(e.get(k, "")) for k in
                           ("path", "bytes", "sha256", "source", "transform")}
                          for e in manifest["files"]]
    require(inventory == expected_inventory, "Inventory differs from manifest")

    def file(relative):
        path = VERSION + "/" + relative
        require(path in entries, "Required file is absent from manifest: " + path)
        return safe_file(benchmark, path)

    requests, scenarios, dataset_counts = {}, {}, {}
    for dataset in DATASETS:
        req = indexed(read_rows(file("requests/" + dataset + ".jsonl")), "request_id")
        sc = indexed(read_rows(file("construction/" + dataset + ".jsonl")), "scenario_id")
        require(len(req) == 5000 and len(sc) == 1000, "Unexpected corpus count: " + dataset)
        split_counts = Counter(s["split"] for s in sc.values())
        require(split_counts == {"development": 200, "test": 800}, "Unexpected partition: " + dataset)
        variants = {}
        for request in req.values():
            sid = request["scenario_id"]
            require(sid in sc, "Unknown request scenario: " + sid)
            scenario = sc[sid]
            require(request["dataset"] == scenario["dataset"] == dataset,
                    "Dataset mismatch: " + request["request_id"])
            require(all(request[k] == scenario[k] for k in ("split", "requester")),
                    "Request/scenario mismatch: " + request["request_id"])
            require(isinstance(request.get("text"), str) and request["text"].strip(), "Empty request")
            variants.setdefault(sid, []).append(request["variant"])
        require(set(variants) == set(sc) and all(len(v) == 5 and set(v) == VARIANTS
                for v in variants.values()), "Incomplete request variants: " + dataset)
        require(not set(requests) & set(req) and not set(scenarios) & set(sc), "Cross-dataset ID collision")
        requests.update(req)
        scenarios.update(sc)
        dataset_counts[dataset] = {"requests": len(req), "construction_scenarios": len(sc),
                                   "scenario_splits": dict(split_counts)}

    gold = indexed(read_rows(file("references/human.jsonl")), "annotation_id")
    key = indexed(read_rows(file("references/annotation_key.jsonl")), "annotation_id")
    require(len(gold) == 300 and set(gold) == set(key), "Expected 300 joined human references")
    by_request = indexed(list(gold.values()), "request_id")
    for aid, ref in gold.items():
        require(ref["request_id"] in requests and ref["scenario_id"] in scenarios,
                "Unknown human-reference request/scenario: " + aid)
        require(all(ref[k] == key[aid][k] for k in ("request_id", "scenario_id", "dataset")),
                "Human-reference/key mismatch: " + aid)
        request = requests[ref["request_id"]]
        require(all(ref[k] == request[k] for k in ("scenario_id", "dataset")),
                "Human-reference/request mismatch: " + aid)
        require(isinstance(ref.get("plan"), dict), "Missing human semantic plan: " + aid)
        require(ref["reference_status"] in ("verified", "ambiguous_or_unsupported"),
                "Unexpected reference status: " + aid)
        if ref["reference_status"] == "verified":
            require(isinstance(ref.get("target_ids"), list)
                    and len(set(ref["target_ids"])) == len(ref["target_ids"]),
                    "Invalid reference target set: " + aid)
    statuses = dict(Counter(g["reference_status"] for g in gold.values()))
    status = read_json(file("references/status.json"))
    require(status["unique_requests"] == len(gold)
            and status["resolved"] == statuses.get("verified", 0)
            and status["ambiguous_or_unsupported"] == statuses.get("ambiguous_or_unsupported", 0),
            "Reference status summary mismatch")

    individual_total = 0
    for dataset in DATASETS:
        individual = read_json(file("evaluation/individual/" + dataset + ".json"))
        cases = individual["cases"]
        require(individual["selected"] == len(cases)
                and individual["shortfall"] == (len(cases) < individual["requested"]),
                "Individual selection summary mismatch: " + dataset)
        indexed(cases, "request_id")
        indexed(cases, "scenario_id")
        for case in cases:
            require(case["request_id"] in by_request, "Individual case has no human reference")
            ref = by_request[case["request_id"]]
            require(ref["reference_status"] == "verified" and ref["dataset"] == case["dataset"] == dataset
                    and ref["scenario_id"] == case["scenario_id"], "Individual case/reference mismatch")
            require(sorted(case["reference_ids"]) == sorted(ref["target_ids"]),
                    "Individual target set differs from final human reference")
        individual_total += len(cases)
        dataset_counts[dataset]["individual_cases"] = len(cases)

    batches = {}
    for track in ("fractions", "counts"):
        data = read_json(file("evaluation/batches/" + track + ".json"))
        require(data.get("schema") == "request2forget.compact_batch_definitions.v1", "Unsupported batch schema")
        cases = indexed(data["cases"], "case_id")
        require(len(cases) == manifest["counts"]["batch_definitions"][track], "Batch count mismatch: " + track)
        for case in cases.values():
            sids = case["scenario_ids"]
            require(len(sids) == len(set(sids)) == case["batch_requests"], "Batch scenario count mismatch")
            require(all(s in scenarios and scenarios[s]["dataset"] == case["dataset"] for s in sids),
                    "Unknown or mismatched batch scenario")
            mapping = indexed(case["scenario_request_map"], "scenario_id")
            require(set(mapping) == set(sids), "Batch scenario/request map mismatch")
            for sid, row in mapping.items():
                require(set(row["requests"]) == VARIANTS, "Incomplete batch request variants")
                for variant, rid in row["requests"].items():
                    require(rid in requests and requests[rid]["scenario_id"] == sid
                            and requests[rid]["variant"] == variant, "Batch request join mismatch")
            require(len(case["reference_ids"]) == len(set(case["reference_ids"]))
                    == case["reference_application_count"], "Batch reference count mismatch")
        batches[track] = {"definitions": len(cases), "skipped_budgets": len(data["skipped"]),
                          "expected_downstream_rows": data["expected_result_rows"]}

    finalized = read_json(file("references/history/review/finalized.json"))
    require(finalized["gold_sha"] == sha256(file("references/human.jsonl"))
            and finalized["inputs"]["original_gold"] == sha256(file("references/history/before_review.jsonl"))
            and finalized["inputs"]["review_labels"] == sha256(file("references/history/review/labels.jsonl")),
            "Reference-history checksum mismatch")
    counts = manifest["counts"]
    require(counts["requests"] == len(requests)
            and counts["construction_scenarios"] == len(scenarios)
            and counts["human_references"] == len(gold)
            and counts["individual_cases"] == individual_total, "Manifest corpus count mismatch")
    require(counts["numerical_result_files"] == 0, "Unexpected numerical-result declaration")
    return {
        "status": "verified", "benchmark": str(benchmark), "version": VERSION,
        "manifest_sha256": sha256(manifest_path), "verified_payload_files": len(entries),
        "requests": len(requests), "construction_scenarios": len(scenarios),
        "human_references": len(gold), "reference_status_counts": statuses,
        "individual_cases": individual_total, "datasets": dataset_counts, "batches": batches,
        "numerical_result_files": counts["numerical_result_files"],
        "checks": {"file_checksums": True, "inventory": True, "request_scenario_joins": True,
                   "human_reference_joins": True, "individual_target_sets": True,
                   "batch_request_joins": True, "reference_history": True},
        "validation_scope": "released files, recorded checksums, and structural joins",
        "raw_provider_records_checked": False, "model_execution_performed": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("benchmark"),
                        help="Frozen benchmark directory (default: benchmark)")
    args = parser.parse_args(argv)
    try:
        result = inspect(args.benchmark)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
