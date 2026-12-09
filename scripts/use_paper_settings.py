from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile

from release_support import PROJECT, read_json, sha256, verify_sources


def scientific_configuration(cfg: dict) -> dict:
    result = copy.deepcopy(cfg)
    for key in ("_config_file", "run_dir", "upstream_dir"):
        result.pop(key, None)
    for settings in result["datasets"].values():
        settings.pop("path", None)
    return result


def source_hashes(values: dict) -> dict:
    return {name[:-1] if name.endswith(".jsonl") else name: value for name, value in values.items()}

def check_inputs(cfg: dict, project: Path = PROJECT) -> tuple[Path, dict]:
    verify_sources(project)
    protocol = read_json(project / "protocol/paper_settings.json")
    source = project / protocol["selected_parameters_file"]
    if sha256(source) != protocol["selected_parameters_sha256"]:
        raise RuntimeError("The published hyperparameter file differs from its recorded hash.")
    if scientific_configuration(cfg) != protocol["scientific_configuration"]:
        raise RuntimeError("The scientific configuration differs from the paper protocol. Run development tuning for the changed protocol.")
    upstream = Path(cfg["upstream_dir"])
    if read_json(upstream / "models.lock.json") != protocol["model_revisions"]:
        raise RuntimeError("Model revisions differ from the paper protocol.")
    sources = read_json(upstream / "sources.lock.json")
    selected_sources = {name: {"commit": value["commit"], "files": value["files"]}
                        for name, value in sources.items()}
    if selected_sources != protocol["upstream_sources"]:
        raise RuntimeError("Upstream implementation revisions differ from the paper protocol.")
    run = Path(cfg["run_dir"])
    config_lock = run / "config.lock.json"
    if not config_lock.is_file():
        raise RuntimeError("Prepare the datasets before selecting the published hyperparameters.")
    if {k: v for k, v in cfg.items() if k != "_config_file"} != read_json(config_lock):
        raise RuntimeError("The configuration differs from its frozen run.")
    local_code = read_json(run / "code.lock.json")
    if local_code != read_json(project / "provenance/runtime_support.json")["scientific_modules"]:
        raise RuntimeError("The run's scientific-source lock differs from the published implementation.")
    inputs = {}
    for dataset, expected in protocol["datasets"].items():
        directory = run / "data" / dataset
        manifest = read_json(directory / "manifest.json")
        for key in ("records", "users", "items", "logical_pairs"):
            if manifest[key] != expected[key]:
                raise RuntimeError(f"Prepared {dataset} {key} differs from the paper graph.")
        if source_hashes(manifest["source_hashes"]) != source_hashes(expected["source_hashes"]):
            raise RuntimeError(f"Prepared {dataset} uses different source data. Run development tuning for those inputs.")
        if {k: v for k, v in manifest["sampling"].items() if k != "path"} != expected["sampling"]:
            raise RuntimeError(f"Prepared {dataset} uses different graph sampling.")
        registry_hash = sha256(directory / "records.jsonl")
        if registry_hash != manifest["registry_sha256"]:
            raise RuntimeError(f"Prepared {dataset} registry differs from its own manifest.")
        inputs[dataset] = dict(registry_sha256=registry_hash, source_hashes=manifest["source_hashes"],
                               archived_registry_bytes_match=registry_hash == expected["registry_sha256"])
    return source, inputs

def install_settings(cfg: dict, project: Path = PROJECT) -> dict:
    source, inputs = check_inputs(cfg, project)
    run = Path(cfg["run_dir"])
    destination = run / "tuning/selected.json"
    downstream = run / "unlearning/analysis_inputs.lock.json"
    expected = read_json(source)
    if destination.exists():
        if read_json(destination) != expected:
            raise RuntimeError("This run already has different tuning results. Retain them or choose a new run.")
        if downstream.exists() and read_json(downstream).get("tuning") != sha256(destination):
            raise RuntimeError("The downstream evaluation lock differs from the existing tuning file.")
        return dict(action="already_matches", selected_parameters=str(destination), entries=len(expected))
    if downstream.exists():
        raise RuntimeError("Downstream evaluation is already locked. Restore its original tuning file instead of replacing its inputs.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".paper_settings_", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(source.read_bytes())
        os.link(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    provenance = dict(mode="published_hyperparameters", entries=len(expected),
                      selected_parameters_sha256=sha256(destination),
                      source_file="protocol/tuning/selected.json",
                      development_tuning_rerun=False,
                      created_utc=datetime.now(timezone.utc).isoformat(), checked_inputs=inputs)
    (destination.parent / "settings_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return dict(action="installed", selected_parameters=str(destination), entries=len(expected),
                provenance=str(destination.parent / "settings_provenance.json"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/local.yaml")
    args = p.parse_args(argv)
    os.chdir(PROJECT)
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    from request2forget.common import load_config
    result = install_settings(load_config(args.config))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        print("PAPER SETTINGS STOPPED: " + str(error), file=sys.stderr)
        raise SystemExit(2)
