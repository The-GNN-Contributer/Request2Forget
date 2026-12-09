from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]


def absolute(value, project: Path = PROJECT) -> Path:
    value = Path(os.path.expandvars(str(value))).expanduser()
    return value.resolve() if value.is_absolute() else (project / value).resolve()


def configure(base, output, yelp_dir, movielens_dir=None, run_dir=None, project=PROJECT) -> dict:
    import yaml
    base, output = absolute(base, project), absolute(output, project)
    cfg = yaml.safe_load(base.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError("The base configuration must be a YAML mapping.")
    yelp = absolute(yelp_dir, project)
    missing = [stem for stem in ("yelp_academic_dataset_business", "yelp_academic_dataset_review")
               if not any((yelp / (stem + suffix)).is_file() for suffix in (".json", ".jsonl"))]
    if missing:
        raise FileNotFoundError("Yelp input directory is missing: " + ", ".join(missing))
    cfg["datasets"]["yelp"]["path"] = str(yelp)
    cfg["datasets"]["movielens"]["path"] = str(absolute(movielens_dir or cfg["datasets"]["movielens"]["path"], project))
    cfg["run_dir"] = str(absolute(run_dir or cfg["run_dir"], project))
    cfg["upstream_dir"] = str(absolute(cfg.get("upstream_dir", "upstream"), project))
    lock = Path(cfg["run_dir"]) / "config.lock.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8-sig")) != cfg:
        raise RuntimeError("The requested configuration conflicts with this run's frozen configuration. Choose a new --run-dir.")
    if output.exists():
        previous = yaml.safe_load(output.read_text(encoding="utf-8-sig"))
        previous_run = absolute(previous["run_dir"], project) if isinstance(previous, dict) and previous.get("run_dir") else None
        if previous_run and (previous_run / "config.lock.json").exists() and previous != cfg:
            raise RuntimeError("This output configuration already identifies a frozen run. Choose a new --output file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".configure_", suffix=".yaml", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write("# Local paths with the Request2Forget paper protocol.\n")
            yaml.safe_dump(cfg, stream, sort_keys=False)
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return dict(configuration=str(output), run_dir=cfg["run_dir"],
                movielens_dir=cfg["datasets"]["movielens"]["path"], yelp_dir=str(yelp),
                existing_frozen_run=lock.exists())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="configs/paper.yaml")
    p.add_argument("--output", default="configs/local.yaml")
    p.add_argument("--yelp-dir", required=True, help="Directory containing the official Yelp business and review JSON files.")
    p.add_argument("--movielens-dir", help="MovieLens 1M directory; default data/ml-1m can be downloaded next.")
    p.add_argument("--run-dir", help="A new output directory; default runs/reproduction_scopefix_v032.")
    args = p.parse_args(argv)
    result = configure(args.base, args.output, args.yelp_dir, args.movielens_dir, args.run_dir)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print("CONFIGURATION STOPPED: " + str(error), file=sys.stderr)
        raise SystemExit(2)
