from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid

from release_support import PROJECT, install_batch_optimization, sha256, verify_sources

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "status", "report"))
    p.add_argument("track", choices=("counts", "fractions"))
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--tag", help="Output name; changing the protocol requires a new tag.")
    p.add_argument("--dataset", default="all", choices=("all", "movielens", "yelp"))
    p.add_argument("--sizes", default="1,5,10,50,100,200,500")
    p.add_argument("--fractions", default="0.05,0.10,0.20,0.40")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--variants", default="all")
    p.add_argument("--systems", default="all")
    p.add_argument("--shard", default="0/1", help="Batch shard index/count; index starts at zero.")
    return p


def driver_arguments(args) -> list[str]:
    if args.draws < 1:
        raise ValueError("--draws must be positive.")
    tag = args.tag or f"paper_{args.track}_scopefix_v032"
    if not tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in tag):
        raise ValueError("--tag must contain only letters, numbers, underscores, or hyphens.")
    try:
        index, count = (int(v) for v in args.shard.split("/"))
    except ValueError as error:
        raise ValueError("--shard must be an index/count pair.") from error
    if not 0 <= index < count:
        raise ValueError("--shard requires 0 <= index < count.")
    return [args.action, "large" if args.track == "counts" else "fractions",
            "--config", args.config, "--tag", tag, "--dataset", args.dataset,
            "--sizes", args.sizes, "--fractions", args.fractions,
            "--draws", str(args.draws), "--variants", args.variants,
            "--systems", args.systems, "--shard", args.shard]


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    forwarded = driver_arguments(args)
    os.chdir(PROJECT)
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    verify_sources()
    spec = importlib.util.spec_from_file_location("request2forget_batch_driver", PROJECT / "scripts/batch_unlearning.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    original_run = driver.run_plan

    def execute(cfg, plan, out, shard):
        from request2forget.common import atomic_json
        from request2forget.validation import freeze_resources, require_preflight
        freeze_resources(cfg)
        require_preflight(cfg)
        manifest = install_batch_optimization()
        manifest.update(created_utc=datetime.now(timezone.utc).isoformat(),
                        command=forwarded, wrapper_sha256=sha256(Path(__file__)),
                        support_sha256=sha256(PROJECT / "scripts/release_support.py"),
                        driver_sha256=sha256(PROJECT / "scripts/batch_unlearning.py"),
                        plan_sha256=sha256(out / "plan.json"),
                        configuration_sha256=sha256(Path(cfg["_config_file"])))
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:12] + ".json"
        path = out / "runtime" / name
        atomic_json(path, manifest)
        print("Batch execution provenance: " + str(path), flush=True)
        return original_run(cfg, plan, out, shard)

    driver.run_plan = execute
    return driver.main(forwarded)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed jobs remain saved; repeat the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print("BATCH STOPPED: " + str(error), file=sys.stderr)
        raise SystemExit(2)
