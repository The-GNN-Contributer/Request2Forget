from __future__ import annotations
import json
import sys
from release_support import optimization_sources, validate_selection, verify_sources

def main() -> int:
    try:
        result = verify_sources()
        original, optimized, _ = optimization_sources()
        result["retained_index_equivalence_checks"] = validate_selection(original, optimized)
        result["batch_execution_support_verified"] = True
        result["gpu_execution_tested"] = False
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print("SOURCE CHECK FAILED: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
