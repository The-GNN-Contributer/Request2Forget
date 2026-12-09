# Release and experiment identity

Request2Forget 1.0.0 provides the public Python namespace, command interface, and frozen benchmark for the companion study. The benchmark retains the experimental reference version `scopefix_v032`. This identifier records a reference version; the semantic fields and resolver condition names describe the evaluated deletion conditions.

## Source correspondence

The experiment and the public release have separate source identities:

| File | Meaning |
| --- | --- |
| `provenance/scientific_code.lock.json` | Immutable hashes of the 24 modules associated with the recorded experiment. |
| `provenance/release_code.lock.json` | Hashes of the 24 modules in this release. |
| `provenance/namespace_migration.json` | Exact module-by-module correspondence between those identities. |
| `provenance/runtime_support.json` | Release source, batch-driver, migration-manifest, and optimization checks. |
| `provenance/package_files.sha256` | File inventory and checksums for the distributed repository. |

Eighteen scientific modules retain their exact bytes. Six modules change the public namespace, runtime labels, package version, or help text. The learning objectives, request selection, evaluation populations, and metric definitions retain their existing implementations. The migration manifest records the input archive fingerprint and both source maps.

The frozen benchmark retains the original experiment's source lock. Import validates the benchmark against that exact original map and validates the executing source against the corresponding release map. Unknown source differences fail validation. The hash correspondence keeps the historical experiment identifiable while allowing the public namespace to evolve.

## Benchmark correspondence

The benchmark manifest records the original export fingerprint and the representation changes. Thirty-one of its 33 payload files retain their exact bytes. The two batch-definition files change only their schema namespace. Request texts, scenario identifiers, annotations, human target sets, draw memberships, and numerical budgets are preserved. Manifest and inventory checksums describe the release representation.

## Reproduction

Run `python scripts/verify_source.py` to verify the source correspondence and retained-record preparation optimization. Run `python scripts/inspect_benchmark.py --benchmark benchmark` to verify the included corpus and references. The README describes preparation of the source datasets, frozen-benchmark import, and the complete experiment commands.

Software verification checks the release, its interfaces, and its input identities. Reproducing model outcomes requires the full experiment environment and the recorded source datasets and model revisions. Each new run records its own configuration and source locks.
