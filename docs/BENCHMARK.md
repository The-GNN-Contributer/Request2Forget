# Benchmark artifacts and record identity

The benchmark is the request corpus, its semantic references, and the evaluation definitions. Raw MovieLens and Yelp data supply the underlying application registries. Trained models, resolver predictions, and cached model updates are outputs of an evaluation on that benchmark.

## Components

| Component | Frozen artifact path | Purpose |
| --- | --- | --- |
| Request texts | `benchmark/scopefix_v032/requests/{dataset}.jsonl` | 5,000 requests per dataset, each with a request ID, scenario ID, variant, split, requester context, and text. |
| Construction specifications | `benchmark/scopefix_v032/construction/{dataset}.jsonl` | 1,000 scenarios per dataset, including the generating plan and application-level targets. |
| Human reference | `benchmark/scopefix_v032/references/human.jsonl` | The 300 sentence-level interpretations and executable-reference status. |
| Annotation-ID mapping | `benchmark/scopefix_v032/references/annotation_key.jsonl` | Connects blinded annotation IDs to request and scenario IDs. |
| Original annotation | `benchmark/scopefix_v032/references/original/` | Separate A/B submissions and adjudication inputs and decisions. |
| Reference revision history | `benchmark/scopefix_v032/references/history/` | Pre-review reference, review tasks, decisions, reasons, and finalization hashes. |
| Registry fingerprints | `benchmark/scopefix_v032/registries/{dataset}/manifest.json` | Provider-file hashes, sampling parameters, graph counts, split policy, and registry identity. |
| Item catalogs | `benchmark/scopefix_v032/registries/{dataset}/item_catalog.json` | The public item descriptors available through the annotation interface. |
| Individual cases | `benchmark/scopefix_v032/evaluation/individual/{dataset}.json` | The 29 MovieLens and 30 Yelp selected request definitions. |
| Batch definitions | `benchmark/scopefix_v032/evaluation/batches/{counts,fractions}.json` | Scenario membership, request mappings, draw seeds, budgets, reference unions, and reference-size random controls. |
| Export manifest | `benchmark/manifest.json` | Hashes, file sizes, source identities, and transformations used in a frozen export. |

These paths specify the frozen benchmark included in this repository. A fresh run creates the corresponding working files under its run directory, as listed in the main README. The top-level manifest records 33 payload files. Run `python scripts/inspect_benchmark.py --benchmark benchmark` from the repository root to verify the payloads and inspect their counts without loading a model.

## Request conditions

Each scenario has five textual variants: `template`, `qwen_paraphrase`, `qwen_direct`, `mistral_paraphrase`, and `mistral_direct`. Each dataset contains 200 development scenarios and 800 test scenarios. Variants from one scenario share the scenario identity. Split by scenario when designing a new evaluation to preserve the intended grouping.

Use `text` and the permitted requester/catalog context as resolver inputs. Originating construction plans and target sets support generation analysis. The human reference records the human interpretation of the annotated sentence. These references have different roles and remain separate files.

## Human-reference version

The `scopefix_v032` version comprises 300 annotations: 150 per dataset. Its final evaluation reference contains 280 executable sets and 20 combined ambiguous or unsupported outcomes. A `null` target denotes a non-executable reference. An executable empty list has a different meaning.

The original submissions, adjudication, and targeted review remain separately identifiable. A change in semantic decisions creates a new reference version; report that version with any revised scores. The aggregate original agreement is also supplied in `protocol/annotation/agreement.json`.

## Registry reconstruction

Application record IDs refer to the sampled registry, including non-training records. To use those IDs in graph experiments, obtain the matching source datasets and run preparation with the recorded sampling/split settings. Compare the prepared registry and source hashes with the manifests. Training removal is the intersection of an application-level selection with the training-record IDs.

The graph fingerprints distinguish source identity from sampling configuration. Matching only the number of records is insufficient for joining target IDs to the intended registry. The raw provider files remain separately obtained under the providers' terms.

After preparing a matching registry in a new run, `scripts/import_benchmark.py` imports the exact request texts, final human reference, original judgments, item catalogs, and reference history. It checks the export manifest and joins before copying. It compares the prepared scenarios with the frozen specifications and keeps the locally generated runtime locks. The README supplies the check and import commands. The subsequent resolution and model-update stages evaluate those frozen inputs.

## Compact batch schema

The `request2forget.compact_batch_definitions.v1` representation records the reference and random-reference conditions, scenario/request membership, requested budget, achieved fraction, and source-plan/case hashes. It supports inspection and construction of new resolver comparisons. Resolver-specific predicted unions are evaluation outputs and are stored in the full run, rather than duplicated in this compact benchmark.

The compact export is a benchmark schema. The execution driver's `plan.json` and `cases/` layout is a working-run schema. The full run retains the prediction records required for native batch execution.

## Results and checkpoints

For table reconstruction, use the consolidated numerical CSVs and the completed-batch archive produced by `scripts/collect_completed_batches.py`. The archive contains `status.json`, skipped-budget records, grouping columns, and provenance with the metric rows. `scripts/analyze_batches.py` reads that completed-batch archive directly. Numerical outcomes are evaluation outputs and are separate from the included benchmark definitions.

For model inspection, original checkpoints can be released separately with their configuration and input identities. The complete cache of every retraining and unlearning set is optional for benchmark use and for analysis of saved numerical results. Re-running the model comparisons requires model execution or matching saved checkpoints in addition to the benchmark.
