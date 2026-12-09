# Reading the results

Request2Forget separates four questions: whether a generated sentence preserves its construction conditions, whether a resolver identifies the records described by the sentence, whether the request yields an executable selection, and how a model update responds to that selection.

## Reference populations

Construction targets support controlled generation analysis across all requests. Human references support sentence-level resolution evaluation on the annotated subset. Record identifiers refer to the complete sampled application registry. Training removal uses the intersection of a selected record set with the training partition.

An individual request is a unit of language evaluation. A batch is a union of member-request selections. Model, method, seed, and control rows repeat those units; the row count is an execution accounting quantity.

## Execution outcomes

| Outcome | Interpretation |
| --- | --- |
| `ok` | The planned operation produces a recorded result; inspect its metrics to assess quality. |
| `unresolved_no_execution` / `no_executable_requests` | The interpretation protocol supplies no executable request selection for that operation. |
| Executable empty training selection | The selected request has no training records to remove; its model-update operation is a no-op. |
| `undefined_all_training_removed` | The supplied selection removes the entire training partition, so the retained-training update is undefined in this protocol. |
| Missing or failed job | Execution is incomplete for that planned cell. |

`status.json` checks completeness against the plan. `skipped_budgets.csv` records unreachable fraction budgets. Read both alongside the metric tables. An empty skipped-budget table is different from a planned condition with no executable request.

## Comparisons

- **Generation fidelity:** compare generated semantics and targets with their originating specifications; retain the human-reference distinction.
- **Resolution:** compare predicted and human-reference sets, including exactness, precision, recall, omissions, excess selections, and execution coverage.
- **Mapping effects:** compare retraining after the predicted set with retraining after the intended set on a common evaluation population.
- **Update effects:** compare an unlearning operator with retraining after the same supplied removal set.
- **Selection composition:** compare request-defined removal and a size-matched random control, each against its own retraining reference.
- **Task utility:** retain the distinction between the fixed test population and the population remaining outside a supplied deletion scope.

Method-quality averages are conditional on the included executable outcomes. Report their denominator and non-execution counts together. Preserve request/scenario grouping when estimating uncertainty and retain draw and seed identities for paired comparisons.

## Reconstructed batch analysis

`scripts/analyze_batches.py` accepts the ZIP produced by `scripts/collect_completed_batches.py`. Its `integrity.json` records manifest/hash and population checks. Its `tables/` directory contains budget coverage, mapping summaries, target-versus-random comparisons, method comparisons, and extreme-selection case summaries.

Saved elapsed times can include cache reuse and different preparation paths. Use the run's performance provenance when comparing time; result-row counts do not equal unique training jobs.
