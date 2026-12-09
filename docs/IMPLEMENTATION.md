# Implementation and shared protocol

Request2Forget evaluates a common request-to-record-to-update pipeline. The supplied source and model lock files identify the implementation revisions used by the experiment.

## Resolution and generation

| Component | Implementation |
| --- | --- |
| Template generation | Text2Forget's template bank with slots expressing complete multi-record conditions. |
| Retrieval resolution | Text2Forget's `HybridIndex` and `resolve_targets`, applied to the record registry with the non-FAISS path. |
| Executable-query resolution | LLM-generated read-only SQLite queries over the declared relational representation. |
| Scope resolution | Structured semantic parsing followed by deterministic record selection and final validation. |
| Scope-unchecked condition | The same parsed candidate with the final acceptance check disabled. |
| Generation models | Qwen3-8B and Mistral-Nemo-Instruct-2407 at the pinned revisions. |

Each source interaction retains a record identity, including parallel user-business reviews. Resolver inputs contain public descriptors and requester context. Construction specifications and human labels remain evaluation references. Candidate entity names help resolve mentioned entities; query predicates determine the selected population.

## Graph updates

The protocol uses original GCN and GAT models with fixed node features, a common training split, typed negative sampling, and retained-training-graph inference. Each interaction contributes both message directions. Independent cases start from the corresponding original checkpoint. Retraining starts from the recorded initial state using the shared training schedule.

| Result name | Executed operator |
| --- | --- |
| `retrain` | Retraining on the retained training graph from the initial state. |
| `utu` | Unlink the supplied training interactions; retain the original learned weights. |
| `gnndelete` | GNNDelete's GCN/GAT deletion layers and `GNNDeleteNodeembTrainer.train_fullbatch`, using the joint `both_all` loss. |
| `d2dgn_embed` | D2DGN's released embedding-distillation `BadTeacherTrainerEmbed.train_fullbatch` variant. |
| `inpo` | INPO's source GCN, NORA influence calculation, and `NPOTrainer.train_fullbatch`. This condition uses GCN. |

Selected source definitions are loaded with an AST-based adapter. The adapters record loaded source hashes and portability changes in `adapter_provenance.json`. The common protocol uses development-selected fixed epoch budgets, common evaluation populations, and common negative sampling. These settings specify the comparison performed by Request2Forget.

### Method adaptations

GNNDelete freezes the pretrained backbone and trains its deletion layers. The selected path removes unused quadratic mask allocations after checking their absence from subsequent source loads. Gradients are cleared at each epoch, and empty local comparisons contribute zero local loss.

D2DGN uses the released embedding trainer's active forgetting comparison and fixed loss mixing. This implementation identifies the embedding-distillation variant explicitly in result names.

INPO transfers the pretrained GCN parameters into its source model and checks output equivalence at preflight. A PyTorch adapter implements the specific DGL message operations needed by the influence calculation. Influence is evaluated on active training nodes; isolates receive zero influence. Nonfinite remaining values stop the operation with a recorded failure.

### CPU preparation optimization

The batch runner hoists `set(remove_ids)` out of the retained-record filtering comprehension. Membership tests use the same IDs and preserve record ordering. The runner checks the recorded function identity, applies this specific transformation, and records the original and optimized function hashes. It does not alter the GNN operator or its objective. The reference transformation is stored in `provenance/performance_set_hoist_v1/`.

## Dependency identities

`upstream/sources.lock.json` records source commits and required-file hashes for Text2Forget, GNNDelete, D2DGN, INPO, and the optional SyntheT2C prompt interface. `upstream/models.lock.json` records the generation and embedding model revisions. The optional SyntheT2C interface is separate from the SQLite resolver used in the study.
