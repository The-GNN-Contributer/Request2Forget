# Request2Forget

Request2Forget studies how natural-language deletion requests identify records and how the resulting forget-sets affect graph-unlearning evaluation. The protocol connects request construction, human semantic interpretation, automated record resolution, and model updates. It includes individual requests, request-count batches, and training-fraction batches.

Companion manuscript: **When Language Specifies What to Forget: Evaluating Request-Driven Graph Unlearning**.

This release includes the implementation and the frozen benchmark in one repository. The benchmark contains 10,000 request texts, 2,000 originating scenarios, 300 human semantic references with their annotation history, 59 individual evaluation cases, and 60 batch definitions. The software version is **1.0.0**; the experimental reference version is **scopefix_v032**.

## Start here

Run all commands from this directory. To inspect the included benchmark using Python's standard library:

```bat
python scripts/inspect_benchmark.py --benchmark "Request2Forget Benchmark v1.0"
```

The command verifies file hashes, counts, and reference joins and prints a JSON summary. It needs no source datasets, model downloads, or GPU. The request texts are in `benchmark/scopefix_v032/requests/`; the human interpretations are in `benchmark/scopefix_v032/references/human.jsonl`.

For a full reproduction, follow Sections 1–6 below: install the experiment environment, configure the source datasets, prepare the matching registry, import the included frozen benchmark, and execute the resolution and model comparisons. For existing numerical results, follow the CPU analysis route in Section 1 and the commands in Section 7.

## What you can run

| Workflow | Inputs | Computation |
| --- | --- | --- |
| Evaluate a frozen benchmark | Frozen requests/references and the matching MovieLens/Yelp source datasets | Resolver inference and GNN training; request generation and annotation are reused |
| Rebuild the experimental pipeline | MovieLens 1M, the Yelp Academic Dataset, and human annotations collected through the included interface | LLM inference and GNN training |
| Run request-count and fraction comparisons | A completed core run containing requests, final human references, resolver predictions, original models, and tuning settings | GNN updates and retraining; saved resolver predictions are reused |
| Analyze stored batch outcomes | A completed-batch results archive | CPU analysis; no model inference or training |

This repository supplies the implementation, frozen benchmark, pinned source/model revisions, paper configuration, selected hyperparameters, annotation interface, and analysis programs. The commands below create run artifacts in `runs/reproduction_scopefix_v032`. The benchmark preserves the exact request texts and human-reference versions for this evaluation; its schema is described in [docs/BENCHMARK.md](docs/BENCHMARK.md). Raw provider datasets, model weights, numerical result archives, and generated checkpoints are obtained or created separately.

## 1. Installation

Run commands from the repository root, the directory containing `pyproject.toml` and this README. The reference environment uses Python 3.11, PyTorch 2.7.1 with CUDA 12.8, PyG 2.6.1, and 4-bit LLM loading. The recorded experiment environment uses an NVIDIA RTX 4080. Available GPU memory, model loading, and adapter execution are checked by the preflight commands below.

### Windows Command Prompt

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements/reference-environment.windows.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . --no-deps
python -m pip check
```

The requirements file records the package versions used in the experiment. The CUDA wheel index follows the [official PyTorch 2.7.1 installation instructions](https://pytorch.org/get-started/previous-versions/). PyG's installation guidance is available in its [version 2.6.1 documentation](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html).

The Python commands below also use portable path arguments. On Linux, create the environment with `python3.11 -m venv .venv` and activate it with `source .venv/bin/activate`; platform support is checked on the actual execution machine.

### CPU analysis environment

For analysis of an existing results archive, install only the base package:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -e .
```

For an existing completed-batch archive, run:

```bat
python scripts/analyze_batches.py --archive "results/completed_batches.zip" --output results/batch_analysis
```

This analysis command uses the base environment. Core pipeline reporting, LLM inference, and graph execution use the full experiment environment.

## 2. Configure the data and output directory

Obtain the [Yelp Academic Dataset](https://business.yelp.com/data/resources/open-dataset/) under its data-use terms. The local directory must contain:

```text
yelp_academic_dataset_business.json
yelp_academic_dataset_review.json
```

Create a local configuration, replacing the example dataset path with your own:

```bat
python scripts/configure_run.py --yelp-dir "D:\Datasets\Yelp"
```

This creates `configs/local.yaml`, with output under `runs/reproduction_scopefix_v032`. The paper's scientific settings are preserved. To use an existing MovieLens directory or a different output directory:

```bat
python scripts/configure_run.py --yelp-dir "D:\Datasets\Yelp" --movielens-dir "D:\Datasets\ml-1m" --run-dir "runs/my_reproduction"
```

If MovieLens is not already present, review its [dataset terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt), then download it:

```bat
python -m request2forget --config configs/local.yaml download movielens --accept-terms
```

The first execution freezes the configuration and source identities for that run. Configure all paths before execution. Use a new configuration file and run directory when changing a scientific setting.

## 3. Verify the implementation and initialize dependencies

```bat
python scripts/verify_source.py
python -m request2forget --config configs/local.yaml plan
python -m request2forget --config configs/local.yaml bootstrap --models
python -m request2forget --config configs/local.yaml check-runtime
python -m request2forget --config configs/local.yaml verify-upstream
python -m request2forget --config configs/local.yaml verify-llms
```

`verify_source.py` checks the 24 scientific modules against the release hashes and verifies their recorded correspondence to the experiment source. `plan` prints the experiment dimensions without training. `bootstrap` fetches the upstream implementations at the revisions in `upstream/sources.lock.json` and verifies the pinned model identities in `upstream/models.lock.json`. Model weights are downloaded when the corresponding model is first loaded. The preflight commands check the CUDA environment, execute small adapter checks, and test model loading and a short inference call. Inspect a reported failure before starting the full run.

The paper configuration contains 1,000 scenarios per dataset, five request variants per scenario, seven resolver configurations, two graph backbones, and three training seeds. The 300 annotation tasks are a sampled subset of the 10,000 generated requests.

## 4. Prepare requests and human references

### Prepare the graph registry

```bat
python -m request2forget --config configs/local.yaml run prepare
```

Then choose the frozen-benchmark route or create a new corpus.

### Use the frozen benchmark

The frozen export is included at `benchmark/`, with `benchmark/manifest.json` and `benchmark/scopefix_v032/` inside. After preparing the registry, check its identity and import the request/reference artifacts:

```bat
python scripts/import_benchmark.py --config configs/local.yaml --benchmark benchmark --check-only
python scripts/import_benchmark.py --config configs/local.yaml --benchmark benchmark
```

The importer verifies the corpus manifest, scientific configuration, dependency revisions, prepared registry identity, scenario/request joins, and reference history. It preserves the final reference and records `benchmark_import.json` in the new run. A successful import supplies the saved request texts and human judgments. Continue directly to [Section 5](#5-run-resolution-and-individual-request-experiments).

### Create a new corpus and reference

Use this route for a new realization of the request-generation protocol:

```bat
python -m request2forget --config configs/local.yaml run generate
python -m request2forget --config configs/local.yaml annotations export
```

Generation creates the template, direct-generation, and paraphrase conditions. The two LLM families are Qwen3-8B and Mistral-Nemo-Instruct-2407. Generation uses sampling, so a newly generated corpus is a new realization of the protocol. Retain its request files when reporting or comparing results.

### Collect the two original annotation submissions

Start annotator A's interface:

```bat
python -m request2forget --config configs/local.yaml annotate --reviewer A --port 8765
```

Open/Share `http://127.0.0.1:8765`, complete and save the judgments, and stop the server with `Ctrl+C`. Have annotator B complete the separate task file independently:

```bat
python -m request2forget --config configs/local.yaml annotate --reviewer B --port 8766
```

Open/Share `http://127.0.0.1:8766`. Each interface displays the request, requester context, public catalog search, and semantic fields. Original annotation uses separately ordered task files and each annotator's own saved responses. The annotation instructions and reference versioning are described in [docs/ANNOTATION.md](docs/ANNOTATION.md).

### Compute agreement and adjudicate disagreements

```bat
python -m request2forget --config configs/local.yaml annotations merge
```

If the command exits with code `3`, it has created the disagreement tasks. Complete them through the adjudication interface:

```bat
python -m request2forget --config configs/local.yaml annotate --reviewer adjudication --port 8767
```

Open/Share `http://127.0.0.1:8767`, save the decisions, stop the server, then merge:

```bat
python -m request2forget --config configs/local.yaml annotations merge
```

A successful merge writes `annotation/gold.jsonl` and records `status: complete` in `annotation/status.json`. Original agreement is stored separately in `annotation/agreement.json`. Complete any reference quality review and version its decisions before starting held-out evaluation. The paper's reference protocol includes original judgments, adjudication, and a documented targeted review; see [docs/ANNOTATION.md](docs/ANNOTATION.md).

For a frozen benchmark, retain its final reference and original annotation history. The export and merge commands above are the workflow for collecting a new reference; merging original submissions regenerates that reference rather than importing a later reviewed version.

## 5. Run resolution and individual-request experiments

```bat
python -m request2forget --config configs/local.yaml run resolve
python -m request2forget --config configs/local.yaml run audit
python -m request2forget --config configs/local.yaml run train
```

Use the recorded development-selected hyperparameters when reproducing the paper protocol on the matching graph:

```bat
python scripts/use_paper_settings.py --config configs/local.yaml
```

This command checks the configuration, scientific source, and prepared dataset identities before installing `protocol/tuning/selected.json` in the run. For a new dataset or a study that repeats development selection, run the tuning stage instead:

```bat
python -m request2forget --config configs/local.yaml run tune
```

Choose one of these two routes before downstream evaluation. Continue with:

```bat
python -m request2forget --config configs/local.yaml run unlearn
python -m request2forget --config configs/local.yaml run report
```

Individual-request experiments start from the corresponding original checkpoint for each selected request. They compare intended, predicted, and size-matched random removal sets; deletion is independent across requests. The implementation reuses completed outcomes and identical set-level caches when the frozen inputs match.

## 6. Run the batch experiments

Batch construction reads the saved request texts, references, and resolver predictions. The batch execution stage performs the graph updates and retraining for the resulting union sets. The public batch command also applies the recorded CPU preparation optimization, which constructs the removal-ID lookup set once per training call. It records that optimization separately and preserves the selected records and training protocol.

### Request-count series

The paper settings use 1, 5, 10, 50, 100, 200, and 500 requests, three draws, all five request variants, and all seven resolver configurations.

```bat
python scripts/run_batches.py plan counts --config configs/local.yaml
python scripts/run_batches.py run counts --config configs/local.yaml
python scripts/run_batches.py status counts --config configs/local.yaml
python scripts/run_batches.py report counts --config configs/local.yaml
```

Output: `runs/reproduction_scopefix_v032/batch_extension/paper_counts_scopefix_v032/`.

### Training-fraction series

The paper settings use intended removal budgets of 5%, 10%, 20%, and 40% of training records, with three draws. Whole requests determine the selected union; a planned budget can be unreachable in the available request pool.

```bat
python scripts/run_batches.py plan fractions --config configs/local.yaml
python scripts/run_batches.py run fractions --config configs/local.yaml
python scripts/run_batches.py status fractions --config configs/local.yaml
python scripts/run_batches.py report fractions --config configs/local.yaml
```

Output: `runs/reproduction_scopefix_v032/batch_extension/paper_fractions_scopefix_v032/`.

Inspect `batch_plan.csv` and `skipped_budgets.csv` after planning. A completed matrix has `missing_rows: 0` and `execution_complete: true` in `status.json`. The outcome counts retain successful execution, non-execution, and undefined full-training-removal conditions. Analyze those counts alongside model-quality metrics. See [docs/RESULTS.md](docs/RESULTS.md).

To resume an interrupted series, rerun its same `run` command with the same configuration and options. The plan, inputs, and completed set-level work are reused. A changed experiment belongs in a new run or batch tag.

## 7. Analyze and package results

The core report command produces per-request and aggregate tables:

```bat
python -m request2forget --config configs/local.yaml run report
python scripts/review_completed_results.py --run-dir runs/reproduction_scopefix_v032 --section all
```

After both batch series complete, collect the consolidated results and reproduce the numerical analysis:

```bat
python scripts/collect_completed_batches.py --run-dir runs/reproduction_scopefix_v032 --output results/completed_batches.zip
python scripts/analyze_batches.py --archive results/completed_batches.zip --output results/batch_analysis
```

For an existing completed-batch archive, run the second command directly with its path. Both `--archive` and `--output` are required. `analyze_batches.py` writes `integrity.json` and a `tables/` directory. Collection and analysis do not execute model updates. The collector checks reported row counts and retains non-execution and undefined outcomes in the raw CSVs.

### Main output locations

Paths in this table are relative to the run directory, except for the last row.

| Path | Contents |
| --- | --- |
| `data/{dataset}/` | Prepared registry, graph information, and source fingerprints |
| `private/{dataset}/scenarios.jsonl` | Construction specifications and their target sets |
| `generation/{dataset}/requests.jsonl` | Request texts, request/scenario identities, and generation conditions |
| `annotation/` | Original submissions, adjudication, final reference, and agreement |
| `resolution/{dataset}/predictions.jsonl` | Saved resolver outputs and executable selections |
| `tuning/selected.json` | Method settings used for the downstream comparisons |
| `unlearning/` | Selected cases, original models, method results, and reusable set-level caches |
| `reports/` | Individual-request and aggregate analysis tables |
| `batch_extension/{tag}/` | Batch definitions, plans, outcome status, and batch reports |
| `results/batch_analysis/` at repository root | Reconstructed batch-analysis tables and integrity summary |

For a custom `--run-dir`, replace `runs/reproduction_scopefix_v032` in the analysis commands with that directory.

## 8. Reproducibility records

- `configs/paper.yaml` contains the scientific configuration; `configs/local.yaml` contains local paths.
- `upstream/*.lock.json` pins model and upstream implementation revisions.
- `protocol/` contains the paper's selected settings, dataset identities, and aggregate reference statistics.
- `provenance/source_manifest.json` identifies the scientific modules; `scripts/verify_source.py` checks their bytes.
- `provenance/scientific_code.lock.json` retains the experiment's original source identity; `provenance/release_code.lock.json` identifies this release. Their verified correspondence is in `provenance/namespace_migration.json`.
- Run-level configuration, source, resource, and analysis-input locks identify the exact inputs of each execution.
- [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) describes the shared graph protocol and method adaptations.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) identifies source implementations, models, and datasets.

The included frozen request corpus and reference history define the benchmark. Resolver predictions, metric rows, and model caches are outputs of running an evaluation. Keep the request/reference version with the reported results. The compact benchmark and result schemas in [docs/BENCHMARK.md](docs/BENCHMARK.md) support distribution without bundling the large retraining caches or raw provider datasets. See [docs/RELEASE_IDENTITY.md](docs/RELEASE_IDENTITY.md) for the release-to-experiment correspondence.
