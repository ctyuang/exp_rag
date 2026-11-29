# Enterprise RAG Lab

Python experiments for choosing a RAG method and encoder for enterprise agents. Compare evidence recovery and generated answers alongside latency, preparation work, hardware requirements and cost. The experiment order is **methods → corpora/domains/languages → encoders and other hyperparameters**. A larger recall score alone does not establish deployment suitability.

The first LegalBench pilot is preserved in `outputs/legalbench-small-debug/`. Its original configuration and metrics remain unchanged. The previous guide is archived in [docs/legacy-pilot.md](docs/legacy-pilot.md), including the normalized data format and earlier commands.

## Public-corpus experiments now running

See [the public-study report](reports/public-study-v1/README.md) for the live queue, completed comparisons, dataset-specific annotation limits, and outstanding downloads. The English and Chinese pilots use the agreed fixed retrieval budgets; generation is disabled for this phase. A running job is not a completed result.

[Consolidated comparison CSV](reports/public-study-v1/comparison/comparison.csv) includes completed runs only. Detailed state is in `outputs/public-study-v1/queue.json` and `preparation-state.json`. The original LegalBench pilot remains unchanged.

Dataset conversion extras can be installed with `python -m pip install -r requirements-datasets.txt`. `python -m raglab import-corpus --help` lists the added corpus adapters. Import reports record source hashes, exclusions and unmappable evidence; they must be read alongside scores. The report distinguishes retrieval adaptations from each benchmark's native task.

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The existing `.venv` can continue to be used. Python 3.11+ is required. Semantic encoders and optional cross-encoder reranking use Sentence Transformers. `requirements-milvus.txt` additionally installs the Milvus client; it does not start a database server. The default exact-search backend needs no server.

For an entirely offline plumbing check, the hash fixture uses only the Python standard library:

```bash
python -m raglab run-suite \
  --config configs/suites/offline-smoke.toml \
  --output outputs/offline-smoke/my-first-run
```

Use a new output path for each execution. Hash embeddings check the pipeline; their retrieval scores are **not semantic benchmark results**. Real encoders may need an initial model/tokenizer download, after which CPU inference is local.

## Organization

```text
configs/
  methods/                  # dense, bm25, hybrid, hybrid_rerank
  corpora/                  # corpus/queries paths and frozen query selection
  encoders/                 # model, prompts, revision, device, batching
  profiles/                 # shared chunking, retrieval and generation controls
  suites/                   # method × corpus × encoder matrices
  experiments/              # convenient composed single-run configs
  query_sets/               # versioned query IDs; no document text
raglab/
  datasets/                 # normalized schema and dataset importers
  encoders/                 # frozen encoders and offline fixture
  retrievers/               # lexical retrieval, rank fusion and reranking
  stores/                   # exact vectors and Milvus
  evaluation/               # retrieval, answer diagnostics and performance
  experiments/              # execution, suite planning and reports
  artifacts.py              # reusable chunks and checkpointed embeddings
  config.py                 # config composition and validation
  cli.py                    # command-line entry points
examples/enterprise/         # small synthetic English/Chinese plumbing fixture

data/
  raw/<corpus>/             # downloaded originals
  processed/<corpus>/<v>/    # normalized corpus.jsonl, queries.jsonl, import manifest
artifacts/
  chunks/<fingerprint>/
  embeddings/<fingerprint>/  # vectors.sqlite3; committed in bounded checkpoints
  indexes/<fingerprint>/     # exact-index description referencing chunks/vectors
outputs/<suite>/<run-id>/    # immutable run or suite execution, including comparisons
reports/<study>/             # comparisons assembled from completed runs
```

`data/`, `artifacts/`, `outputs/`, `reports/`, `.env` and `.venv/` are ignored by version control. Keep experimental configuration and public query IDs under `configs/`; store downloaded texts and generated artifacts separately.

Existing root configs and Python imports remain supported. Existing output directories were not moved. `data/legalbench` is a compatibility link to `data/processed/legalbench/v1`; commands that reference the former path continue to work.

## Fixed comparison protocol

[configs/profiles/baseline-v1.toml](configs/profiles/baseline-v1.toml) defines the initial shared controls:

| Setting | Value |
|---|---|
| Chunk size / overlap | 256 / 32 tokens, including prompt/special-token accounting |
| Canonical chunk tokenizer | BGE-small English, independent of the embedding encoder |
| Retrieval evaluation cutoffs | 5, 10, 20 chunks |
| Candidate depth | 50 |
| Context candidate limit | 10 chunks |
| Final source-context budget | **12,000 Unicode characters**, including source headers |
| Reciprocal rank fusion constant | 60 |
| LegalBench question subset | The same 50 IDs as the completed pilot; seed 42 |
| Encoder weights | Frozen |
| Answer generation | Disabled until explicitly enabled |
| Query concurrency | 1 |

Each suite selects a profile and enumerates methods, corpora and encoders. Entries execute in that order. Corpus size is not reduced when sampling questions. Each corpus receives a frozen question-ID file, reused across methods, encoders and repetitions.

A canonical tokenizer keeps source chunks fixed when comparing embedding encoders. The encoder still checks its actual prompted inputs against its own maximum length and fails instead of silently truncating. A different encoder may require a smaller shared chunk budget; make that a separately named profile. Use `multilingual-v1.toml` for a shared multilingual-E5 tokenizer and its passage prompt when setting up a multilingual suite. Token counts under different tokenizers do not define identical source slices.

Changing top-k, context length or chunking belongs in a separate versioned profile/suite. Within a suite, component configs cannot silently change shared dataset, chunking, retrieval or generation controls. Encoder sweeps share the same chunks, query IDs and retrieval budgets. BM25 does not use the selected encoder; duplicate BM25 rows across encoder settings should not be treated as independent improvements.

## Plan and run the next LegalBench comparison

Inspect the matrix without model loading, corpus processing, API calls or output creation:

```bash
python -m raglab run-suite \
  --config configs/suites/legalbench-methods-v1.toml --dry-run
```

The supplied matrix compares dense retrieval, BM25 and dense+BM25 reciprocal rank fusion with BGE-small English on the original 50 LegalBench questions. `hybrid_rerank.toml` is an optional fourth method, with a larger cross-encoder that can be expensive on CPU. It is intentionally absent from the initial laptop suite.

Prepare the dense method's chunks and embeddings first, with no answer-generation calls:

```bash
python -m raglab prepare \
  --config configs/experiments/legalbench-dense-v1.toml \
  --output outputs/legalbench-methods-v1/preparation-01 --debug
```

Then execute the suite:

```bash
python -m raglab run-suite \
  --config configs/suites/legalbench-methods-v1.toml \
  --output outputs/legalbench-methods-v1/run-01 --debug
```

Preparation is optional: a suite builds missing artifacts itself. Document encoding can still take a long time on the **first** build; subsequent compatible dense/hybrid runs reuse it. The completed original pilot did not persist document vectors, so its old outputs cannot supply this new cache. No full LegalBench encoding or paid API experiment was started as part of this reorganization.

The single-run command also accepts composed configs:

```bash
python -m raglab run \
  --config configs/experiments/legalbench-dense-v1.toml \
  --output outputs/legalbench-methods-v1/dense-01 --debug
```

Config files can declare `include = ["relative/component.toml", ...]`. Later includes override earlier ones; the declaring file overrides its includes. Tables merge recursively; arrays replace. Dataset and artifact paths resolve relative to the **file declaring them**, regardless of your working directory.

## Add a corpus, encoder or method comparison

Place downloaded data in `data/raw/<corpus>/`, normalize it into a versioned directory, and validate it. The official LegalBench importer remains available:

```bash
python -m raglab import-legalbench \
  --root data/raw/legalbench \
  --output data/processed/legalbench/v2

python -m raglab validate \
  --corpus data/processed/legalbench/v2/corpus.jsonl \
  --queries data/processed/legalbench/v2/queries.jsonl
```

Importers refuse to overwrite existing datasets. Do not run the example import against the existing `v1` directory. Each normalized corpus needs document IDs and exact text; questions need relevant document IDs and/or source-character evidence spans. See [the schema examples](docs/legacy-pilot.md#normalized-data). A new benchmark may require a new importer and different annotation handling. Merely adding a dataset filename does not convert its ground truth into evidence spans.

Add a corpus component and list it in a suite. English/Chinese metadata and per-language reporting are supported; only the LegalBench importer and synthetic bilingual fixture are bundled today. HR, governance, finance and operational benchmarks must be obtained, licensed and normalized separately. Keep evaluation questions separate from any future tuning split.

To compare encoders, add their component files to the suite's `encoders` array. To compare implemented methods, add entries to `methods`. A new retrieval algorithm also needs implementation and validation; a TOML entry alone does not implement an algorithm. To vary shared controls, copy/version the profile and reference it from a separate suite.

Before a full new-encoder run, measure a bounded sample:

```bash
python -m raglab benchmark-encoder \
  --config configs/experiments/legalbench-dense-v1.toml \
  --sample-size 256 --output outputs/encoder-benchmarks/bge-small-01 --debug
```

This benchmark does not call an LLM or establish retrieval quality. The full corpus is still chunked to obtain a representative sample.

## Cache behavior and storage

Chunk fingerprints include corpus content, the chunk recipe, tokenizer identity and implementation/dependency versions. Embedding fingerprints additionally include the encoder settings and immutable revision. Changing retrieval k or context length can reuse the same embeddings; changing the corpus, source chunks, model revision or document prompt cannot.

An already cached Hugging Face snapshot is pinned automatically. You can explicitly set `encoder.revision` and `chunking.tokenizer.revision` to immutable 40-character commit hashes. Floating revisions that cannot be resolved are not eligible for persistent embedding reuse. The resolved config is saved in each run. First-time downloads can establish the tokenizer snapshot before its chunks are saved. If a distinct embedding model remains unpinned on its first load, caching for those vectors is skipped; pin its revision before an expensive experiment.

Document vectors are committed in SQLite checkpoints (256 chunks in the real profile). If interrupted, use a **new output directory** with the same compatible config; completed checkpoints resume automatically. Only the unfinished block must be recomputed. Cached vectors are checked for ordering, dimensions, finite values and checksums. Corrupt artifacts cause an error rather than silently changing results. Run suites sequentially; an embedding cache admits one writer at a time. Keep the artifact directory until all studies that reference it are finished.

Exact cosine search reconstructs its in-memory view from cached vectors and chunks; there is no trained ANN index to reload. Milvus remains supported for dense candidate search, while BM25 and fusion run locally. The current Milvus adapter creates a new run-specific FLAT collection and retains it for inspection. **Milvus collection reuse is not implemented**; cached document embeddings can still avoid encoding work. Milvus was not started or exercised by this reorganization.

Query embeddings are computed inside each query/method execution so measured latency includes online encoding. Document caching is not a query-response cache. Cross-encoder reranking scores query/chunk pairs and does not use a vector index for that step.

## DeepSeek generation and cost settings

No local LLM server is required. To enable answer generation, use a new profile/config with `generation.enabled = true`; the baseline profile already contains DeepSeek endpoint settings. Preserve the same generator, prompt, settings and question IDs when comparing methods. Repeating a generation-enabled suite makes fresh API calls even when embeddings are cached.

Set `DEEPSEEK_API_KEY` in your shell or the repository `.env`, which the existing credentials loader reads automatically. An existing `.env` can continue to be used. Environment variables take precedence; `.env` loading does not export variables into your interactive shell. Do not put literal credentials in TOML.

```bash
export DEEPSEEK_API_KEY='YOUR_KEY'
```

For local cost estimates, optionally add a `[cost]` table to your profile. Supply your own currency, `input_per_million_tokens`, `output_per_million_tokens`, and/or `compute_per_hour` rates. No provider rates are assumed or fetched. API estimates use actual returned prompt/completion token counts and the flat rates you supply; discounts, provider cache tiers, tax and unrecorded retries are excluded. Unknown costs are `null`, not zero. Disabled generation has zero generation API cost, but local compute is not assumed free. Compute estimates multiply measured wall time by your rate; they are not an energy meter or cloud invoice.

## Results and interpretation

Each evaluation run contains:

| File | Purpose |
|---|---|
| `resolved-config.toml` | Fully merged settings and resolved paths/model revision when available |
| `manifest.json` | Data hashes, selected query IDs, versions, encoder details, setup timing, cache references, status |
| `predictions.jsonl` | Per-question retrieved chunks, packed context, response, metrics and phase timings |
| `summary.json` | Existing aggregate format, retained for compatibility |
| `quality.json` | Retrieval/context/answer diagnostics without latency fields |
| `performance.json` | Mean/p50/p95 latency, observed API usage, supplied cost estimates and hardware |
| `progress.log` | Timestamped stages and heartbeats when `--debug` is enabled |

A suite additionally saves its plan/status in `suite-manifest.json`, the question lists in `query_sets/`, composed input configs in `configs/`, and one run directory per matrix entry under `runs/`. `comparison/comparison.csv` and `.json` collect the completed runs, including partial progress if a later entry fails. Existing run/suite paths are never overwritten. After interruption, start a new suite path; document checkpoints remain reusable, but completed API answers are not automatically resumed.

Create a separate comparison from any completed evaluation runs without calling an encoder or LLM:

```bash
python -m raglab report \
  --runs outputs/legalbench-small-debug \
  --output reports/legalbench-first-experiment-review
```

`reports/legalbench-first-experiment/` already contains a comparison of the preserved first pilot. Legacy runs have missing telemetry fields; their original retrieval timing excluded query encoding and must not be compared directly to new end-to-end timing.

Read the quality measures together:

- **Document recall@k:** relevant source documents represented among the first k retrieved chunks. It diagnoses finding the right source, even if the answering passage was missed.
- **Evidence recall@k:** fraction of annotated source spans fully covered by the retrieved chunks' union. `all_evidence@k` requires every annotated span to be fully covered. Character coverage gives an additional partial-coverage diagnostic.
- **Context metrics:** the same checks on the actual source slices packed into the final prompt after top-k selection and the 12,000-character budget. They measure evidence survival under that serving budget.
- **Answer EM/F1:** lexical diagnostics when reference answers exist. They do not measure faithfulness, citation correctness or business correctness. Retrieval completeness alone does not establish hallucination rates.

Latency includes document-permission filtering, query encoding, search/reranking, context packing and optional generation; gold scoring and result writing are excluded. Setup timing includes dataset/chunk preparation and model/index loading/building. Artifact telemetry distinguishes this run's build/load work from historical embedding build time. p95 from 50 sequential questions is a pilot diagnostic, not a production service guarantee. Debug logging adds overhead. Peak RSS is the process-lifetime high-water mark, so later suite entries can inherit an earlier memory peak; use separate processes for isolated memory comparisons. No GPU memory, production load or concurrent-serving benchmark is claimed.

Select deployable candidates using quality floors, latency/cost ceilings and available hardware; validate answer faithfulness and representative enterprise workloads separately. This repository reports the tradeoffs rather than assigning an automatic winner.

## Checks

```bash
python -m unittest discover -s tests -v
```

Tests cover source/evidence offsets, permission filtering, import failures, config composition, fixed suite controls, interruption/resume and cache corruption, embedding reuse, generation-free preparation, latency/cost reporting and offline suite execution. They make no paid API calls and load no real model weights.

For moving the stopped public-corpus study to another machine, see [GPU migration notes](docs/GPU_MIGRATION.md). Generated datasets, artifacts, outputs, reports, and model caches must be transferred separately from Git.
