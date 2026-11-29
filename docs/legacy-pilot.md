# Enterprise RAG Lab

Python experiments for English and Chinese enterprise document retrieval and answering.
The initial implementation uses frozen encoders and compares naive dense RAG, BM25,
hybrid rank fusion, and optional cross-encoder reranking.

**Answer generation uses the DeepSeek API.** The frozen embedding encoder runs
locally to convert questions and documents into vectors. No Ollama or other local
LLM server is needed.

## Environment and dependencies

Use Python 3.11+ and a virtual environment to isolate experiment dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the project and Sentence Transformers (including its PyTorch
dependencies) for the frozen encoder. A GPU is optional; CPU inference works but
can be slower. DeepSeek generation uses Python's standard HTTP library, so it
does not require the OpenAI SDK or a local LLM installation.

For experiments against an existing Milvus server, use this installation instead:

```bash
python -m pip install -r requirements-milvus.txt
```

`pyproject.toml` is the source of dependency version ranges; the requirements files
select its optional extras. These files are not exact-version lockfiles. The run
manifest records relevant installed package versions. Model weights are downloaded
on the first encoder run, separately from package installation.

Activate the environment in each new terminal with `source .venv/bin/activate`;
leave it with `deactivate`. `.venv/` is gitignored. A virtual environment is
recommended, but the offline demo and standard-library tests need no third-party
packages and can run without installing these dependencies.

## Quick start: offline pipeline check

Python 3.11+ is required. The offline demo and tests use only the standard library.
From the repository root:

```bash
python -m raglab validate --corpus examples/enterprise/corpus.jsonl --queries examples/enterprise/queries.jsonl
python -m raglab run --config configs/demo.toml --output outputs/demo
python -m unittest discover -s tests -v
```

The demo contains six synthetic documents and six questions, including Chinese HR
policy, an agreement/amendment, an unsigned draft, restricted payroll, and missing
information. It produces 18 query/method records.

**The demo's deterministic hash encoder tests plumbing only. It is not a semantic
encoder, and its scores must not be presented as embedding-model performance.**
The manifest labels these runs explicitly. Generation is disabled in this demo.

## Debugging slow or apparently stuck runs

Add `--debug` to print flushed, timestamped progress and save it to
`progress.log` inside the new run directory:

```bash
python -m raglab run --config configs/cpu-english.toml --output outputs/legalbench-small-debug --debug
```

Debug output identifies dataset loading, chunk counts, encoder loading, document
and question encoding, index construction, each retrieval method, context packing,
API generation when enabled, and result writing. Encoder details include selected
device, embedding dimension, maximum input length and batch size. Sentence
Transformers also displays its batch progress bar during encoding.

Long stages emit a `WAIT` heartbeat every 10 seconds. This means the process is
still waiting for the operation to return; it is not proof that the model or GPU
is making progress. In particular, `Loading weights` completing does not mean the
corpus has been encoded: encoding every document chunk is a separate, potentially
long operation, especially on CPU. Sampling fewer questions does not reduce corpus
encoding work. Debug messages contain stage names/counts, not credentials,
questions, or document text.

Use Ctrl+C to stop a run. Once its manifest has been initialized, a handled
interruption records `status = "interrupted"` and `active_stage` so you can see
where it stopped. While debug work is in progress, the manifest also records the
active stage. A force kill or power loss cannot update the status. Start retries
with a new output directory; existing runs are preserved. No experiment or API
call is started automatically by enabling this option.

## Smaller local encoders for CPU-only laptops

Use `configs/cpu-english.toml` for the current English LegalBench dataset:

- Frozen `BAAI/bge-small-en-v1.5`, approximately 33M parameters, 384-dimensional vectors.
- CPU device, batch size 16, maximum encoder input 512 tokens.
- Token-aware chunks with a total input budget of 256 tokens and 32 source-token overlap.
- Dense, BM25 and hybrid comparisons; DeepSeek generation disabled initially.

For one shared English/Chinese encoder, use `configs/cpu-multilingual.toml`:
`intfloat/multilingual-e5-small`, approximately 118M parameters, 384-dimensional
vectors, with the required `query: ` and `passage: ` prefixes. Its dataset paths
initially reference English LegalBench; replace them for Chinese/bilingual data.

Measure throughput before starting a full run:

```bash
python -m raglab benchmark-encoder --config configs/cpu-english.toml --sample-size 64 --output outputs/bge-small-timing --debug
```

This loads and tokenizes the full corpus, then encodes only a reproducible random
sample. One warmup batch is excluded from timing. The report `benchmark.json`
records sample chunk IDs, encoder settings, chunks/second and estimated full-corpus
encoding hours. It makes no generation API calls, does not build a retrieval
index, and reports no recall metrics. The estimate excludes setup and subsequent
retrieval. Increase `--sample-size` to 256 or 1000 to measure sustained throughput;
thermal throttling and other laptop workloads can affect the actual total time.
Model/tokenizer files are downloaded on first use if not cached.

After checking that estimate, run the actual retrieval comparison:

```bash
python -m raglab run --config configs/cpu-english.toml --output outputs/legalbench-small --debug
```

`configs/frozen.toml` retains the original BGE-M3 experiment for reference and is
not the recommended CPU-only configuration. The default DeepSeek pilot now uses
multilingual-E5-small, so `python -m raglab run` no longer selects BGE-M3 by default.
All these encoders remain frozen. Existing results and running processes are not
changed when you select another config. Embeddings are still rebuilt per run;
persistent embedding caching is not implemented yet.

### Input limits and token-aware chunking

Both bidirectional encoders and autoregressive decoders have input/context
limits. These depend on positional representations, model training/configuration,
and computation/memory requirements, rather than being a restriction exclusive to
BERT. Multilingual-E5-small's configuration has 512 position embeddings. A decoder
model can also have a finite context window, often shared by prompt and generated
tokens. The fixed output vector dimension (384 here) is independent of the input
token limit.

With `[chunking].mode = "tokens"`, `size_tokens` includes the document prefix and
special tokens. The chunker uses the selected encoder's fast tokenizer, slices
the original text by character offsets, and verifies each resulting prompted
chunk's actual token length. It preserves whitespace, Unicode text, and evidence
offsets; it does not decode tokens into modified document text. The encoder also
checks document and query input lengths before inference and raises an error for
overlong inputs, instead of silently truncating them.

For a study comparing retrieval methods, use the same config and chunks for every
method. Switching tokenizers or token budgets changes chunk boundaries and is an
additional experimental factor; differences across encoder configs cannot be
attributed solely to encoder weights. Token-based chunking is separate from the
final generation context budget, which remains measured in characters.

## Frozen embedding encoder

The requirements installation above includes Sentence Transformers for the
embedding encoder. This component creates vectors; it does not generate answers
or run an LLM server. Answer generation is configured separately below.

The first real encoder run downloads the selected model unless it is cached. Its weights
are frozen, inference uses evaluation mode, and embeddings are normalized. No
training is performed. Set a verified Hugging Face `revision` for pinned research
runs; the manifest records requested and resolved model revisions where available.
Document embeddings are rebuilt once per run and shared across that run's methods.

To use Qwen3 Embedding, change the model and follow its encoding recipe, including
an appropriate explicit `query_prompt`, for example:

```toml
model = "Qwen/Qwen3-Embedding-0.6B"
query_prompt = "Instruct: Given an enterprise question, retrieve passages that support answering it.\nQuery: "
document_prompt = ""
```

This is a different encoder experiment. Hold the encoder fixed while comparing
retrieval methods. Re-embed documents whenever the encoding configuration changes.
Use token-aware chunking to fit the selected model's input limit, especially for
Chinese. Character-based configs remain supported, but overlong prompted inputs
now produce an explicit error before inference.

## Run with the DeepSeek API

`configs/deepseek.toml` uses the same frozen local encoder with hosted DeepSeek
generation. It starts with one sampled synthetic question and the dense baseline.
It reads `DEEPSEEK_API_KEY` from your shell environment, falling back to the
repository-root `.env` file. Your repo-local key is configured in `.env`, so you
can run directly without exporting it each time:

```bash
source .venv/bin/activate
python -m raglab run --config configs/deepseek.toml --output outputs/deepseek-pilot
```

`.env` is gitignored and should be readable/writable only by your user (`chmod 600
.env` on Linux/macOS). Keys stay out of TOML and run artifacts. On a fresh checkout,
copy `.env.example` to `.env` and fill it in privately. Do not share or commit `.env`.
The loader supports single-line `NAME=value` assignments, optional quotes, blank
lines, and comment lines; it does not execute commands or expand variables.

Shell environment variables override `.env`, including empty values. To use a
different key temporarily without putting it in shell history:

```bash
read -r -s -p 'DeepSeek API key: ' DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
```

Use `unset DEEPSEEK_API_KEY` to return to the repo-local value.

The `run` command defaults to `configs/deepseek.toml` when `--config` is omitted
(run from the repository root). The explicit command above is recommended for
recording experiments. The old `configs/local.toml` filename is retained as a
compatibility copy of the DeepSeek pilot, so previously copied commands also use
DeepSeek; it no longer points to a local LLM server.

This run requires `pip install -r requirements.txt`. Missing credentials fail
before the encoder loads. The request sends the selected question and retrieved
source text to DeepSeek and incurs provider charges. The pilot uses only synthetic
documents. Replace the dataset paths and expand `methods`/`query_limit` for the real
study once the pilot works.

The current template uses `deepseek-flash` with thinking explicitly disabled, per
the [DeepSeek API documentation](https://api-docs.deepseek.com/) and
[thinking-mode controls](https://api-docs.deepseek.com/guides/thinking_mode/).
Keep model and thinking settings fixed across retrieval comparisons. Returned
model IDs, finish reasons, and usage are saved with each answer; `length` indicates
a truncated response. Provider aliases can change underlying models over time.

Each run needs a new output directory. If `outputs/deepseek-pilot` already exists,
choose another name such as `outputs/deepseek-pilot-02`.

Configuration guide:

| Config | Encoder | Answer generation | Purpose |
| --- | --- | --- | --- |
| `configs/demo.toml` | Hash fixture | Disabled | Offline plumbing check |
| `configs/deepseek.toml` | Frozen multilingual-E5-small | DeepSeek API | One-question pilot; default run config |
| `configs/cpu-english.toml` | Frozen BGE-small-en | Disabled by default; DeepSeek settings included | CPU English retrieval study |
| `configs/cpu-multilingual.toml` | Frozen multilingual-E5-small | Disabled by default; DeepSeek settings included | CPU multilingual retrieval study |
| `configs/frozen.toml` | Frozen BGE-M3 | Disabled by default; DeepSeek settings included | Original, compute-heavy reference |

To compare all initial methods after the pilot, set
`methods = ["dense", "bm25", "hybrid"]` in the DeepSeek config and remove or
increase `dataset.query_limit`. Keep the same generation model and settings.

## Public benchmark import

Start with the downloadable [LegalBench-RAG benchmark and corpus](https://github.com/zeroentropy-ai/legalbenchrag).
Review the underlying source dataset terms. Download and extract it yourself; this
repository does not automatically download or redistribute third-party corpora.
Pass the extracted directory containing `corpus/` and `benchmarks/*.json`:

```bash
python -m raglab import-legalbench --root /path/to/extracted/data --output data/legalbench
python -m raglab run --config configs/cpu-english.toml --output outputs/legalbench-small
```

The importer preserves source text and character spans, records file hashes, and
retains every supplied corpus document rather than selecting documents using gold
labels. Canonically equivalent Unicode filenames (for example, composed versus
combining accents) are resolved to actual corpus filenames and recorded in
`import_manifest.json`; document text and evidence offsets are not normalized.
Ambiguous or missing filename references remain errors. Imports are validated in
a temporary directory before publication, so failures do not leave partial output.
Existing output directories are never overwritten.

Its queries have evidence spans but no prose answer references: retrieval
can be scored, and answers can be generated for inspection, but answer EM/F1 will
remain unavailable. Do not substitute the gold evidence as the searchable corpus.
These diagnostics do not reproduce LegalBench-RAG's official scoring protocol.

The CPU configs and `configs/frozen.toml` sample 50 queries with seed 42 while retaining the full corpus.
Remove `query_limit` to evaluate every query. Separate development and held-out
query files before tuning. For enterprise data, keep related documents, near
duplicates, and amendments in the same split.

Other benchmarks currently use the normalized JSONL interface below. Dedicated
FinanceBench, T²-RAGBench, OmniEval, and EnterpriseRAG-Bench importers are not yet
implemented. Raw PDF/OCR ingestion is also outside this initial milestone.

## Normalized data

`corpus.jsonl` contains one document per line:

```json
{"id":"agreement-1","text":"Termination requires 60 days notice.","metadata":{"entity":"Northstar","status":"executed","language":"en"},"allowed_groups":["legal"]}
```

`queries.jsonl` contains questions with optional references and gold evidence:

```json
{"id":"q1","text":"What notice is required?","language":"en","answers":["60 days"],"evidence":[{"doc_id":"agreement-1","start":21,"end":28}],"groups":["legal"],"filters":{"status":"executed"}}
```

- Offsets are Python Unicode character indices: start inclusive, end exclusive.
- `answers` contains acceptable reference answer aliases, not instructions.
- `evidence` contains required supporting spans. Spans may cross chunk boundaries.
- `relevant_doc_ids` optionally supplies document-level labels without span labels.
- `answerable = false` marks missing evidence; it must not have positive labels.
- Missing labels remain unavailable metrics, rather than being converted to zeros.
- Query `filters` are equality constraints over document metadata. They must come
  from actual task inputs, not inferred from gold answer metadata.
- Empty/missing `allowed_groups` means public in this schema. Otherwise a query
  needs at least one matching group. Scope is applied before ranking on every
  retrieval branch. Out-of-scope gold labels are rejected as inconsistent data.

These groups simulate access scopes for experiments. They are not authentication
or a production authorization service. Do not accept caller-supplied groups as
trusted identity claims in a deployed application.

Dataset paths resolve relative to the TOML file. Output paths resolve relative to
the shell's current directory. Existing output directories are never overwritten.

## Retrieval backends

The dependency-free `exact` backend computes cosine similarity by exhaustive search.
It is a correctness reference for small pilots, not a scalable enterprise engine.

To use an existing Milvus server:

```bash
python -m pip install -e '.[milvus]'
```

Set `retrieval.backend = "milvus"`, configure `[milvus].uri`, and optionally set a
`token_env` name. Match the installed PyMilvus version to your server. No Milvus
server is installed or started automatically. The adapter uses a unique collection
per run and a COSINE/FLAT index to remove approximate-search recall as a confound.
It never drops or overwrites an existing collection. Collections are retained for
inspection; their names are in the run manifest and cleanup is manual.

**Only the dense branch uses Milvus in this milestone.** BM25 uses the same local
implementation for both backends; hybrid combines dense and local BM25 candidates
with reciprocal rank fusion. The lexical tokenizer uses Unicode words and individual
CJK characters, not Milvus's native language analyzers. This is a reproducible
preliminary lexical baseline, not a full Chinese lexical-search study. Native
Milvus BM25/analyzers and efficient server-side ACL metadata are future extensions;
the current adapter passes an explicit eligible document-ID set as a prefilter.

For reranking, add `"hybrid_rerank"` to `retrieval.methods` and use a supported
single-score Sentence Transformers CrossEncoder in `[reranker]`, such as
`BAAI/bge-reranker-v2-m3`. Qwen3 Reranker requires its own scoring recipe and is not
supported by this generic CrossEncoder adapter.

## Metrics and artifacts

Each new run directory contains:

- `manifest.json`: configuration, dataset SHA-256 hashes, selected query IDs,
  encoder details, dependency versions, setup time, and completion/failure status.
- `predictions.jsonl`: question, method, ranked chunk text/offsets/scores, exact
  packed context, response and provider usage when enabled, per-query metrics and timings.
- `summary.json`: means and contributing sample counts grouped by method and language.

For every configured `k`, the cutoff is **top k chunks**, not k unique documents:

- `document_recall`: fraction of annotated relevant document IDs recovered.
- `document_hit`: whether any annotated relevant document was recovered.
- `all_documents`: whether every annotated relevant document was recovered.
- `document_reciprocal_rank`: reciprocal first relevant chunk rank.
- `evidence_recall`: fraction of required spans completely covered by retrieved text.
- `all_evidence`: whether every required span is completely covered.
- `evidence_character_coverage`: mean fraction of each span's characters covered,
  with overlapping retrieved text counted only once.

`context/` metrics recompute coverage after packing and truncation. Packing preserves
source offsets and includes source-label overhead in the budget. Budgets are currently
**characters**, not tokenizer tokens. Equal character budgets are not equal token
budgets across English and Chinese; do not claim token-matched comparisons yet.

When generation is enabled, exact match and token F1 are lexical diagnostics over
reference aliases. They include answer wording/citations and do not establish
semantic correctness, numerical accuracy, faithfulness, or citation validity.
The generator receives the question and retrieved context, never reference answers
or gold evidence labels. Unanswerable response behavior requires manual evaluation
in this version. Reference-free automated judges, paired confidence intervals,
oracle/no-retrieval controls, parent expansion, and iterative agents remain future
work. Summary means are macro means over labeled queries; `n` exposes denominators.

Query and document encoding occur in setup, outside per-method retrieval timers.
Retrieval timers include candidate search, fusion and optional reranking. Generation
latency and provider token usage are recorded separately. Cache warmup and run-order
effects are not controlled; current timings are exploratory, not latency benchmarks.

Artifacts can contain document text, payroll information, and model responses.
`data/`, `outputs/`, credentials, and local environments are gitignored; protect
their actual storage according to the corpus's access requirements.

## Initial experiment decisions

- Frozen small encoders for CPU experiments; original BGE-M3 config retained for comparison.
- Naive dense, local BM25, hybrid, and optional hybrid + reranker.
- DeepSeek API answer generation; the frozen embedding encoder runs locally.
- LegalBench-RAG as the first public-data adapter; bilingual synthetic cases for tests.
- Token-budgeted source chunks and explicit evidence offsets before structure-aware variants.
- No fine-tuning, automatic dataset downloads, or deployment. Hosted generation
  makes paid API calls only when explicitly run with the corresponding configuration.
