# Continue on another laptop

The study was stopped at the user's request on 29 November 2026. No evaluation or queue process remains running. Completed results and committed embedding checkpoints are preserved. The local `reports/public-study-v1/pause-state.json` records the remaining methods and checkpoint path; reports and results are excluded from Git.

Copy the repository including `data/processed/`, `artifacts/`, `outputs/`, `reports/`, and the hidden `.cache/` model directory. These generated files may be ignored by version control, so copying tracked files alone is insufficient. Keep raw downloads if future reprocessing is needed. The English model cache currently lives outside the repo in `~/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5`; copy that cache too or download the same model on the target. Transfer credentials separately and privately if answer generation is later enabled; these retrieval runs need no API key.

Create a new virtual environment on the target; do not reuse the Linux `.venv`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a PyTorch installation compatible with the target GPU. Check hardware availability locally:

```bash
python -c 'import torch; print("CUDA:", torch.cuda.is_available()); print("MPS:", torch.backends.mps.is_available())'
```

Before starting, prepare separate GPU encoder configurations and suites so the original CPU protocol stays recorded. Set `encoder.device` to `cuda` for NVIDIA or `mps` for an Apple GPU. Current study encoders explicitly select `cpu`; moving the files alone does not enable GPU encoding. Start with the existing batch size of 16, then measure before changing it. Repair the old `/home/ctyuang/...` paths in the copied configs, particularly the Chinese encoder and canonical tokenizer cache folders. With `local_files_only = true`, model weights must exist at those locations. Preserve the model revision, prompts, tokenization, LeCaRD query-window policy, question selections, and retrieval/context settings for comparable results.

Remaining source suite configurations:

| Suite under `configs/suites/` | Remaining methods |
|---|---|
| `lecardv2-methods-v1.toml` | dense, hybrid; BM25 already complete |
| `duretrieval-cmteb-methods-v1.toml` | BM25, dense, hybrid |
| `finrag-text-zh-methods-v1.toml` | BM25, dense, hybrid |
| `finrag-text-en-methods-v1.toml` | BM25, dense, hybrid |

For the LeCaRD continuation suite, omit the completed BM25 method. Preserve its frozen question IDs from `outputs/lecardv2-methods-v1/run-01/query_sets/lecardv2.json` via `dataset.query_ids_file` in a continuation corpus config. Use a new output directory for every continuation, for example `outputs/lecardv2-methods-v1/run-gpu-01`. Do not restart the old coordinators unchanged: they reference the original CPU configurations and existing output paths.

Embedding checkpoints resume automatically only with a compatible cache identity. The current identity includes the encoder configuration (including device), dependency versions, and implementation hashes. A GPU configuration will therefore usually build a new embedding cache, even though the CPU checkpoint is preserved. There is no cross-device checkpoint import command. Do not rename cache directories to bypass validation. A future explicit compatibility/migration step would be needed to reuse CPU vectors on the GPU safely.

Keep hardware and dependency information with new results. Measure GPU latency separately from the existing CPU timings; mixed-hardware runtimes do not establish a method's speed advantage.
