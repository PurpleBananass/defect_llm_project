# QLoRA Metric-Conditioned Code Refactoring Pipeline

This pipeline is designed for research experiments where the model learns how historical code edits move static code metrics.

## What it does

1. `00_mine_historical_diffs.py`
- Mines historical Java file modifications from git history.
- Computes before/after metrics for each file revision.
- Stores unified diff + metric deltas in JSONL.

2. `01_build_sft_dataset.py`
- Converts mined records into instruction-response training samples.
- Instruction: metric-direction targets + original file.
- Response: historical unified diff.
- Produces train/val/test splits.

3. `02_train_qlora.py`
- Trains a QLoRA adapter (4-bit base model + LoRA adapters).
- Uses response-only loss masking (prompt labels = `-100`).

4. `03_eval_qlora.py`
- Generates patches on test prompts.
- Checks unified diff validity.
- Applies patches and recomputes metrics.
- Reports metric-direction success rate.

## Recommended base models

- `Qwen/Qwen2.5-Coder-7B-Instruct` (good quality/speed tradeoff)
- `deepseek-ai/deepseek-coder-6.7b-instruct` (solid baseline)

For strict paper comparisons, keep one fixed base model and run ablations on data and prompt settings first.

## Environment setup

From project root:

```bash
cd /home/joonwoo/Desktop/deflip_llm_project
python3 -m venv .venv-qlora
source .venv-qlora/bin/activate
pip install --upgrade pip
pip install -r src/qlora/requirements_qlora.txt
```

If your GPU/CUDA stack needs a specific Torch wheel, install torch first from the PyTorch index, then run the rest.

## Local model install (optional, fully offline runs)

```bash
source .venv-qlora/bin/activate
pip install huggingface_hub
huggingface-cli login

mkdir -p /home/joonwoo/Desktop/deflip_llm_project/models/hf
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct \
  --local-dir /home/joonwoo/Desktop/deflip_llm_project/models/hf/Qwen2.5-Coder-7B-Instruct

huggingface-cli download deepseek-ai/deepseek-coder-6.7b-instruct \
  --local-dir /home/joonwoo/Desktop/deflip_llm_project/models/hf/deepseek-coder-6.7b-instruct
```

Then pass local paths as `--base-model`, for example:

```bash
--base-model /home/joonwoo/Desktop/deflip_llm_project/models/hf/Qwen2.5-Coder-7B-Instruct
```

## End-to-end run (example: `activemq@0`)

### 1) Mine historical diff records

```bash
python3 src/qlora/00_mine_historical_diffs.py \
  --project_release activemq@0 \
  --max-commits 4000 \
  --max-file-chars 120000 \
  --min-changed-lines 2 \
  --out-jsonl data/qlora/raw/activemq@0_historical_diffs.jsonl
```

### 2) Build SFT dataset

```bash
python3 src/qlora/01_build_sft_dataset.py \
  --project-release activemq@0 \
  --input-jsonl data/qlora/raw/activemq@0_historical_diffs.jsonl \
  --out-dir data/qlora/sft \
  --max-constraints 6 \
  --split-strategy time
```

This writes:
- `data/qlora/sft/activemq@0/train.jsonl`
- `data/qlora/sft/activemq@0/val.jsonl`
- `data/qlora/sft/activemq@0/test.jsonl`

### 3) Train QLoRA adapter

```bash
python3 src/qlora/02_train_qlora.py \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --train-jsonl data/qlora/sft/activemq@0/train.jsonl \
  --val-jsonl data/qlora/sft/activemq@0/val.jsonl \
  --output-dir data/qlora/checkpoints/qwen25coder7b_activemq0 \
  --max-length 4096 \
  --epochs 2 \
  --learning-rate 2e-4 \
  --gradient-accumulation-steps 8
```

### 4) Evaluate adapter

```bash
python3 src/qlora/03_eval_qlora.py \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --adapter-dir data/qlora/checkpoints/qwen25coder7b_activemq0 \
  --test-jsonl data/qlora/sft/activemq@0/test.jsonl \
  --output-jsonl data/qlora/eval/activemq@0_qwen25coder7b_preds.jsonl
```

## Research-paper experiment protocol (recommended)

- Use **time-based split** (`--split-strategy time`) to reduce temporal leakage.
- Report at least:
  - diff validity rate
  - patch apply rate
  - metric-direction pass rate
- Run >= 3 seeds for training (`--seed`) and report mean/std.
- Keep mining window and filtering fixed across runs.
- Run ablations:
  - with/without non-editable metric filtering
  - max constraints per sample (e.g., 2/4/6)
  - base model family (Qwen vs DeepSeek)

## Hardware notes

- 7B QLoRA in 4-bit typically needs ~16 GB VRAM.
- If OOM occurs:
  - reduce `--max-length`
  - increase `--gradient-accumulation-steps`
  - reduce LoRA rank `--lora-r`

## Output artifacts

- `data/qlora/raw/*.jsonl`: mined historical file edits and metric deltas
- `data/qlora/sft/<project_release>/*.jsonl`: train/val/test prompt-response dataset
- `data/qlora/checkpoints/<run>/`: adapter + tokenizer + run config
- `data/qlora/eval/*.jsonl` and `*.summary.json`: evaluation predictions and aggregate metrics
