# NLP Metrics Course – Generation + Metrics Pipeline

@23.12.25 (notes)
- i believe prompts and dataset is done.
- my 2b model does not work for this, it does not give a single sentence. will try it on 7b models.
- we need to save it in a format, where we run rouge analysis later
- id, reference, p1, p2, p3 --> good enough

---

## What this repo does

1) **Generate** model outputs into `generations.jsonl` (resumable).
2) **Score** those outputs into `metrics.jsonl` + a compact `metrics.csv`.

Metrics supported:
- Light: **ROUGE**, **BLEU**
- Heavy (optional): **BERTScore**, **BLEURT**, **BARTScore**

Everything can run on CPU; heavy metrics will just be slower.

---

## Install

### Base (generation + light metrics)
```bash
pip install -r requirements.txt
```

### Heavy metrics (optional)
```bash
pip install -r requirements-heavy-metrics.txt
```

---

## Generate (resumable)

Run (appends one JSONL row per `id+model+prompt`, and auto-resumes using `run_tag`):
```bash
python doit.py --models gemma:7b --limit 10
```

Output:
- `generations.jsonl`

---

## Metrics

### Default (ROUGE + BLEU)
```bash
python run_metrics.py --in generations.jsonl --out metrics.jsonl
```

Also writes a compact CSV next to it (default: derived from `--out`):
- `metrics.csv`

### Heavy metrics (BERTScore / BLEURT / BARTScore)

Important defaults / gotchas:
- **BERTScore**: use `--bertscore-model roberta-large` (the org-prefixed HF id like `FacebookAI/roberta-large` can crash `bert-score`).
- **BLEURT (official, TF-based)**: when you pass `--bleurt-checkpoint BLEURT-20`, the checkpoint will auto-download into `bleurt_ckpts/` on first run (big download).
- **BARTScore**: set device explicitly.
  - CPU: `--bartscore-device cpu`
  - GPU: `--bartscore-device cuda`

CPU example:
```bash
python run_metrics.py \
  --in generations.jsonl \
  --out metrics-all.jsonl \
  --metrics rouge bleu bertscore bleurt bartscore \
  --bertscore-model roberta-large \
  --bartscore-device cpu \
  --bleurt-checkpoint BLEURT-20
```

GPU example (if you actually have CUDA torch):
```bash
python run_metrics.py \
  --in generations.jsonl \
  --out metrics-all.jsonl \
  --metrics rouge bleu bertscore bleurt bartscore \
  --bertscore-model roberta-large \
  --bartscore-device cuda \
  --bleurt-checkpoint BLEURT-20
```

---

## Pre-download / warm caches (recommended for heavy metrics)

This will:
- download HF model weights (BERTScore backbone + BARTScore checkpoint)
- download + unzip official BLEURT checkpoints into `bleurt_ckpts/` (when you pass `BLEURT-20`, etc.)

```bash
python download_metric_models.py --bleurt-checkpoint BLEURT-20
```

This is optional (run_metrics can auto-download), but it avoids surprises and lets you download once up front.

After that, you can pass either `--bleurt-checkpoint BLEURT-20` or a direct path like
`--bleurt-checkpoint bleurt_ckpts/BLEURT-20`.

---

## Using HF/Transformers BLEURT instead of official BLEURT-20 (optional)

If you don’t want TensorFlow/official BLEURT checkpoints, you can use a HF BLEURT model id:
```bash
python run_metrics.py \
  --in generations.jsonl \
  --out metrics-all.jsonl \
  --metrics rouge bleu bertscore bleurt bartscore \
  --bertscore-model roberta-large \
  --bartscore-device cpu \
  --bleurt-checkpoint Elron/bleurt-base-512
```

---

## Resuming metric runs

Append and skip groups already computed in `--out`:
```bash
python run_metrics.py \
  --in generations.jsonl \
  --out metrics-all.jsonl \
  --metrics rouge bleu bertscore bleurt bartscore \
  --bartscore-device cpu \
  --bertscore-model roberta-large \
  --bleurt-checkpoint BLEURT-20 \
  --resume
```

For extra resilience (writes a JSONL record after each metric; produces multiple rows per model/prompt):
```bash
python run_metrics.py \
  --in generations.jsonl \
  --out metrics-all.jsonl \
  --metrics rouge bleu bertscore bleurt bartscore \
  --bartscore-device cpu \
  --bertscore-model roberta-large \
  --bleurt-checkpoint BLEURT-20 \
  --resume \
  --checkpoint-metrics
```

---

## Rebuilding CSV from JSONL

If a run is interrupted and the CSV is out of sync, rebuild it:
```bash
python run_metrics.py --out metrics-all.jsonl --rebuild-csv
```

---

## Controlling HF/Transformers logging

HF logs are verbose only when downloading by default. Override if needed:
```bash
python run_metrics.py --metrics rouge bleu bertscore bleurt bartscore --hf-verbosity always
```

---

## Troubleshooting

### `KeyError: 'FacebookAI/roberta-large'` (BERTScore)
Use:
```bash
python run_metrics.py ... --bertscore-model roberta-large
```

### `AssertionError: Could not find BLEURT checkpoint BLEURT-20`
Run (either works):
```bash
python download_metric_models.py --bleurt-checkpoint BLEURT-20
```

Or just re-run `run_metrics.py` with `--metrics ... bleurt ...` and it will auto-download (if you have network access).

Then pass (either is fine):
- `--bleurt-checkpoint BLEURT-20`
- `--bleurt-checkpoint bleurt_ckpts/BLEURT-20`

### oneDNN / AVX / TF CPU feature logs
These are normal TensorFlow CPU info logs and can be ignored.
