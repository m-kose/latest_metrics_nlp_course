# README

@23.12.25

* i believe prompts and dataset is done. 
* my 2b model does not work for this, it does not give a single sentence. will try it on 7b models.
* we need to save it in a format, where we run rogue analysis later
* id, reference, p1, p2, p3 --> good enough

## Generate (resumable)

Installs: `pip install -r requirements.txt`

Heavy metrics (downloads model weights on first use): `pip install -r requirements-heavy-metrics.txt`

Rough download sizes (very approximate):
* pip deps: ~0.3 GB (CPU torch) or ~2–3+ GB (CUDA torch) + extra if you enable official BLEURT (TensorFlow)
* model weights: ~1.4 GB (`FacebookAI/roberta-large`) + ~1.6 GB (`facebook/bart-large-cnn`) + BLEURT-20 checkpoint (~2+ GB)

Run (appends one JSONL row per `id+model+prompt`, and auto-resumes using `run_tag`):

`python doit.py --models gemma:7b --limit 10`

Output: `generations.jsonl`

## Metrics

Runs ROUGE + BLEU by default:

`python run_metrics.py --in generations.jsonl --out metrics.jsonl`

Also writes a compact CSV next to it: `metrics.csv` (model/prompt + scores).

Optional (heavy) metrics are supported if you install `requirements-heavy-metrics.txt` (models download automatically):

`python run_metrics.py --metrics rouge bleu bertscore bleurt bartscore --bartscore-device cuda`

Notes:
* Default `--bertscore-model` is `FacebookAI/roberta-large`.
* Default `--bleurt-checkpoint` is `BLEURT-20` (official Google Research BLEURT checkpoint name; TensorFlow-based).
  - If you want the older HF/Transformers BLEURT weights instead, pass a Hugging Face model id (e.g. `--bleurt-checkpoint Elron/bleurt-base-128`).
  - `requirements-heavy-metrics.txt` installs BLEURT from a GitHub zip URL (no git required).

Resumable runs (append + skip groups already computed in `--out`):

`python run_metrics.py --in generations.jsonl --out metrics-all.jsonl --metrics rouge bleu bertscore bleurt bartscore --bartscore-device cuda --resume`

HF/Transformers logs are verbose only when downloading by default. Override if needed:

`python run_metrics.py --metrics rouge bleu bertscore bleurt bartscore --hf-verbosity always`

For long runs, you can checkpoint after each metric (more resilient resume; produces multiple JSONL rows per model/prompt):

`python run_metrics.py --in generations.jsonl --out metrics-all.jsonl --metrics rouge bleu bertscore bleurt bartscore --bartscore-device cuda --resume --checkpoint-metrics`

If a run is interrupted and the CSV is out of sync, rebuild it from the JSONL:

`python run_metrics.py --out metrics-all.jsonl --rebuild-csv`

Optional pre-download (warm up HF cache):

`python download_metric_models.py`
