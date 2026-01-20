import argparse
import csv
import json
import os
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone

_BLEURT_CACHE: dict[tuple[str, str], tuple[object, object]] = {}
_BLEURT_OFFICIAL_CACHE: dict[str, object] = {}
_BARTSCORE_CACHE: dict[tuple[str, str], tuple[object, object, object, object]] = {}
_BERTSCORE_WARNED: set[str] = set()


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _hf_cached_file_exists(model_id: str, filename: str) -> bool:
    try:
        from transformers.utils.hub import cached_file
    except Exception:
        return False

    try:
        cached_file(model_id, filename, local_files_only=True)
        return True
    except Exception:
        return False


def _hf_model_cached(model_id: str, required_any_groups: list[list[str]]) -> bool:
    # Each inner group means: at least one of these files must be present.
    # The whole model is considered cached only if all groups are satisfied.
    for group in required_any_groups:
        if not any(_hf_cached_file_exists(model_id, f) for f in group):
            return False
    return True


def set_hf_verbosity(mode: str, *, model_id: str, cached: bool) -> None:
    try:
        from transformers.utils import logging as hf_logging
    except Exception:
        return

    mode = (mode or "auto").strip().lower()
    if mode == "always":
        hf_logging.set_verbosity_info()
    elif mode == "never":
        hf_logging.set_verbosity_error()
    else:
        # auto: verbose only when we're likely downloading
        hf_logging.set_verbosity_info() if not cached else hf_logging.set_verbosity_warning()


def load_groups(path: str, run_tag: str | None) -> dict[tuple[str, str, str], dict]:
    groups: dict[tuple[str, str, str], dict] = defaultdict(
        lambda: {"preds": [], "refs": [], "prompt": None, "system_prompt": None}
    )

    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if run_tag and rec.get("run_tag") != run_tag:
                continue

            model = str(rec["model"])
            rec_run_tag = str(rec.get("run_tag") or "")
            reference = (rec.get("reference") or "").strip()

            # New schema: one row per prompt.
            if "prompt_name" in rec and "output" in rec:
                prompt_name = str(rec.get("prompt_name"))
                pred = (rec.get("output") or "").strip()
                key = (model, rec_run_tag, prompt_name)
                groups[key]["preds"].append(pred)
                groups[key]["refs"].append(reference)
                groups[key]["prompt"] = rec.get("prompt")
                groups[key]["system_prompt"] = rec.get("system_prompt")
                continue

            # Old schema: one row contains outputs for multiple prompts.
            prompts = rec.get("prompts") or {}
            outputs = rec.get("outputs") or {}
            if isinstance(outputs, dict):
                for prompt_name, pred in outputs.items():
                    key = (model, rec_run_tag, str(prompt_name))
                    groups[key]["preds"].append((pred or "").strip())
                    groups[key]["refs"].append(reference)
                    groups[key]["prompt"] = prompts.get(prompt_name)
                    groups[key]["system_prompt"] = rec.get("system_prompt")

    return groups


def load_done_keys(
    path: str, required_metrics: set[str]
) -> dict[tuple[str, str, str], set[str]]:
    """
    Returns a map: group_key -> completed_metric_names.

    A metric counts as completed only if it exists in the output record and is available=True.
    This makes resume safe across environments where a metric may have been unavailable earlier.
    """
    done: dict[tuple[str, str, str], set[str]] = {}
    if not os.path.exists(path):
        return done

    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            try:
                model = str(rec.get("model") or "")
                run_tag = str(rec.get("run_tag") or "")
                prompt_name = str(rec.get("prompt_name") or "")
            except Exception:
                continue
            if not model or not prompt_name:
                continue

            metrics_obj = rec.get("metrics") or {}
            if not isinstance(metrics_obj, dict):
                continue

            completed: set[str] = set()
            for m in required_metrics:
                val = metrics_obj.get(m)
                if isinstance(val, dict):
                    if val.get("available") is True:
                        completed.add(m)
                elif val is not None:
                    completed.add(m)

            key = (model, run_tag, prompt_name)
            prev = done.get(key) or set()
            done[key] = prev.union(completed)

    return done


def load_metrics_by_key(path: str) -> dict[tuple[str, str, str], dict]:
    """
    Returns a map: group_key -> merged metrics dict.

    This merges metrics across multiple JSONL records for the same group, where later records
    override earlier ones for the same metric name.
    """
    out: dict[tuple[str, str, str], dict] = {}
    if not os.path.exists(path):
        return out

    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            model = str(rec.get("model") or "")
            rec_run_tag = str(rec.get("run_tag") or "")
            prompt_name = str(rec.get("prompt_name") or "")
            if not model or not prompt_name:
                continue

            metrics_obj = rec.get("metrics") or {}
            if not isinstance(metrics_obj, dict):
                continue

            key = (model, rec_run_tag, prompt_name)
            prev = out.get(key)
            if prev is None:
                out[key] = dict(metrics_obj)
            else:
                for k, v in metrics_obj.items():
                    prev[k] = v

    return out


def load_csv_keys(path: str) -> set[tuple[str, str, str]]:
    if not os.path.exists(path):
        return set()
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            out: set[tuple[str, str, str]] = set()
            for row in reader:
                model = (row.get("model") or "").strip()
                run_tag = (row.get("run_tag") or "").strip()
                prompt_name = (row.get("prompt_name") or "").strip()
                if model and prompt_name:
                    out.add((model, run_tag, prompt_name))
            return out
    except Exception:
        return set()


def rebuild_csv_from_jsonl(jsonl_path: str, csv_path: str) -> int:
    csv_columns = [
        "model",
        "run_tag",
        "prompt_name",
        "n",
        "rouge1_f",
        "rouge2_f",
        "rougeL_f",
        "rouge1_r",
        "rouge2_r",
        "rougeL_r",
        "bleu",
        "bertscore_f",
        "bleurt",
        "bartscore",
    ]

    rows_by_key: dict[tuple[str, str, str], dict] = {}
    with open(jsonl_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            model = str(rec.get("model") or "")
            rec_run_tag = str(rec.get("run_tag") or "")
            prompt_name = str(rec.get("prompt_name") or "")
            if not model or not prompt_name:
                continue

            metrics_obj = rec.get("metrics") or {}
            n = rec.get("n") or ""

            key = (model, rec_run_tag, prompt_name)
            row = rows_by_key.get(key)
            if row is None:
                row = {
                    "model": model,
                    "run_tag": rec_run_tag,
                    "prompt_name": prompt_name,
                    "n": n,
                    "rouge1_f": "",
                    "rouge2_f": "",
                    "rougeL_f": "",
                    "rouge1_r": "",
                    "rouge2_r": "",
                    "rougeL_r": "",
                    "bleu": "",
                    "bertscore_f": "",
                    "bleurt": "",
                    "bartscore": "",
                }
                rows_by_key[key] = row
            else:
                row["n"] = n

            rouge = (metrics_obj.get("rouge") or {}) if isinstance(metrics_obj, dict) else {}
            if isinstance(rouge, dict) and rouge.get("available"):
                row["rouge1_f"] = rouge.get("rouge1", {}).get("f", "")
                row["rouge2_f"] = rouge.get("rouge2", {}).get("f", "")
                row["rougeL_f"] = rouge.get("rougeL", {}).get("f", "")
                row["rouge1_r"] = rouge.get("rouge1", {}).get("r", "")
                row["rouge2_r"] = rouge.get("rouge2", {}).get("r", "")
                row["rougeL_r"] = rouge.get("rougeL", {}).get("r", "")

            bleu = (metrics_obj.get("bleu") or {}) if isinstance(metrics_obj, dict) else {}
            if isinstance(bleu, dict) and bleu.get("available"):
                row["bleu"] = bleu.get("bleu", "")

            bertscore = (metrics_obj.get("bertscore") or {}) if isinstance(metrics_obj, dict) else {}
            if isinstance(bertscore, dict) and bertscore.get("available"):
                row["bertscore_f"] = bertscore.get("f", "")

            bleurt = (metrics_obj.get("bleurt") or {}) if isinstance(metrics_obj, dict) else {}
            if isinstance(bleurt, dict) and bleurt.get("available"):
                row["bleurt"] = bleurt.get("score", "")

            bartscore = (metrics_obj.get("bartscore") or {}) if isinstance(metrics_obj, dict) else {}
            if isinstance(bartscore, dict) and bartscore.get("available"):
                row["bartscore"] = bartscore.get("score", "")

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        for k in sorted(rows_by_key.keys()):
            row = rows_by_key[k]
            writer.writerow(row)

    return len(rows_by_key)


def compute_total_done_work_units(
    groups: dict[tuple[str, str, str], dict],
    done_by_key: dict[tuple[str, str, str], set[str]],
    required_metrics: set[str],
) -> int:
    total = 0
    for k, done_metrics in done_by_key.items():
        if k not in groups:
            continue
        preds = groups[k].get("preds") or []
        total += len(preds) * len(done_metrics.intersection(required_metrics))
    return total


def fmt_eta(eta_s: float | None) -> str:
    if eta_s is None:
        return "--:--"
    return fmt_seconds(eta_s)


def fmt_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def compute_rouge(preds: list[str], refs: list[str]) -> dict:
    try:
        from rouge_score import rouge_scorer
    except Exception as e:
        return {"available": False, "reason": f"rouge-score not available: {type(e).__name__}"}

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    agg: dict[str, list[float]] = defaultdict(list)
    for pred, ref in zip(preds, refs):
        scores = scorer.score(ref, pred)
        for k, v in scores.items():
            agg[f"{k}_p"].append(v.precision)
            agg[f"{k}_r"].append(v.recall)
            agg[f"{k}_f"].append(v.fmeasure)

    return {
        "available": True,
        "rouge1": {"p": _mean(agg["rouge1_p"]), "r": _mean(agg["rouge1_r"]), "f": _mean(agg["rouge1_f"])},
        "rouge2": {"p": _mean(agg["rouge2_p"]), "r": _mean(agg["rouge2_r"]), "f": _mean(agg["rouge2_f"])},
        "rougeL": {"p": _mean(agg["rougeL_p"]), "r": _mean(agg["rougeL_r"]), "f": _mean(agg["rougeL_f"])},
    }


def compute_bleu(preds: list[str], refs: list[str]) -> dict:
    try:
        from sacrebleu.metrics import BLEU
    except Exception as e:
        return {"available": False, "reason": f"sacrebleu not available: {type(e).__name__}"}

    bleu = BLEU()
    score = bleu.corpus_score(preds, [refs]).score / 100.0
    return {"available": True, "bleu": score}


def compute_bertscore(preds: list[str], refs: list[str], model_type: str) -> dict:
    try:
        from bert_score import score as bert_score
    except Exception as e:
        return {"available": False, "reason": f"bert-score not available: {type(e).__name__}"}

    P, R, F1 = bert_score(preds, refs, lang="en", model_type=model_type, verbose=False)
    return {
        "available": True,
        "p": float(P.mean().item()),
        "r": float(R.mean().item()),
        "f": float(F1.mean().item()),
        "model_type": model_type,
    }


def compute_bleurt(
    preds: list[str], refs: list[str], model_id: str, device: str, hf_verbosity: str
) -> dict:
    raw_id = (model_id or "").strip()
    if not raw_id:
        return {"available": False, "reason": "bleurt checkpoint not set"}

    # Resolve official BLEURT names like "BLEURT-20" to a local checkpoint directory
    # (downloaded via download_metric_models.py).
    resolved_id = raw_id
    if "/" not in raw_id and not os.path.exists(raw_id):
        candidate = os.path.join("bleurt_ckpts", raw_id)
        if os.path.exists(candidate):
            resolved_id = candidate

    def looks_like_official_bleurt_dir(path: str) -> bool:
        return os.path.isdir(path) and os.path.exists(os.path.join(path, "saved_model.pb"))

    is_official_name = "/" not in raw_id and not os.path.exists(raw_id)
    is_official_path = looks_like_official_bleurt_dir(resolved_id)

    if is_official_name and not is_official_path:
        # Auto-download official checkpoints into bleurt_ckpts/ on demand so a single
        # run of run_metrics.py can initialize everything.
        try:
            from download_metric_models import _ensure_official_bleurt_checkpoint
        except Exception as e:
            return {
                "available": False,
                "reason": f"cannot auto-download BLEURT checkpoint ({type(e).__name__}); run download_metric_models.py",
            }

        try:
            print(
                f"[download] bleurt (official) checkpoint '{raw_id}' missing; downloading to bleurt_ckpts/ ...",
                flush=True,
            )
            ckpt_dir = _ensure_official_bleurt_checkpoint(raw_id)
            resolved_id = str(ckpt_dir)
            is_official_path = looks_like_official_bleurt_dir(resolved_id)
        except Exception as e:
            return {
                "available": False,
                "reason": f"failed to download official BLEURT checkpoint '{raw_id}': {type(e).__name__}",
            }

    # Official BLEURT checkpoints are TensorFlow SavedModels on disk, not Transformers ids.
    if is_official_path or is_official_name:
        try:
            from bleurt import score as bleurt_score
        except Exception as e:
            return {
                "available": False,
                "reason": (
                    "official BLEURT not available; install TensorFlow + BLEURT "
                    f"(google-research/bleurt): {type(e).__name__}"
                ),
            }

        # If the user passed an official name (e.g. "BLEURT-20") but the checkpoint
        # directory is missing, fail with a clear hint instead of an AssertionError.
        if not is_official_path:
            hint = raw_id if raw_id else resolved_id
            return {
                "available": False,
                "reason": (
                    f"official BLEURT checkpoint not found locally: {hint}. "
                    "Run: python download_metric_models.py --bleurt-checkpoint BLEURT-20 "
                    "or pass a checkpoint directory path."
                ),
            }

        cache_key = resolved_id
        scorer = _BLEURT_OFFICIAL_CACHE.get(cache_key)
        if scorer is None:
            try:
                scorer = bleurt_score.BleurtScorer(resolved_id)
            except Exception as e:
                return {
                    "available": False,
                    "reason": f"failed to load official BLEURT checkpoint: {type(e).__name__}",
                }
            _BLEURT_OFFICIAL_CACHE[cache_key] = scorer

        if hasattr(scorer, "score"):
            scores = scorer.score(references=refs, candidates=preds)
        elif callable(scorer):
            scores = scorer(references=refs, candidates=preds)
        else:
            return {
                "available": False,
                "reason": "BLEURT scorer has no .score() and is not callable (unexpected BLEURT version)",
            }
        return {
            "available": True,
            "checkpoint": raw_id,
            "path": resolved_id,
            "impl": "google-research/bleurt",
            "score": float(_mean([float(x) for x in scores])),
        }

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception as e:
        return {
            "available": False,
            "reason": f"bleurt deps not available (torch/transformers): {type(e).__name__}",
        }

    key = (resolved_id, device)
    if key in _BLEURT_CACHE:
        tok, model = _BLEURT_CACHE[key]
    else:
        cached = _hf_model_cached(
            resolved_id,
            required_any_groups=[
                ["config.json"],
                ["tokenizer.json", "vocab.txt"],
                ["model.safetensors", "pytorch_model.bin"],
            ],
        )
        set_hf_verbosity(hf_verbosity, model_id=resolved_id, cached=cached)
        if not cached:
            print(f"[download] bleurt model '{resolved_id}' on {device} (may download)", flush=True)
        tok = AutoTokenizer.from_pretrained(resolved_id)
        model = AutoModelForSequenceClassification.from_pretrained(resolved_id)
        model.eval()
        model.to(device)
        _BLEURT_CACHE[key] = (tok, model)

    scores: list[float] = []
    batch_size = 8
    with torch.no_grad():
        for i in range(0, len(preds), batch_size):
            ref_batch = refs[i : i + batch_size]
            pred_batch = preds[i : i + batch_size]
            inputs = tok(
                ref_batch,
                pred_batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            out = model(**inputs)
            logits = out.logits
            if logits.ndim == 2 and logits.shape[1] == 1:
                batch_scores = logits.squeeze(1).detach().cpu().tolist()
            else:
                batch_scores = logits.detach().cpu().mean(dim=1).tolist()
            scores.extend(float(x) for x in batch_scores)

    return {"available": True, "model_id": resolved_id, "device": device, "score": float(_mean(scores))}


def compute_bartscore(
    preds: list[str],
    refs: list[str],
    checkpoint: str,
    device: str,
    hf_verbosity: str,
) -> dict:
    # We implement the BARTScore formula used by neulab/BARTScore:
    # score = - (NLL(tgt | src) / tgt_len)
    try:
        import torch
        import torch.nn as nn
        from transformers import BartForConditionalGeneration, BartTokenizer
    except Exception as e:
        return {
            "available": False,
            "reason": f"bartscore deps not available (torch/transformers): {type(e).__name__}",
        }

    key = (checkpoint, device)
    if key in _BARTSCORE_CACHE:
        tokenizer, model, loss_fct, lsm = _BARTSCORE_CACHE[key]
    else:
        cached = _hf_model_cached(
            checkpoint,
            required_any_groups=[
                ["config.json"],
                ["tokenizer.json", "vocab.json"],
                ["model.safetensors", "pytorch_model.bin"],
            ],
        )
        set_hf_verbosity(hf_verbosity, model_id=checkpoint, cached=cached)
        if not cached:
            print(
                f"[download] bartscore checkpoint '{checkpoint}' on {device} (may download)",
                flush=True,
            )
        tokenizer = BartTokenizer.from_pretrained(checkpoint)
        model = BartForConditionalGeneration.from_pretrained(checkpoint)
        model.eval()
        model.to(device)

        loss_fct = nn.NLLLoss(reduction="none", ignore_index=model.config.pad_token_id)
        lsm = nn.LogSoftmax(dim=1)
        _BARTSCORE_CACHE[key] = (tokenizer, model, loss_fct, lsm)

    batch_size = 4
    scores: list[float] = []
    total_batches = (len(preds) + batch_size - 1) // batch_size
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch_idx, i in enumerate(range(0, len(preds), batch_size), start=1):
            src_list = preds[i : i + batch_size]
            tgt_list = refs[i : i + batch_size]

            encoded_src = tokenizer(
                src_list,
                max_length=1024,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            encoded_tgt = tokenizer(
                tgt_list,
                max_length=1024,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )

            src_tokens = encoded_src["input_ids"].to(device)
            src_mask = encoded_src["attention_mask"].to(device)
            tgt_tokens = encoded_tgt["input_ids"].to(device)
            tgt_mask = encoded_tgt["attention_mask"].to(device)
            tgt_len = tgt_mask.sum(dim=1)

            out = model(input_ids=src_tokens, attention_mask=src_mask, labels=tgt_tokens)
            logits = out.logits.view(-1, model.config.vocab_size)
            loss = loss_fct(lsm(logits), tgt_tokens.view(-1))
            loss = loss.view(tgt_tokens.shape[0], -1)
            loss = loss.sum(dim=1) / tgt_len

            scores.extend(float((-x).item()) for x in loss)

            if batch_idx == 1 or batch_idx == total_batches or batch_idx % 25 == 0:
                elapsed = time.perf_counter() - t0
                avg = elapsed / max(1, batch_idx)
                eta = avg * (total_batches - batch_idx)
                print(
                    f"[bartscore] {batch_idx}/{total_batches} batches | elapsed={fmt_seconds(elapsed)} "
                    f"eta={fmt_seconds(eta)}",
                    flush=True,
                )

    return {"available": True, "checkpoint": checkpoint, "device": device, "score": float(_mean(scores))}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute metrics for generations.jsonl (grouped by model + prompt)."
    )
    parser.add_argument("--in", dest="in_path", default="generations.jsonl")
    parser.add_argument("--out", default="metrics.jsonl")
    parser.add_argument(
        "--csv-out",
        default="",
        help="Optional CSV output path (default: derived from --out).",
    )
    parser.add_argument("--run-tag", default="", help="Only score a specific run_tag")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["rouge", "bleu"],
        help="Any of: rouge bleu bertscore bleurt bartscore",
    )
    parser.add_argument(
        "--hf-verbosity",
        default=os.environ.get("HF_VERBOSITY", "auto"),
        choices=["auto", "always", "never"],
        help="Transformers/HF logging verbosity: auto=verbose only when downloading, always=always verbose, never=minimal.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append and skip groups already computed in --out (best used with a stable --metrics set).",
    )
    parser.add_argument(
        "--rebuild-csv",
        action="store_true",
        help="Rebuild the CSV from an existing JSONL output and exit.",
    )
    parser.add_argument(
        "--checkpoint-metrics",
        action="store_true",
        help="Write a JSONL record after each metric (more resilient resume; produces multiple rows per group).",
    )
    parser.add_argument(
        "--bertscore-model",
        default=os.environ.get("BERTSCORE_MODEL", "roberta-large"),
        help="Only used if bertscore is enabled.",
    )
    parser.add_argument(
        "--bleurt-checkpoint",
        default=os.environ.get("BLEURT_CHECKPOINT", "BLEURT-20"),
        help="Only used if bleurt is enabled.",
    )
    parser.add_argument(
        "--bartscore-checkpoint",
        default=os.environ.get("BARTSCORE_CHECKPOINT", "facebook/bart-large-cnn"),
        help="Only used if bartscore is enabled.",
    )
    parser.add_argument(
        "--bartscore-device",
        default=os.environ.get("BARTSCORE_DEVICE", "cpu"),
        help="Only used if bartscore is enabled.",
    )
    args = parser.parse_args()

    csv_out = args.csv_out.strip()
    if not csv_out:
        base, _ = os.path.splitext(args.out)
        csv_out = f"{base}.csv"

    if args.rebuild_csv:
        if not os.path.exists(args.out):
            print(f"[error] cannot rebuild CSV, missing output: {args.out}", flush=True)
            return 2
        nrows = rebuild_csv_from_jsonl(args.out, csv_out)
        print(f"[info] rebuilt CSV rows={nrows} -> {csv_out}", flush=True)
        return 0

    run_tag = args.run_tag.strip() or None
    raw_metrics = [m.strip().lower() for m in args.metrics]
    raw_metrics = ["bleurt" if m == "bleur" else m for m in raw_metrics]
    metrics_order: list[str] = []
    metrics_set: set[str] = set()
    for m in raw_metrics:
        if not m:
            continue
        if m in metrics_set:
            continue
        metrics_set.add(m)
        metrics_order.append(m)
    metrics = metrics_set

    print("[info] loading generations...", flush=True)
    groups = load_groups(args.in_path, run_tag)
    total_groups = len(groups)
    total_pairs = sum(len(v.get("preds") or []) for v in groups.values())
    now = datetime.now(timezone.utc).isoformat()

    done_by_key: dict[tuple[str, str, str], set[str]] = {}
    fully_done_keys: set[tuple[str, str, str]] = set()
    prev_metrics_by_key: dict[tuple[str, str, str], dict] = {}
    if args.resume and os.path.exists(args.out):
        done_by_key = load_done_keys(args.out, required_metrics=metrics)
        prev_metrics_by_key = load_metrics_by_key(args.out)
        for k, completed in done_by_key.items():
            if metrics.issubset(completed):
                fully_done_keys.add(k)

    remaining_groups = sum(1 for k in groups.keys() if k not in fully_done_keys)
    remaining_pairs = sum(
        len(groups[k].get("preds") or []) for k in groups.keys() if k not in fully_done_keys
    )

    print(
        f"[info] groups={total_groups} remaining_groups={remaining_groups} "
        f"pairs={total_pairs} remaining_pairs={remaining_pairs} "
        f"metrics={metrics_order} run_tag={run_tag or '*'} out={args.out} resume={args.resume}",
        flush=True,
    )

    csv_columns = [
        "model",
        "run_tag",
        "prompt_name",
        "n",
        "rouge1_f",
        "rouge2_f",
        "rougeL_f",
        "rouge1_r",
        "rouge2_r",
        "rougeL_r",
        "bleu",
        "bertscore_f",
        "bleurt",
        "bartscore",
    ]

    start_t = time.perf_counter()
    ema_group_s: float | None = None
    ema_pair_s: float | None = None
    total_work_units = total_pairs * max(1, len(metrics_order))
    done_work_units = compute_total_done_work_units(groups, done_by_key, metrics)

    todo_items = [kv for kv in sorted(groups.items()) if kv[0] not in fully_done_keys]
    total_todo_groups = len(todo_items)

    out_mode = "a" if args.resume else "w"
    with open(args.out, out_mode, encoding="utf-8") as out_f:
        for idx, ((model, rec_run_tag, prompt_name), data) in enumerate(todo_items, start=1):
            group_t0 = time.perf_counter()
            preds = data["preds"]
            refs = data["refs"]

            key = (model, rec_run_tag, prompt_name)
            already_done_metrics = done_by_key.get(key) or set()

            remaining_groups_now = total_todo_groups - idx
            elapsed_s = time.perf_counter() - start_t
            eta_groups_s = (ema_group_s or 0.0) * remaining_groups_now
            eta_overall_s = (
                (ema_pair_s or 0.0) * max(0, total_work_units - done_work_units)
                if ema_pair_s is not None
                else None
            )
            print(
                f"[metrics] group {idx}/{total_todo_groups} model={model} prompt={prompt_name} n={len(preds)} "
                f"| elapsed={fmt_seconds(elapsed_s)} eta_groups={fmt_seconds(eta_groups_s)} "
                f"eta_overall={fmt_eta(eta_overall_s)}",
                flush=True,
            )

            result = {
                "created_at": now,
                "input_file": os.path.basename(args.in_path),
                "model": model,
                "run_tag": rec_run_tag,
                "prompt_name": prompt_name,
                "prompt": data.get("prompt"),
                "system_prompt": data.get("system_prompt"),
                "n": len(preds),
                "metrics": {},
            }
            if args.resume:
                prev_metrics = prev_metrics_by_key.get(key)
                if isinstance(prev_metrics, dict) and prev_metrics:
                    result["metrics"] = dict(prev_metrics)

            for metric_idx, metric_name in enumerate(metrics_order, start=1):
                if args.resume and metric_name in already_done_metrics:
                    print(
                        f"[metrics]   metric {metric_idx}/{len(metrics_order)} name={metric_name} (skip)",
                        flush=True,
                    )
                    continue

                metric_t0 = time.perf_counter()
                print(
                    f"[metrics]   metric {metric_idx}/{len(metrics_order)} name={metric_name}",
                    flush=True,
                )

                if metric_name == "rouge":
                    result["metrics"]["rouge"] = compute_rouge(preds, refs)
                elif metric_name == "bleu":
                    result["metrics"]["bleu"] = compute_bleu(preds, refs)
                elif metric_name == "bertscore":
                    cached = _hf_model_cached(
                        args.bertscore_model,
                        required_any_groups=[
                            ["config.json"],
                            ["tokenizer.json", "vocab.json", "merges.txt"],
                            ["model.safetensors", "pytorch_model.bin"],
                        ],
                    )
                    set_hf_verbosity(args.hf_verbosity, model_id=args.bertscore_model, cached=cached)
                    if not cached and args.bertscore_model not in _BERTSCORE_WARNED:
                        _BERTSCORE_WARNED.add(args.bertscore_model)
                        print(
                            f"[download] bertscore backbone '{args.bertscore_model}' (may download on first run)",
                            flush=True,
                        )
                    result["metrics"]["bertscore"] = compute_bertscore(
                        preds, refs, args.bertscore_model
                    )
                elif metric_name == "bleurt":
                    result["metrics"]["bleurt"] = compute_bleurt(
                        preds,
                        refs,
                        args.bleurt_checkpoint,
                        args.bartscore_device,
                        args.hf_verbosity,
                    )
                elif metric_name == "bartscore":
                    result["metrics"]["bartscore"] = compute_bartscore(
                        preds,
                        refs,
                        checkpoint=args.bartscore_checkpoint,
                        device=args.bartscore_device,
                        hf_verbosity=args.hf_verbosity,
                    )
                else:
                    result["metrics"][metric_name] = {
                        "available": False,
                        "reason": "unknown metric",
                    }

                metric_s = time.perf_counter() - metric_t0
                done_work_units += len(preds)
                metric_obj = result["metrics"].get(metric_name) or {}
                if isinstance(metric_obj, dict) and metric_obj.get("available") is True and len(preds) > 0:
                    pair_s = metric_s / len(preds)
                    ema_pair_s = pair_s if ema_pair_s is None else (0.2 * pair_s + 0.8 * ema_pair_s)

                elapsed_s = time.perf_counter() - start_t
                eta_overall_s = (
                    (ema_pair_s or 0.0) * max(0, total_work_units - done_work_units)
                    if ema_pair_s is not None
                    else None
                )
                print(
                    f"[metrics]   done metric={metric_name} last={metric_s:.2f}s "
                    f"| progress={done_work_units}/{total_work_units} "
                    f"| elapsed={fmt_seconds(elapsed_s)} eta_overall={fmt_eta(eta_overall_s)}",
                    flush=True,
                )

                if args.checkpoint_metrics:
                    out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out_f.flush()

            row = {
                "model": model,
                "run_tag": rec_run_tag,
                "prompt_name": prompt_name,
                "n": len(preds),
                "rouge1_f": "",
                "rouge2_f": "",
                "rougeL_f": "",
                "rouge1_r": "",
                "rouge2_r": "",
                "rougeL_r": "",
                "bleu": "",
                "bertscore_f": "",
                "bleurt": "",
                "bartscore": "",
            }

            rouge = result["metrics"].get("rouge") or {}
            if rouge.get("available"):
                row["rouge1_f"] = rouge.get("rouge1", {}).get("f", "")
                row["rouge2_f"] = rouge.get("rouge2", {}).get("f", "")
                row["rougeL_f"] = rouge.get("rougeL", {}).get("f", "")
                row["rouge1_r"] = rouge.get("rouge1", {}).get("r", "")
                row["rouge2_r"] = rouge.get("rouge2", {}).get("r", "")
                row["rougeL_r"] = rouge.get("rougeL", {}).get("r", "")

            bleu = result["metrics"].get("bleu") or {}
            if bleu.get("available"):
                row["bleu"] = bleu.get("bleu", "")

            bertscore = result["metrics"].get("bertscore") or {}
            if bertscore.get("available"):
                row["bertscore_f"] = bertscore.get("f", "")

            bleurt = result["metrics"].get("bleurt") or {}
            if bleurt.get("available"):
                row["bleurt"] = bleurt.get("score", "")

            bartscore = result["metrics"].get("bartscore") or {}
            if bartscore.get("available"):
                row["bartscore"] = bartscore.get("score", "")

            if not args.checkpoint_metrics:
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_f.flush()

            group_s = time.perf_counter() - group_t0
            ema_group_s = group_s if ema_group_s is None else (0.2 * group_s + 0.8 * ema_group_s)
            elapsed_s = time.perf_counter() - start_t
            remaining_groups_now = total_todo_groups - idx
            eta_groups_s = (ema_group_s or 0.0) * max(0, remaining_groups_now)
            eta_overall_s = (
                (ema_pair_s or 0.0) * max(0, total_work_units - done_work_units)
                if ema_pair_s is not None
                else None
            )
            print(
                f"[metrics] done group last={group_s:.2f}s avg_group={ema_group_s:.2f}s "
                f"| elapsed={fmt_seconds(elapsed_s)} eta_groups={fmt_seconds(eta_groups_s)} "
                f"eta_overall={fmt_eta(eta_overall_s)}",
                flush=True,
            )

    nrows = rebuild_csv_from_jsonl(args.out, csv_out) if os.path.exists(args.out) else 0
    print(f"Wrote metrics to {args.out} ({len(groups)} groups)")
    print(f"Wrote CSV to {csv_out} (rows={nrows})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
