import argparse


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pre-download model weights used by optional metrics (HF cache warmup)."
    )
    parser.add_argument("--bertscore-model", default="FacebookAI/roberta-large")
    parser.add_argument("--bleurt-checkpoint", default="BLEURT-20")
    parser.add_argument("--bartscore-checkpoint", default="facebook/bart-large-cnn")
    args = parser.parse_args()

    try:
        from transformers import AutoModel, AutoTokenizer, BartForConditionalGeneration, BartTokenizer
    except Exception as e:
        print(f"transformers not available ({type(e).__name__}). Install: pip install -r requirements-heavy-metrics.txt")
        return 1

    print(f"[download] bertscore model: {args.bertscore_model}")
    AutoTokenizer.from_pretrained(args.bertscore_model)
    AutoModel.from_pretrained(args.bertscore_model)

    bleurt_checkpoint = (args.bleurt_checkpoint or "").strip()
    if not bleurt_checkpoint:
        print("[download] bleurt: skipped (empty checkpoint)")
    elif "/" in bleurt_checkpoint:
        try:
            from transformers import AutoModelForSequenceClassification
        except Exception as e:
            print(f"[download] bleurt: transformers sequence classification not available ({type(e).__name__})")
            return 1
        print(f"[download] bleurt (transformers): {bleurt_checkpoint}")
        AutoTokenizer.from_pretrained(bleurt_checkpoint)
        AutoModelForSequenceClassification.from_pretrained(bleurt_checkpoint)
    else:
        try:
            from bleurt import score as bleurt_score
        except Exception as e:
            print(
                "[download] bleurt (official): not available. "
                f"Install TensorFlow + BLEURT (google-research/bleurt). ({type(e).__name__})"
            )
            return 1
        print(f"[download] bleurt (official): {bleurt_checkpoint} (may download)")
        _ = bleurt_score.BleurtScorer(bleurt_checkpoint)

    print(f"[download] bartscore checkpoint: {args.bartscore_checkpoint}")
    BartTokenizer.from_pretrained(args.bartscore_checkpoint)
    BartForConditionalGeneration.from_pretrained(args.bartscore_checkpoint)

    print("[download] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
