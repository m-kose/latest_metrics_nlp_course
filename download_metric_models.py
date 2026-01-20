import argparse
import os
import pathlib
import shutil
import urllib.request
import zipfile


def _download_url(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] fetching: {url}", flush=True)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def _safe_extract_zip(zip_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if not name:
                continue
            out_path = (dest_dir / name).resolve()
            if out_path == dest_root:
                continue
            if dest_root not in out_path.parents:
                raise RuntimeError(f"refusing to extract outside {dest_dir}: {name}")
        z.extractall(dest_dir)


def _ensure_official_bleurt_checkpoint(checkpoint_name: str, ckpt_root: str = "bleurt_ckpts") -> pathlib.Path:
    ckpt_root_path = pathlib.Path(ckpt_root)
    ckpt_dir = ckpt_root_path / checkpoint_name
    if (ckpt_dir / "saved_model.pb").exists():
        return ckpt_dir

    url_base = os.environ.get("BLEURT_OFFICIAL_BASE_URL", "https://storage.googleapis.com/bleurt-oss-21")
    zip_path = ckpt_root_path / f"{checkpoint_name}.zip"
    if not zip_path.exists():
        _download_url(f"{url_base}/{checkpoint_name}.zip", zip_path)

    print(f"[download] extracting: {zip_path} -> {ckpt_root_path}", flush=True)
    _safe_extract_zip(zip_path, ckpt_root_path)

    if not (ckpt_dir / "saved_model.pb").exists():
        raise FileNotFoundError(
            f"expected BLEURT checkpoint dir with saved_model.pb at: {ckpt_dir} (after extracting {zip_path})"
        )
    return ckpt_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pre-download model weights used by optional metrics (HF cache warmup + BLEURT checkpoints)."
    )
    parser.add_argument("--bertscore-model", default="roberta-large")
    parser.add_argument("--bleurt-checkpoint", default="BLEURT-20")
    parser.add_argument("--bartscore-checkpoint", default="facebook/bart-large-cnn")
    args = parser.parse_args()

    transformers_ok = True
    try:
        from transformers import AutoModel, AutoTokenizer, BartForConditionalGeneration, BartTokenizer
    except Exception as e:
        transformers_ok = False
        print(
            f"transformers not available ({type(e).__name__}). "
            "Install: pip install -r requirements-heavy-metrics.txt",
            flush=True,
        )

    if transformers_ok:
        print(f"[download] bertscore model: {args.bertscore_model}", flush=True)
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
            ckpt_dir = _ensure_official_bleurt_checkpoint(bleurt_checkpoint)
            print(f"[download] bleurt (official): {bleurt_checkpoint} -> {ckpt_dir}", flush=True)
        except Exception as e:
            print(f"[download] bleurt (official): failed ({type(e).__name__})", flush=True)
            return 1

        # Optional sanity check (requires TensorFlow + BLEURT).
        try:
            from bleurt import score as bleurt_score
        except Exception as e:
            print(
                "[download] bleurt (official): checkpoint downloaded, but BLEURT not importable. "
                f"Install TensorFlow + BLEURT (google-research/bleurt). ({type(e).__name__})",
                flush=True,
            )
        else:
            _ = bleurt_score.BleurtScorer(str(ckpt_dir))

    if transformers_ok:
        print(f"[download] bartscore checkpoint: {args.bartscore_checkpoint}", flush=True)
        BartTokenizer.from_pretrained(args.bartscore_checkpoint)
        BartForConditionalGeneration.from_pretrained(args.bartscore_checkpoint)

    print("[download] done")
    return 0 if transformers_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
