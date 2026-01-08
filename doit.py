import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import ollama

from prompts import PROMPTS

DEFAULT_SYSTEM_PROMPT = (
    "You are a news summarization system. Output exactly ONE sentence. "
    "Output ONLY the summary sentence. No preamble, no labels, no explanations."
)


def normalize_ollama_host(raw: str | None) -> str:
    raw = (raw or "").strip()
    if not raw:
        return "http://127.0.0.1:11434"
    if raw.startswith("http://") or raw.startswith("https://"):
        host = raw
    else:
        host = f"http://{raw}"
    if host.startswith("http://0.0.0.0") or host.startswith("https://0.0.0.0"):
        host = host.replace("://0.0.0.0", "://127.0.0.1", 1)
    return host


def ask_ai(
    *,
    client: ollama.Client,
    user_prompt: str,
    model: str,
    system_prompt: str,
    temperature: float,
) -> str:
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.2,
        },
    )
    return response["message"]["content"]


def build_user_prompt(template: str, document: str) -> str:
    if "<ARTICLE TEXT>" in template:
        return template.replace("<ARTICLE TEXT>", document)
    return f"{template.strip()}\n\n{document}"


def compute_run_tag(system_prompt: str, prompts_used: dict) -> str:
    payload = json.dumps(
        {"system_prompt": system_prompt, "prompts": prompts_used},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:10]


def load_done_keys(out_path: str, run_tag: str) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if not os.path.exists(out_path):
        return done

    with open(out_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("run_tag") != run_tag:
                continue
            ex_id = str(rec.get("id"))
            model = str(rec.get("model"))

            if "prompt_name" in rec:
                done.add((ex_id, model, str(rec.get("prompt_name"))))
                continue

            outputs = rec.get("outputs") or {}
            if isinstance(outputs, dict) and outputs:
                for prompt_name in outputs.keys():
                    done.add((ex_id, model, str(prompt_name)))

    return done


def fmt_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def count_nonempty_lines(path: str) -> int:
    n = 0
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate XSum summaries with Ollama and append results to JSONL (resumable)."
    )
    parser.add_argument("--dataset", default="xsum_dataset.jsonl")
    parser.add_argument("--out", default="generations.jsonl")
    parser.add_argument("--models", nargs="+", default=["llama3:8b"])
    parser.add_argument("--prompts", nargs="+", default=["P1", "P2", "P3"])
    parser.add_argument("--limit", type=int, default=0, help="0 = no limit")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--ollama-host",
        default="",
        help="Overrides OLLAMA_HOST (default: http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional manual run tag (defaults to hash of prompts + system).",
    )
    args = parser.parse_args()

    ollama_host = normalize_ollama_host(args.ollama_host or os.environ.get("OLLAMA_HOST"))
    client = ollama.Client(host=ollama_host)

    prompts_used = {name: PROMPTS[name] for name in args.prompts}
    run_tag = args.run_tag.strip() or compute_run_tag(args.system, prompts_used)

    print("[info] counting dataset size...", flush=True)
    total_docs = count_nonempty_lines(args.dataset)
    total_items = total_docs * len(args.models) * len(prompts_used)

    done = set()
    if not args.no_resume:
        done = load_done_keys(args.out, run_tag)

    docs_written = 0
    start_t = time.perf_counter()
    ema_item_s: float | None = None
    done_before = len(done)

    print(
        f"[info] run_tag={run_tag} models={len(args.models)} prompts={len(prompts_used)} "
        f"done={done_before}/{total_items} (docs={total_docs}) out={args.out} ollama_host={ollama_host}",
        flush=True,
    )
    with open(args.dataset, "r", encoding="utf-8-sig") as in_f, open(
        args.out, "a", encoding="utf-8"
    ) as out_f:
        for line_idx, line in enumerate(in_f):
            line = line.strip()
            if not line:
                continue

            ex = json.loads(line)
            ex_id = str(ex["id"])
            document = ex["document"]
            reference = (ex.get("summary") or "").strip()

            wrote_any = False
            for model in args.models:
                for prompt_name, template in prompts_used.items():
                    if not args.no_resume and (ex_id, model, prompt_name) in done:
                        continue

                    item_t0 = time.perf_counter()
                    print(
                        f"[gen] id={ex_id} model={model} prompt={prompt_name}",
                        flush=True,
                    )
                    user_prompt = build_user_prompt(template, document)
                    output = ask_ai(
                        client=client,
                        user_prompt=user_prompt,
                        model=model,
                        system_prompt=args.system,
                        temperature=args.temperature,
                    ).strip()

                    record = {
                    "id": ex_id,
                    "model": model,
                    "run_tag": run_tag,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "dataset": os.path.basename(args.dataset),
                    "system_prompt": args.system,
                    "prompt_name": prompt_name,
                    "prompt": template,
                    "reference": reference,
                    "output": output,
                }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()
                    done.add((ex_id, model, prompt_name))
                    wrote_any = True

                    item_s = time.perf_counter() - item_t0
                    ema_item_s = (
                        item_s if ema_item_s is None else (0.2 * item_s + 0.8 * ema_item_s)
                    )
                    remaining = max(0, total_items - len(done))
                    eta_s = (ema_item_s or 0.0) * remaining
                    elapsed_s = time.perf_counter() - start_t
                    print(
                        f"[saved] id={ex_id} model={model} prompt={prompt_name} (line {line_idx + 1}) "
                        f"| last={item_s:.1f}s avg={ema_item_s:.1f}s "
                        f"| done={len(done)}/{total_items} "
                        f"| elapsed={fmt_seconds(elapsed_s)} eta={fmt_seconds(eta_s)}",
                        flush=True,
                    )

            if wrote_any:
                docs_written += 1
                if args.limit and docs_written >= args.limit:
                    break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
