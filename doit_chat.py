import ollama
import json
import os
from prompts import P1, P2, P3


SYSTEM_PROMPT = "You are a news summarization system. Output exactly ONE sentence. Output ONLY the summary sentence. No preamble, no labels, no explanations."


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


_client = ollama.Client(host=normalize_ollama_host(os.environ.get("OLLAMA_HOST")))


def ask_ai(prompt, model="llama3:8b"):
    response = _client.chat(
        model = model,
        messages = [
            {
                "role":"system",
                "content": SYSTEM_PROMPT
            },
            {
                "role":"user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.2,
            "top_p": 0.9,
            "repeat_penalty": 1.2, 
        }
    )
    return response["message"]["content"]


def build_user_prompt(template: str, document: str) -> str:
    if "<ARTICLE TEXT>" in template:
        return template.replace("<ARTICLE TEXT>", document)
    return f"{template.strip()}\n\n{document}"



with open("xsum_dataset.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        example = json.loads(line)
        document = example["document"] #document is the single text to summarize
        print(ask_ai(build_user_prompt(P1, document)))
        print("---")
        print(ask_ai(build_user_prompt(P2, document)))
        print("---")
        print(ask_ai(build_user_prompt(P3, document)))
        exit()

             

        
