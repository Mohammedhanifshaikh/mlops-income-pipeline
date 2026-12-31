import json
import os
import time
from pathlib import Path


def _backend():
    return os.getenv("LLM_BACKEND", "mock")


def _call_log():
    return Path(os.getenv("LLM_CALL_LOG", "logs/llm_calls.jsonl"))


def _mock(prompt, facts):
    # Deterministic stand-in for a real LLM: fast, free, repeatable
    text = (
        f"The model estimates a {facts['chance_above_50k_pct']}% chance of income above $50K, "
        f"so it predicts income {facts['model_prediction']}. "
        f"Key inputs: age {facts['age']}, {facts['hours_per_week']} hours per week, "
        f"{facts['education']} education."
    )
    return text, len(prompt.split()), len(text.split())


def _ollama(prompt):
    import httpx  # imported here so the API image does not need httpx

    url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    r = httpx.post(
        f"{url}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False,
              "options": {"temperature": 0, "num_predict": 120}},
        timeout=120,
    )
    r.raise_for_status()
    d = r.json()
    return d["response"].strip(), d.get("prompt_eval_count", 0), d.get("eval_count", 0)


def generate(prompt, facts=None):
    backend = _backend()
    start = time.perf_counter()
    if backend == "ollama":
        text, prompt_tokens, completion_tokens = _ollama(prompt)
    elif backend == "mock":
        text, prompt_tokens, completion_tokens = _mock(prompt, facts or {})
    else:
        raise ValueError(f"Unknown LLM_BACKEND: {backend}")
    latency = round(time.perf_counter() - start, 3)

    result = {
        "text": text,
        "backend": backend,
        "latency_s": latency,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
    }
    try:
        log = _call_log()
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(json.dumps({"ts": time.time(), **{k: v for k, v in result.items() if k != "text"}}) + "\n")
    except OSError:
        pass
    return result
