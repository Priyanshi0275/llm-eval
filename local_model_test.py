"""
local_model_test.py  (Part 3)
Runs the SAME structured Hinglish prompt and test cases as chat_compare.py on a
local model through Ollama, and measures TTFB, full latency, tokens, tokens/sec
and system resource usage (RAM and GPU memory).

Setup:
    1. Install Ollama from ollama.com (it runs in the background on port 11434)
    2. ollama pull qwen2.5:3b          (or any model listed in LOCAL_MODELS below)
    3. pip install requests psutil
Run:
    python local_model_test.py
"""
import csv, json, subprocess, threading, time
from pathlib import Path

import psutil
import requests

# reuse the exact same prompt and test cases so the comparison is fair
from chat_compare import SYSTEM_PROMPT, TESTS, TEMPERATURE, PAUSE_SECONDS

OLLAMA_URL = "http://localhost:11434/api/chat"

# Pick models your laptop can handle. Rough RAM needed: 3b ~3 GB, 7b ~6 GB.
LOCAL_MODELS = [
    "qwen2.5:3b",
    # "gemma2:2b",
    # "llama3.2:3b",
    # "mistral:7b",
]


# ---------------------------------------------------------------- RESOURCES
def ollama_ram_mb():
    """Total RAM used by all Ollama processes (the model weights live here)."""
    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            if "ollama" in (p.info["name"] or "").lower():
                total += p.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / (1024 * 1024)


def gpu_mem_mb():
    """GPU memory in use (NVIDIA only). Returns 0 if there is no NVIDIA GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return 0.0


def model_mem_mb():
    """Ask Ollama how much memory the loaded model uses.
    Returns (total_mb, vram_mb). total - vram is the part sitting in system RAM.
    More reliable than process RSS, because Ollama memory-maps model weights."""
    try:
        d = requests.get("http://localhost:11434/api/ps", timeout=3).json()
        models = d.get("models", [])
        total = sum(m.get("size", 0) for m in models) / (1024 * 1024)
        vram = sum(m.get("size_vram", 0) for m in models) / (1024 * 1024)
        return total, vram
    except Exception:
        return 0.0, 0.0


class PeakMonitor:
    """Samples RAM and GPU memory in a background thread, keeps the peak."""
    def __init__(self):
        self.peak_ram = 0.0
        self.peak_gpu = 0.0
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            total, vram = model_mem_mb()
            self.peak_ram = max(self.peak_ram, total - vram, ollama_ram_mb())
            self.peak_gpu = max(self.peak_gpu, vram, gpu_mem_mb())
            time.sleep(0.2)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


# ---------------------------------------------------------------- API CALL
def call_ollama(model, system, user):
    start = time.perf_counter()
    first = None
    parts, final = [], {}

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": True,
        # num_predict caps the reply length. Small models can ramble or loop
        # for thousands of tokens, which at ~13 tok/s on CPU looks like a freeze.
        "options": {"temperature": TEMPERATURE, "num_predict": 300},
    }
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            piece = data.get("message", {}).get("content", "")
            if piece:
                if first is None:
                    first = time.perf_counter()
                parts.append(piece)
            if data.get("done"):
                final = data              # last chunk has the token counts
    end = time.perf_counter()

    tokens_out = final.get("eval_count", 0)
    gen_seconds = final.get("eval_duration", 0) / 1e9
    return {
        "text": "".join(parts),
        "ttfb": (first or end) - start,
        "full": end - start,
        "tokens_in": final.get("prompt_eval_count", 0),
        "tokens_out": tokens_out,
        "tok_per_sec": round(tokens_out / gen_seconds, 1) if gen_seconds else 0,
    }


def warmup(model):
    """First call loads the model into memory. Do it once so it does not
    pollute the latency numbers (cold start is reported separately)."""
    t = time.perf_counter()
    call_ollama(model, "You are a test.", "hi")
    return time.perf_counter() - t


# ---------------------------------------------------------------- MAIN
def main():
    Path("responses").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    try:
        requests.get("http://localhost:11434", timeout=3)
    except requests.exceptions.ConnectionError:
        print("Ollama is not running. Start it (open the Ollama app or run "
              "'ollama serve') and try again.")
        return

    rows = []
    for model in LOCAL_MODELS:
        print(f"\n== {model} ==")
        try:
            cold = warmup(model)
        except Exception as e:
            print(f"FAIL {model}: {e}\n(did you run 'ollama pull {model}'?)")
            continue
        print(f"cold start (model load): {cold:.2f}s")

        for case_name, user_msg, order_ctx in TESTS:
            system = SYSTEM_PROMPT.format(order_context=order_ctx)
            try:
                with PeakMonitor() as mon:
                    r = call_ollama(model, system, user_msg)
            except Exception as e:
                print(f"FAIL {model} / {case_name}: {e}")
                continue

            safe = model.replace(":", "-").replace("/", "-")
            Path(f"responses/local_{safe}_{case_name}.txt").write_text(
                r["text"], encoding="utf-8")

            rows.append({
                "model": f"local-{model}",
                "latency_ttfb": round(r["ttfb"], 3),
                "latency_full": round(r["full"], 3),
                "tokens_in": r["tokens_in"],
                "tokens_out": r["tokens_out"],
                "cost": 0,                         # local = no API cost
                "test_case": case_name,
                "tokens_per_sec": r["tok_per_sec"],
                "peak_ram_mb": round(mon.peak_ram),
                "peak_gpu_mb": round(mon.peak_gpu),
                "cold_start_s": round(cold, 2),
            })
            print(f"OK {model:<14} {case_name:<15} ttfb={r['ttfb']:.2f}s "
                  f"full={r['full']:.2f}s {r['tok_per_sec']} tok/s "
                  f"ram={mon.peak_ram:.0f}MB gpu={mon.peak_gpu:.0f}MB")
            time.sleep(PAUSE_SECONDS)

    if rows:
        with open("results/local_benchmark.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\nSaved results/local_benchmark.csv and responses/local_*.txt")


if __name__ == "__main__":
    main()