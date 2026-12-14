"""
cache_test.py  (Bonus: context caching + RAG)
Compares three ways of giving GPT-4.1 the policy knowledge, using the same
structured prompt rules and the same 3 test messages:

  full-kb-cacheable     whole knowledge base in the prompt, static part FIRST
                        (the provider can cache the long identical prefix)
  full-kb-cache-broken  same content, but a changing line (time + request id)
                        at the START, so the prefix never matches
  rag-top3              only the 3 most relevant policy chunks from ChromaDB

Measures tokens, cached tokens, TTFB, latency and cost (with the cached-token
discount). Saves results/cache_rag_test.csv and replies to responses_rag/.

Setup:  pip install openai python-dotenv chromadb      (OPENROUTER_API_KEY in .env)
Run:    python rag.py          (once, to build the index)
        python cache_test.py
"""
import os, time, csv, uuid, statistics
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from openai import OpenAI
from dotenv import load_dotenv

from chat_compare import STRUCTURED, TESTS, TEMPERATURE
import rag

load_dotenv()

MODEL_ID = "openai/gpt-4.1"
# USD per 1M tokens on OpenRouter: input, cached input (cache read), output
PRICE_IN, PRICE_CACHED, PRICE_OUT = 2.00, 0.50, 8.00
REPEATS = 3          # calls per test message and setup
PAUSE_SECONDS = 1

# the structured prompt up to (not including) the ORDER_CONTEXT block
RULES = STRUCTURED.rsplit("ORDER_CONTEXT:", 1)[0].rstrip()
KB_TEXT = Path("kb/tadka_policies.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- PROMPTS
def build_full_cacheable(ctx, query):
    # everything static first, everything that changes (order facts) last
    return f"{RULES}\n\n# KNOWLEDGE BASE\n{KB_TEXT}\n\nORDER_CONTEXT:\n{ctx}\n"


def build_full_cache_broken(ctx, query):
    # a timestamp / request id at the top makes every prompt start differently
    stamp = f"Request {uuid.uuid4()} at {datetime.now().isoformat()}"
    return f"{stamp}\nORDER_CONTEXT:\n{ctx}\n\n{RULES}\n\n# KNOWLEDGE BASE\n{KB_TEXT}\n"


def build_rag(ctx, query):
    hits = rag.retrieve(query, k=3)
    return f"{RULES}\n\n# RELEVANT POLICY\n{rag.format_context(hits)}\n\nORDER_CONTEXT:\n{ctx}\n"


SETUPS = {
    "full-kb-cacheable": build_full_cacheable,
    "full-kb-cache-broken": build_full_cache_broken,
    "rag-top3": build_rag,
}


# ---------------------------------------------------------------- API CALL
def call(client, system, user):
    start, first, parts, usage = time.perf_counter(), None, [], None
    stream = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=TEMPERATURE,
        stream=True,
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if first is None:
                first = time.perf_counter()
            parts.append(chunk.choices[0].delta.content)
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage
    end = time.perf_counter()

    details = getattr(usage, "prompt_tokens_details", None)
    return {
        "text": "".join(parts),
        "ttfb": (first or end) - start,
        "full": end - start,
        "tokens_in": getattr(usage, "prompt_tokens", 0) or 0,
        "tokens_out": getattr(usage, "completion_tokens", 0) or 0,
        "cached": getattr(details, "cached_tokens", 0) or 0,
    }


# ---------------------------------------------------------------- MAIN
def main():
    if not os.getenv("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY missing in .env")
        return
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                    base_url="https://openrouter.ai/api/v1")
    rag.get_collection()                       # build/load the index before timing anything
    Path("results").mkdir(exist_ok=True)
    Path("responses_rag").mkdir(exist_ok=True)

    rows = []
    for setup, build in SETUPS.items():
        n = 0
        for case, msg, ctx in TESTS:
            for rep in range(1, REPEATS + 1):
                n += 1
                t0 = time.perf_counter()
                system = build(ctx, msg)       # for RAG this includes the retrieval
                prep = time.perf_counter() - t0
                try:
                    r = call(client, system, msg)
                except Exception as e:
                    print(f"FAIL {setup} / {case} / run{rep}: {e}")
                    continue
                cost = ((r["tokens_in"] - r["cached"]) * PRICE_IN
                        + r["cached"] * PRICE_CACHED
                        + r["tokens_out"] * PRICE_OUT) / 1_000_000
                Path(f"responses_rag/{setup}_{case}_run{rep}.txt").write_text(
                    r["text"], encoding="utf-8")
                rows.append({
                    "setup": setup, "call_no": n, "test_case": case, "run": rep,
                    "tokens_in": r["tokens_in"], "cached_tokens": r["cached"],
                    "tokens_out": r["tokens_out"],
                    "prep_ms": round(prep * 1000),
                    "latency_ttfb": round(r["ttfb"] + prep, 3),   # includes retrieval for RAG
                    "latency_full": round(r["full"] + prep, 3),
                    "cost": round(cost, 8),
                })
                print(f"OK {setup:<21} call{n:<2} in={r['tokens_in']:<5} "
                      f"cached={r['cached']:<5} ttfb={r['ttfb'] + prep:.2f}s "
                      f"full={r['full'] + prep:.2f}s cost=${cost:.6f}")
                time.sleep(PAUSE_SECONDS)

    fields = ["setup", "call_no", "test_case", "run", "tokens_in", "cached_tokens",
              "tokens_out", "prep_ms", "latency_ttfb", "latency_full", "cost"]
    with open("results/cache_rag_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---- summary per setup
    groups = defaultdict(list)
    for r in rows:
        groups[r["setup"]].append(r)
    print("\nSummary (means; TTFB and full latency are medians)")
    print(f"{'setup':<22}{'tokens_in':>10}{'cached':>8}{'cached%':>9}"
          f"{'ttfb':>8}{'full':>8}{'cost/call':>12}")
    for setup, g in groups.items():
        tin = statistics.mean(x["tokens_in"] for x in g)
        cached = statistics.mean(x["cached_tokens"] for x in g)
        print(f"{setup:<22}{tin:>10.0f}{cached:>8.0f}{100 * cached / tin if tin else 0:>8.0f}%"
              f"{statistics.median(x['latency_ttfb'] for x in g):>7.2f}s"
              f"{statistics.median(x['latency_full'] for x in g):>7.2f}s"
              f"{statistics.mean(x['cost'] for x in g):>12.6f}")
    first = [r for r in groups.get("full-kb-cacheable", []) if r["call_no"] == 1]
    if first:
        print(f"\nFirst full-kb-cacheable call: {first[0]['cached_tokens']} cached tokens "
              f"(expected 0, this call fills the cache)")
    print("Saved results/cache_rag_test.csv and responses_rag/*.txt")


if __name__ == "__main__":
    main()