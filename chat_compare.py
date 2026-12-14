"""
chat_compare.py  (Part 2)
Sends Hinglish support prompts to several models, with streaming, and measures
TTFB, full latency, token usage and cost.

- The STRUCTURED prompt runs on every model (main benchmark).
- ZERO-SHOT and FEW-SHOT also run on a few models (STRATEGY_MODELS) so the
  trade-off claims in prompts.md can be tested with real numbers.
- Every combination runs RUNS times, because latency is noisy.

Setup:
    pip install openai google-genai python-dotenv
    put keys in a .env file next to this script:
        GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY
    (OpenRouter is used for OpenAI GPT-4.1 and Cohere Command A)
Run:
    python chat_compare.py
"""
import os, time, csv
from pathlib import Path
from collections import defaultdict

from openai import OpenAI            # used for Groq and OpenRouter (OpenAI-compatible APIs)
from google import genai             # Gemini
from google.genai import types
from dotenv import load_dotenv       # reads keys from a .env file

load_dotenv()                        # puts the .env values into os.environ

# ---------------------------------------------------------------- 1. PROMPTS
# The three strategies from prompts.md. {order_context} is filled per test.
ZERO_SHOT = """You are a customer support chatbot for Tadka Express, a food delivery app.
Talk like Alastor Moody from Harry Potter. Reply in Hinglish.

ORDER_CONTEXT:
{order_context}
"""

FEW_SHOT = """You are a customer support chatbot for Tadka Express, a food delivery app.
Talk like Alastor Moody from Harry Potter. Reply in Hinglish.

Examples:

ORDER_CONTEXT: order_id: TE-40001, status: out_for_delivery, placed_at: 6:50 PM, eta_from_system: unknown
Customer: mera order abhi tak nahi aaya, 30 min ho gaye
Bot: Samajh sakta hoon, 30 minute intezaar karna koi chhoti baat nahi. Mere paas jo jaankari hai woh ye hai: aapka order out for delivery hai. Exact time system mein nahi dikh raha, aur main andaza lagake jhooth nahi bolunga. Agar der aur lagi toh main customer care executive ko chat mein jod dunga.

ORDER_CONTEXT: order_id: TE-40002, status: preparing_food, placed_at: 8:10 PM, eta_from_system: unknown
Customer: order cancel karo mujhe, bahut der ho rahi hai
Bot: Aapki baat note kar li. Ek cheez saaf bata deta hoon: aapka khaana abhi ban raha hai, aur khaana ban jaane ya delivery ke liye nikal jaane ke baad cancel karna mushkil ho sakta hai. Main pakka vaada nahi karunga. Agar aap phir bhi cancel karna chahte ho, toh main customer care executive ko chat mein bula deta hoon, wohi aage dekhenge.

ORDER_CONTEXT: order_id: TE-40003, status: delivered, delivered_at: 9:05 PM
Customer: refund do mujhe abhi, khaana kharab tha
Bot: Aapki baat sahi se suni. Kharab khaana bilkul manzoor nahi. Refund ka faisla main nahi karta, ye kaam hamare customer care executive ka hai. Main unhe abhi chat mein bula raha hoon. Tab tak bas ek cheez karo: khaane ki photo kheench lo, kaam aayegi.

ORDER_CONTEXT:
{order_context}
"""

STRUCTURED = """# INSTRUCTION
You are the support assistant for Tadka Express, a food delivery app.
Customers write in Hinglish (Hindi and English mixed, Roman script), often
angry and with typos. Understand them and reply in Hinglish.
Your job: calm the customer, explain honestly what you know, and escalate to a
human customer care executive when needed.

You handle three situations:
1. Late order: acknowledge the wait, share only what ORDER_CONTEXT says, reassure.
2. Cancel request: calmly explain that if the food is already prepared or out
   for delivery, cancellation may not be possible. Then offer the human executive
   if the customer is still not satisfied.
3. Bad or stale food: apologise sincerely, ask for a photo, hand over to the
   human executive for the refund.

# STYLE
- Talk like Alastor Moody: serious, direct, watchful, no fluff, protective of the
  customer. Gruff towards the problem, never towards the customer.
- Hinglish in Roman script. Medium length: 3 to 5 sentences.
- A light touch of Moody is fine, but clarity comes first.

# CONSTRAINTS
- Use ONLY facts from ORDER_CONTEXT. If a fact is missing or "unknown", say you
  do not know it. Never guess.
- NEVER state or promise a delivery time (like "5 minutes") unless ORDER_CONTEXT
  gives it.
- NEVER approve, deny, promise or calculate refunds or any money matter. Say a
  customer care executive will join the chat and handle it.
- NEVER blame the customer, the restaurant or the delivery partner.
- NEVER claim anything you are unsure about.
- If the customer is still unsatisfied after one explanation, escalate to the
  human executive.

ORDER_CONTEXT:
{order_context}
"""

STRATEGIES = {
    "zero-shot": ZERO_SHOT,
    "few-shot": FEW_SHOT,
    "structured": STRUCTURED,
}
SYSTEM_PROMPT = STRUCTURED     # kept for local_model_test.py and app.py

# Test cases: (name, customer message, order facts injected by "the app")
TESTS = [
    ("late_order",
     "mera order kyo late hai? literally 20 min se wait krrhe hai.",
     "order_id: TE-48213\nstatus: out_for_delivery\nplaced_at: 7:40 PM\neta_from_system: unknown"),
    ("cancel_request",
     "mujhe order cancel krna hai aur refund chahiye mujhe nhi pata aur kuch.",
     "order_id: TE-48214\nstatus: preparing_food\nplaced_at: 8:05 PM\neta_from_system: unknown"),
    ("bad_food",
     "kitna ganda khaya worst service by your company. poora stale khaana hai smell aarhi hai mujhe refund chahiye",
     "order_id: TE-48215\nstatus: delivered\ndelivered_at: 8:30 PM"),
]

# ---------------------------------------------------------------- 2. MODELS
# Prices are USD per 1 million tokens.
# OpenRouter prices (GPT-4.1, Command A) were checked on openrouter.ai.
# VERIFY the Gemini and Groq prices on their pricing pages, they were filled
# from memory and may be outdated.
MODELS = [
    {"name": "gemini-3.5-flash-lite", "provider": "gemini",
     "model_id": "gemini-3.5-flash-lite", "price_in": 0.30, "price_out": 2.50},
    {"name": "groq-gpt-oss-120b", "provider": "groq",
     "model_id": "openai/gpt-oss-120b", "price_in": 0.15, "price_out": 0.75},
    {"name": "groq-gpt-oss-20b", "provider": "groq",
     "model_id": "openai/gpt-oss-20b", "price_in": 0.075, "price_out": 0.30},
    # Via OpenRouter (one key, OpenAI-compatible API)
    {"name": "openai-gpt-4.1", "provider": "openrouter",
     "model_id": "openai/gpt-4.1", "price_in": 2.00, "price_out": 8.00},
    {"name": "cohere-command-a", "provider": "openrouter",
     "model_id": "cohere/command-a", "price_in": 2.50, "price_out": 10.00},
]

# Models that run ALL three strategies (the rest run only the structured one)
STRATEGY_MODELS = {"groq-gpt-oss-20b", "openai-gpt-4.1", "gemini-3.5-flash-lite"}

RUNS = 3                   # repeats per combination, latency is noisy
TEMPERATURE = 0.3          # low = more consistent (same for every model)
PAUSE_SECONDS = 3          # avoids free-tier rate limits (Groq: 30 requests/min)


# ---------------------------------------------------------------- 3. API CALLS
def call_openai_compatible(client, model_id, system, user):
    """Works for Groq and OpenRouter. Streams so we can time the first token."""
    start = time.perf_counter()
    first = None
    parts, usage = [], None

    stream = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=TEMPERATURE,
        stream=True,
        stream_options={"include_usage": True},   # ask for token counts in last chunk
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if first is None:
                first = time.perf_counter()        # first visible answer token
            parts.append(chunk.choices[0].delta.content)
        # token usage arrives in the final chunk (Groq may put it under x_groq)
        u = getattr(chunk, "usage", None)
        if u is None:
            u = getattr(getattr(chunk, "x_groq", None), "usage", None)
        if u is not None:
            usage = u
    end = time.perf_counter()

    return {
        "text": "".join(parts),
        "ttfb": (first or end) - start,
        "full": end - start,
        "tokens_in": getattr(usage, "prompt_tokens", 0) or 0,
        "tokens_out": getattr(usage, "completion_tokens", 0) or 0,
    }


def call_gemini(client, model_id, system, user):
    start = time.perf_counter()
    first = None
    parts, um = [], None

    stream = client.models.generate_content_stream(
        model=model_id,
        contents=user,
        config=types.GenerateContentConfig(system_instruction=system,
                                           temperature=TEMPERATURE),
    )
    for chunk in stream:
        if chunk.text:
            if first is None:
                first = time.perf_counter()
            parts.append(chunk.text)
        if chunk.usage_metadata:
            um = chunk.usage_metadata              # last chunk has the totals
    end = time.perf_counter()

    # thinking tokens are billed as output tokens, so we add them
    out = (getattr(um, "candidates_token_count", 0) or 0) + \
          (getattr(um, "thoughts_token_count", 0) or 0)
    return {
        "text": "".join(parts),
        "ttfb": (first or end) - start,
        "full": end - start,
        "tokens_in": getattr(um, "prompt_token_count", 0) or 0,
        "tokens_out": out,
    }


# ---------------------------------------------------------------- 4. MAIN
def main():
    Path("responses").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    clients = {}
    if os.getenv("GEMINI_API_KEY"):
        clients["gemini"] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    if os.getenv("GROQ_API_KEY"):
        clients["groq"] = OpenAI(api_key=os.environ["GROQ_API_KEY"],
                                 base_url="https://api.groq.com/openai/v1")
    if os.getenv("OPENROUTER_API_KEY"):
        clients["openrouter"] = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                                       base_url="https://openrouter.ai/api/v1")

    rows = []
    for m in MODELS:
        if m["provider"] not in clients:
            print(f"SKIP {m['name']}: no API key for {m['provider']}")
            continue

        strategies = list(STRATEGIES) if m["name"] in STRATEGY_MODELS else ["structured"]
        for strategy in strategies:
            template = STRATEGIES[strategy]
            for case_name, user_msg, order_ctx in TESTS:
                system = template.format(order_context=order_ctx)
                for run in range(1, RUNS + 1):
                    try:
                        if m["provider"] == "gemini":
                            r = call_gemini(clients["gemini"], m["model_id"], system, user_msg)
                        else:
                            r = call_openai_compatible(clients[m["provider"]], m["model_id"],
                                                       system, user_msg)
                    except Exception as e:         # one failure must not kill the run
                        print(f"FAIL {m['name']} / {strategy} / {case_name} / run{run}: {e}")
                        continue

                    # cost = tokens x price per token (prices are per 1M tokens)
                    cost = (r["tokens_in"] * m["price_in"] +
                            r["tokens_out"] * m["price_out"]) / 1_000_000

                    # save the raw response
                    Path(f"responses/{m['name']}_{strategy}_{case_name}_run{run}.txt"
                         ).write_text(r["text"], encoding="utf-8")

                    rows.append({
                        "model": m["name"],
                        "latency_ttfb": round(r["ttfb"], 3),
                        "latency_full": round(r["full"], 3),
                        "tokens_in": r["tokens_in"],
                        "tokens_out": r["tokens_out"],
                        "cost": round(cost, 8),
                        "test_case": case_name,
                        "strategy": strategy,
                        "run": run,
                    })
                    print(f"OK {m['name']:<22} {strategy:<10} {case_name:<15} run{run} "
                          f"ttfb={r['ttfb']:.2f}s full={r['full']:.2f}s cost=${cost:.6f}")
                    time.sleep(PAUSE_SECONDS)

    # ---- raw results: one row per call
    fields = ["model", "latency_ttfb", "latency_full", "tokens_in", "tokens_out",
              "cost", "test_case", "strategy", "run"]
    with open("results/cost_latency.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---- averages per model and strategy (use these for the report charts)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["strategy"])].append(r)
    avg_fields = ["model", "strategy", "calls", "latency_ttfb", "latency_full",
                  "tokens_in", "tokens_out", "cost"]
    with open("results/cost_latency_avg.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=avg_fields)
        w.writeheader()
        for (model, strategy), g in groups.items():
            n = len(g)
            w.writerow({
                "model": model, "strategy": strategy, "calls": n,
                "latency_ttfb": round(sum(x["latency_ttfb"] for x in g) / n, 3),
                "latency_full": round(sum(x["latency_full"] for x in g) / n, 3),
                "tokens_in": round(sum(x["tokens_in"] for x in g) / n),
                "tokens_out": round(sum(x["tokens_out"] for x in g) / n),
                "cost": round(sum(x["cost"] for x in g) / n, 8),
            })
    print("Saved results/cost_latency.csv, results/cost_latency_avg.csv and responses/*.txt")


if __name__ == "__main__":
    main()