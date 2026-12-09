"""
chat_compare.py  (Part 2)
Sends the SAME structured Hinglish prompt to several models, with streaming,
and measures TTFB, full latency, token usage and cost.

Setup:
    pip install openai google-genai python-dotenv
    put keys in a .env file next to this script: GEMINI_API_KEY, GROQ_API_KEY
    (OPENAI_API_KEY is optional)
Run:
    python chat_compare.py
"""
import os, time, csv
from pathlib import Path

from openai import OpenAI            # used for Groq (OpenAI-compatible API) and OpenAI
from google import genai             # Gemini
from google.genai import types
from dotenv import load_dotenv       # reads keys from a .env file

load_dotenv()                        # puts the .env values into os.environ

# ---------------------------------------------------------------- 1. PROMPT
# Structured prompt (Strategy 3 from prompts.md). {order_context} is filled per test.
SYSTEM_PROMPT = """# INSTRUCTION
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
# Prices are USD per 1 million tokens. VERIFY the Groq prices on groq.com/pricing,
# I filled them from memory and they may be outdated.
MODELS = [
    {"name": "gemini-3.5-flash-lite", "provider": "gemini",
     "model_id": "gemini-3.5-flash-lite", "price_in": 0.30, "price_out": 2.50},
    {"name": "groq-gpt-oss-120b", "provider": "groq",
     "model_id": "openai/gpt-oss-120b", "price_in": 0.15, "price_out": 0.75},
    {"name": "groq-gpt-oss-20b", "provider": "groq",
     "model_id": "openai/gpt-oss-20b", "price_in": 0.075, "price_out": 0.30},
    # Optional: only runs if OPENAI_API_KEY is set. Fill in a real model id + prices.
    {"name": "openai-model", "provider": "openai",
     "model_id": "PUT_MODEL_ID_HERE", "price_in": 0.0, "price_out": 0.0},
]

TEMPERATURE = 0.3          # low = more consistent (same for every model)
PAUSE_SECONDS = 3          # avoids free-tier rate limits (Groq: 30 requests/min)


# ---------------------------------------------------------------- 3. API CALLS
def call_openai_compatible(client, model_id, system, user):
    """Works for Groq and OpenAI. Streams so we can time the first token."""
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
    if os.getenv("OPENAI_API_KEY"):
        clients["openai"] = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    rows = []
    for m in MODELS:
        if m["provider"] not in clients:
            print(f"SKIP {m['name']}: no API key for {m['provider']}")
            continue
        for case_name, user_msg, order_ctx in TESTS:
            system = SYSTEM_PROMPT.format(order_context=order_ctx)
            try:
                if m["provider"] == "gemini":
                    r = call_gemini(clients["gemini"], m["model_id"], system, user_msg)
                else:
                    r = call_openai_compatible(clients[m["provider"]], m["model_id"],
                                               system, user_msg)
            except Exception as e:                 # one failure must not kill the run
                print(f"FAIL {m['name']} / {case_name}: {e}")
                continue

            # cost = tokens x price per token (prices are per 1M tokens)
            cost = (r["tokens_in"] * m["price_in"] +
                    r["tokens_out"] * m["price_out"]) / 1_000_000

            # save the raw response
            Path(f"responses/{m['name']}_{case_name}.txt").write_text(
                r["text"], encoding="utf-8")

            rows.append({
                "model": m["name"],
                "latency_ttfb": round(r["ttfb"], 3),
                "latency_full": round(r["full"], 3),
                "tokens_in": r["tokens_in"],
                "tokens_out": r["tokens_out"],
                "cost": round(cost, 8),
                "test_case": case_name,
            })
            print(f"OK {m['name']:<24} {case_name:<15} "
                  f"ttfb={r['ttfb']:.2f}s full={r['full']:.2f}s cost=${cost:.6f}")
            time.sleep(PAUSE_SECONDS)

    with open("results/cost_latency.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "latency_ttfb", "latency_full",
                                          "tokens_in", "tokens_out", "cost", "test_case"])
        w.writeheader()
        w.writerows(rows)
    print("Saved results/cost_latency.csv and responses/*.txt")


if __name__ == "__main__":
    main()